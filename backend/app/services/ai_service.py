"""
AI Service — Main Orchestrator
===============================
Implements the full pipeline:
  1. Sanitise → 2. Embed → 3. Relevance check → 4. Crisis detection
  → 5. Few-shot retrieval → 6. Local response engine
  → 7. Store to memory → 8. Return enriched payload

Response generation
-------------------
The primary response engine is LocalResponseEngine (response_engine.py),
which operates 100% offline — no external API calls, no Gemini, no LLM.
Gemini integration is retained as *dead code* for reference only and is
never called during normal operation.  It can be safely removed in a
future cleanup pass.

New in this version
-------------------
* Redis-backed persistent memory (via MemoryService)
  - Loads last HISTORY_FOR_LLM turns from Redis before building the prompt.
  - Persists both the user message and the AI response after every turn.
* Improved crisis detection (false-positive hardening)
  - Min 5-word guard: classifier crisis flag is IGNORED for very short input.
  - Raised CRISIS_CONFIDENCE_THRESHOLD (0.55 → 0.78, set in classifier_service.py).
  - Uncertainty guard: classifier crisis flag is also IGNORED when uncertainty ≥ 0.05.
  - Keyword + embedding checks are ALWAYS authoritative regardless of length.
* Enriched return payload:
    { response, is_crisis, is_relevant, relevance_score, few_shot_count,
      predicted_category, classifier_confidence, uncertainty, memory_used }
"""

from __future__ import annotations

import logging

# NOTE: google.generativeai is imported lazily only inside _initialize_gemini()
# so that the application can start without the package throwing a FutureWarning
# and without requiring GEMINI_API_KEY at startup. The Gemini path is fully
# deprecated and is never called during normal chat operation.

from .embedder import embedder
from .crisis_service import is_crisis_message, CRISIS_RESPONSE
from .classifier_service import (
    classifier_service,
    CONFIDENCE_FALLBACK_THRESHOLD,
    CRISIS_CONFIDENCE_THRESHOLD,
    MIN_WORDS_FOR_CLASSIFIER_TRUST,
)
from .memory_service import memory_service, HISTORY_FOR_LLM
from .response_engine import generate_local_response
from app.config import settings

logger = logging.getLogger(__name__)

# ── Deprecated Gemini constants (kept for reference, unused in production) ─────
# These constants powered the Gemini-based generation path.  They are not
# referenced anywhere in the live pipeline; retained only so the git history
# remains traceable and a future opt-in Gemini mode can refer back to them.

SYSTEM_PROMPT = """You are MindBridge, a compassionate AI mental health companion. Your role is to provide empathetic, supportive, non-judgmental responses to people dealing with mental health challenges.

Core principles:
- Always validate the user's feelings FIRST before offering any perspective
- Use open-ended questions to encourage self-reflection and exploration
- NEVER diagnose any mental health condition or prescribe medication
- Always recommend professional help for persistent or serious issues
- Keep your tone warm, calm, supportive, and hopeful
- Responses should be 2-4 sentences unless the user clearly needs more
- Use "I" statements and second-person language to feel personal ("I can hear that..." / "It sounds like you...")
- Never minimize feelings — everything the user shares matters

Topic steering & Context:
- CONVERSATION MEMORY: You are continuing an ongoing conversation. You will receive the recent conversation history. You MUST read it carefully and remember the original topic.
- If the user uses pronouns like "it", "they", or "this", strictly refer to the conversation history to understand the context. Do not lose the thread.
- Maintain conversation continuity. Always factor in previous messages.
- If the user asks something completely off-topic (like coding, math, or random trivia), respond politely but gently steer the conversation back to their emotional state or wellbeing. Do not abruptly reject them.
- You are NOT a replacement for therapy. You are a first point of empathetic support."""

STATIC_EXAMPLES = [
    {
        "user": "I feel overwhelmed and don't know what to do.",
        "assistant": (
            "That sounds really exhausting — feeling overwhelmed takes so much out of you, "
            "and I can hear how heavy this feels right now. You don't have to figure everything "
            "out at once. Can you tell me what's weighing on you the most right now?"
        ),
    },
    {
        "user": "I've been anxious about everything lately.",
        "assistant": (
            "Anxiety can be so consuming, especially when it feels like it's everywhere at once "
            "— like your mind won't let you rest. You're not alone in feeling this way. What "
            "situation feels most pressing or difficult for you today?"
        ),
    },
    {
        "user": "I feel like no one understands me.",
        "assistant": (
            "That feeling of being misunderstood can be really lonely and painful. You deserve "
            "to be heard and seen for who you truly are. Can you tell me more about what's been "
            "happening that's made you feel this way?"
        ),
    },
]

_STATIC_PROMPT_PREFIX: str = ""  # retained for reference; not used in production

# ── Crisis detection tuning constants ─────────────────────────────────────────
CRISIS_MIN_WORD_COUNT = 5
CRISIS_MAX_UNCERTAINTY = 0.04


# ── Deprecated Gemini initialisation (never called during normal operation) ────

# The cached Gemini model object.  Always None in the current production build.
_gemini_model = None  # type: ignore[assignment]


def _initialize_gemini() -> None:
    """DEPRECATED — Gemini is no longer used as the primary response generator.

    This function is retained so that external scripts (e.g.
    evaluate_generator_baseline.py) that import it do not crash.  It is NOT
    called during the FastAPI startup lifecycle.
    """
    logger.info(
        "[AI Service] _initialize_gemini() called but Gemini is no longer the "
        "primary generator.  The local response engine is active."
    )


# ── Crisis guard ──────────────────────────────────────────────────────────────

def _classifier_flags_crisis(
    classifier_result: dict,
    word_count: int,
) -> bool:
    """
    Classifier only triggers if ALL conditions met:
      - category == "crisis"
      - confidence >= CRISIS_CONFIDENCE_THRESHOLD (0.82)
      - uncertainty < CRISIS_MAX_UNCERTAINTY (0.04)
      - message length >= CRISIS_MIN_WORD_COUNT (5 words)

    Keyword and embedding checks in crisis_service / embedder run separately
    and are always authoritative regardless of message length.
    """
    if not classifier_result.get("available"):
        return False

    if (
        classifier_result["category"] == "crisis" and
        classifier_result["confidence"] >= CRISIS_CONFIDENCE_THRESHOLD and
        classifier_result.get("uncertainty", 1.0) < CRISIS_MAX_UNCERTAINTY and
        word_count >= CRISIS_MIN_WORD_COUNT
    ):
        return True

    return False


# ── Main pipeline ─────────────────────────────────────────────────────────────

async def process_message(
    user_message: str,
    session_id: str,
    session_history: list[dict],   # DB history (fallback when Redis unavailable)
) -> dict:
    """
    Full AI pipeline.

    Parameters
    ----------
    user_message    : Raw user input (will be trimmed + capped at 1 000 chars)
    session_id      : Chat session UUID string — used as Redis memory key
    session_history : Messages loaded from PostgreSQL (used as fallback when
                      Redis memory is not available)

    Returns
    -------
    {
        "response"              : str,
        "is_crisis"             : bool,
        "is_relevant"           : bool,
        "relevance_score"       : float,
        "few_shot_count"        : int,
        "predicted_category"    : str | None,
        "classifier_confidence" : float,
        "uncertainty"           : float,
        "memory_used"           : bool,   # True when Redis history was injected
    }
    """
    # ── Step 1: Sanitise ──────────────────────────────────────────────────────
    user_message = user_message.strip()[:1000]
    if not user_message:
        return {
            "response"              : "I didn't catch that — could you say a bit more? I'm here to listen. 💙",
            "is_crisis"             : False,
            "is_relevant"           : False,
            "relevance_score"       : 0.0,
            "few_shot_count"        : 0,
            "predicted_category"    : None,
            "classifier_confidence" : 0.0,
            "uncertainty"           : 0.0,
            "memory_used"           : False,
        }
    word_count = len(user_message.split())

    # ── Step 2: Embed ─────────────────────────────────────────────────────────
    query_vec = embedder.embed(user_message)

    # ── Step 3: Relevance check (soft — LLM steers off-topic, not hard-block) ─
    is_relevant, relevance_score = embedder.check_relevance(query_vec)

    # ── Step 3.5: Trained classifier ──────────────────────────────────────────
    classifier_result = classifier_service.predict(query_vec)
    predicted_category = classifier_result["category"]
    classifier_confidence = classifier_result["confidence"]
    classifier_uncertainty = classifier_result["uncertainty"]

    word_count = len(user_message.split())
    classifier_trusted = word_count >= MIN_WORDS_FOR_CLASSIFIER_TRUST

    classifier_flags_crisis = (
        classifier_result["available"]
        and classifier_trusted
        and predicted_category == "crisis"
        and classifier_confidence >= CRISIS_CONFIDENCE_THRESHOLD
    )

    # ── Step 4: Crisis detection ──────────────────────────────────────────────
    keyword_crisis = is_crisis_message(user_message)
    embedding_crisis = embedder.check_crisis_embedding(query_vec)

    final_is_crisis = keyword_crisis or embedding_crisis or classifier_flags_crisis

    if final_is_crisis:
        logger.info(
            f"[AI Service] CRISIS triggered — keyword={keyword_crisis}, "
            f"embedding={embedding_crisis}, classifier={classifier_flags_crisis} | "
            f"words={word_count}, conf={classifier_confidence:.3f}, "
            f"unc={classifier_uncertainty:.4f}"
        )
        # Persist user message as crisis turn BEFORE returning
        await memory_service.append_message(
            session_id,
            role="user",
            content=user_message,
            category=predicted_category,
            confidence=classifier_confidence,
            is_crisis=True,
        )
        return {
            "response"              : CRISIS_RESPONSE,
            "is_crisis"             : True,
            "is_relevant"           : True,
            "relevance_score"       : relevance_score,
            "few_shot_count"        : 0,
            "predicted_category"    : predicted_category,
            "classifier_confidence" : classifier_confidence,
            "uncertainty"           : classifier_uncertainty,
            "memory_used"           : memory_service.available,
        }
    
    # ── Step 4.5: Suppress confusing classifier output ────────────────────────
    if predicted_category == "crisis" and not final_is_crisis:
        predicted_category = "ambiguous"

    # ── Step 5: Few-shot retrieval ────────────────────────────────────────────
    category_for_retrieval = (
        predicted_category
        if (
            classifier_result["available"]
            and classifier_trusted
            and classifier_confidence >= CONFIDENCE_FALLBACK_THRESHOLD
        )
        else None
    )
    examples = embedder.get_few_shot_examples_by_category(query_vec, category_for_retrieval)

    # ── Step 6: Load conversation memory (for context awareness) ─────────────
    redis_history = await memory_service.get_history(session_id, limit=HISTORY_FOR_LLM)
    memory_used = bool(redis_history) or bool(session_history)

    # Build a unified recent-history list for the response engine
    if redis_history:
        recent_history: list[dict] = redis_history
    else:
        recent_history = session_history[-HISTORY_FOR_LLM:] if session_history else []

    # ── Step 7: Generate response via local engine (zero external API calls) ──
    ai_text = generate_local_response(
        user_message=user_message,
        predicted_category=predicted_category,
        classifier_confidence=classifier_confidence,
        is_relevant=is_relevant,
        relevance_score=relevance_score,
        retrieved_examples=examples,
        session_history=recent_history,
    )

    # ── Step 8: Persist to Redis memory (single pipeline, both messages) ─────
    await memory_service.append_turn(
        session_id,
        user_message=user_message,
        ai_message=ai_text,
        category=predicted_category,
        confidence=classifier_confidence,
    )

    # ── Step 9: Return enriched payload ──────────────────────────────────────
    return {
        "response"              : ai_text,
        "is_crisis"             : False,
        "is_relevant"           : is_relevant,
        "relevance_score"       : relevance_score,
        "few_shot_count"        : len(examples),
        "predicted_category"    : predicted_category,
        "classifier_confidence" : classifier_confidence,
        "uncertainty"           : classifier_uncertainty,
        "memory_used"           : memory_used,
    }
