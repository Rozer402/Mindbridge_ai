"""
LocalResponseEngine — Retrieval-Grounded Empathetic Response System
====================================================================
Generates fully local, deterministic mental-health support responses
without any external API calls (no Gemini, no LLM, no network required).

Architecture
------------
Each non-crisis response is composed in four parts:

  1. ACKNOWLEDGEMENT   — category-aware empathetic opening
  2. REFLECTION        — theme extracted from the top retrieved corpus example
  3. GUIDANCE          — one or two practical, non-prescriptive suggestions
  4. FOLLOW-UP         — a natural invitation to continue sharing

Special handling:
  - Greetings / low-relevance → conversational response (no health framing)
  - Low classifier confidence  → neutral language, no category assertion
  - Category-aware variation   — multiple acknowledgement + guidance templates
    rotated deterministically from the message text to avoid identical replies

Design principles
-----------------
* ZERO external API calls — 100% offline at runtime
* Retrieval is used for *grounding* (theme extraction), not copy-paste
* No diagnosis, no medical claims, no prescriptions
* Preserves all existing API response fields exactly
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Greeting / off-topic detection
# ---------------------------------------------------------------------------

_GREETING_PATTERN = re.compile(
    r"^\s*(hi+|hello+|hey+|howdy|good\s*(morning|afternoon|evening|day)|what'?s\s*up|"
    r"greetings|yo+|sup|hiya|how\s+are\s+you|how\s+r\s+u|how\s+do\s+you\s+do)\s*[?!.]?\s*$",
    re.IGNORECASE,
)

_THANKS_PATTERN = re.compile(
    r"^\s*(thanks?(\s+you)?|thank\s+you|appreciate\s+(it|that)|ty|thx|cheers)\s*[!.]?\s*$",
    re.IGNORECASE,
)

_AFFIRMATION_PATTERN = re.compile(
    r"^\s*(ok(ay)?|sure|yes|yeah|yep|yup|alright|sounds\s+good|great|got\s+it|"
    r"i\s+(see|understand)|no|nope|not\s+really|maybe|hmm+)\s*[.!?]?\s*$",
    re.IGNORECASE,
)

# Confidence threshold below which we treat the category as uncertain
CONFIDENCE_THRESHOLD = 0.45

# ---------------------------------------------------------------------------
# Category acknowledgement templates (5 variants per category for variation)
# ---------------------------------------------------------------------------

_ACKNOWLEDGEMENTS: dict[str, list[str]] = {
    "anxiety": [
        "That sounds genuinely stressful, especially when your body is already reacting so strongly.",
        "Anxiety can be exhausting to carry, particularly when it feels like it's everywhere at once.",
        "It sounds like your mind and body are both working overtime right now.",
        "Living with that constant worry takes a real toll — your feelings make complete sense.",
        "It sounds like anxiety has been showing up in a pretty intense way for you lately.",
    ],
    "depression": [
        "That sounds exhausting to carry for such a long time.",
        "Feeling that heaviness day after day is genuinely hard, and I hear you.",
        "It sounds like things have felt very gray and draining for a while now.",
        "Losing interest in things you used to enjoy is one of the more painful experiences to go through.",
        "Carrying that kind of weight every day sounds really difficult.",
    ],
    "stress": [
        "It sounds like a lot has been building up at once.",
        "That level of pressure is genuinely hard to sustain — your stress makes complete sense.",
        "When everything piles up at the same time, it can feel impossible to breathe.",
        "It sounds like you're holding a lot right now, and that takes a real toll.",
        "Juggling that many demands at once would overwhelm most people.",
    ],
    "sleep": [
        "Struggling with sleep can make everything else feel harder to manage.",
        "Poor sleep has a way of touching every part of life — it's not a small thing.",
        "When rest doesn't come, even the simplest tasks can feel much heavier.",
        "It sounds like your mind isn't letting you switch off, even when your body needs to.",
        "Sleep problems can be exhausting in the most frustrating way — tired but unable to rest.",
    ],
    "loneliness": [
        "Feeling alone even when other people are around can be really painful.",
        "That sense of disconnection, even in a crowd, is one of the harder feelings to name.",
        "Loneliness isn't about the number of people around — it's about feeling truly seen, and that sounds missing right now.",
        "It sounds like you're going through this without the connection you really need.",
        "That kind of invisible isolation is genuinely hard to carry.",
    ],
    "self_esteem": [
        "It sounds like you've been putting a lot of pressure on yourself.",
        "Carrying that kind of self-criticism is really exhausting.",
        "When we measure ourselves against others constantly, it's hard to ever feel enough.",
        "That inner critic can be relentless — and it sounds like it's been loud lately.",
        "It sounds like you're holding a harsh standard for yourself that you wouldn't apply to someone you care about.",
    ],
    "grief": [
        "Grief can come in waves, and some moments catch you completely off guard.",
        "Losing someone — or something — you cared about deeply leaves a lasting mark.",
        "Grief doesn't follow a schedule, and it sounds like this one is still very present for you.",
        "That kind of loss takes time to move through, and there's no right way to do it.",
        "It sounds like you're still in the middle of something really painful.",
    ],
    "anger": [
        "It sounds like something has been building up and leaving you feeling overwhelmed.",
        "That kind of frustration makes sense when things feel unjust or out of control.",
        "Anger is often a signal that something important has been crossed or ignored.",
        "It sounds like you've been carrying some real intensity around this.",
        "When anger keeps coming up, it usually means something underneath it really matters to you.",
    ],
    "relationships": [
        "Relationship difficulties can be especially painful when someone important to you feels distant.",
        "That kind of tension with someone close is really hard to sit with.",
        "It sounds like a connection that matters a lot to you is feeling strained right now.",
        "Navigating conflict with people we care about can feel incredibly draining.",
        "That kind of uncertainty in a relationship touches something really deep.",
    ],
}

_DEFAULT_ACKNOWLEDGEMENTS = [
    "It sounds like you're carrying something difficult right now.",
    "Thank you for sharing that — it takes courage to put these feelings into words.",
    "That sounds like a lot to hold on to.",
    "I hear you, and what you're going through matters.",
]

# ---------------------------------------------------------------------------
# Category guidance templates (5 per category, practical, non-prescriptive)
# ---------------------------------------------------------------------------

_GUIDANCE: dict[str, list[str]] = {
    "anxiety": [
        "You might try a slow breathing pattern — exhale longer than you inhale — to help your nervous system settle a little.",
        "It can help to name just the one thing that feels most pressing right now, rather than facing everything at once.",
        "Grounding exercises — noticing five things you can see, four you can touch — can help when anxiety feels physical.",
        "Sometimes a short walk or a change of environment can interrupt the loop that anxiety creates.",
        "One small step could be checking in with what your body needs right now — water, movement, or just a quiet moment.",
    ],
    "depression": [
        "One small step could be doing just one gentle thing today — even something tiny counts.",
        "It may help to tell someone you trust — even just 'I've been struggling' — rather than carrying it alone.",
        "Movement, even five minutes of gentle walking, can sometimes shift the heaviness slightly.",
        "You might try not pushing yourself to fix how you feel today, but just allowing yourself to rest in it.",
        "If this has been going on for a while, speaking to a counselor or your doctor could offer real support.",
    ],
    "stress": [
        "It may help to write out everything on your plate and then identify just one thing you can set aside, even briefly.",
        "You might try breaking the biggest task into one small piece you can start without needing to finish.",
        "Building in even a ten-minute rest — a real pause, not scrolling — can reset your capacity a little.",
        "Sometimes saying no to one thing creates space for everything else to feel more manageable.",
        "It may help to ask yourself which of these demands actually belongs to you, and which you're carrying for others.",
    ],
    "sleep": [
        "You might try keeping a consistent wake time even on hard nights — it can help reset your rhythm over time.",
        "It may help to write down tomorrow's worries before bed, so your mind doesn't need to keep running through them.",
        "Reducing screen light in the hour before sleep can make a real difference in how quickly you settle.",
        "A short wind-down routine — even five minutes of something calming — signals to your body that it's safe to rest.",
        "If your mind races at bedtime, a slow breathing practice or a gentle body scan can sometimes help quieten it.",
    ],
    "loneliness": [
        "You might try reaching out to someone, even with something small — a text or a check-in — to create a moment of connection.",
        "It may help to seek out spaces where you share something in common with others, rather than forcing social situations.",
        "One small step could be allowing yourself to acknowledge that connection is a genuine need, not a weakness.",
        "Sometimes online communities or support groups can bridge the gap when in-person connection feels hard to find.",
        "It may be worth speaking to a counselor — not because something is wrong, but because having someone truly listen can help.",
    ],
    "self_esteem": [
        "You might try noticing one thing you did well today — even something small — and letting it count.",
        "It may help to speak to yourself the way you would speak to a friend going through the same thing.",
        "One small step could be pausing before a harsh self-judgment and asking whether it's actually true.",
        "Comparison tends to amplify what's missing — you might try limiting the inputs that trigger that loop.",
        "Therapy or counseling can be a helpful space to work through deep-rooted self-critical patterns.",
    ],
    "grief": [
        "It may help to allow the feelings to come rather than pushing them away — grief needs space to move through.",
        "You might try doing something that honours the person or thing you've lost, in whatever small way feels right.",
        "One small step could be reaching out to someone who knew them, or who simply knows how to listen.",
        "Grief is not linear, and having difficult days long after a loss is completely normal.",
        "If the grief feels too heavy to carry alone, speaking to a grief counselor can provide real support.",
    ],
    "anger": [
        "You might try naming what the anger is actually about — often there's a hurt or unmet need underneath it.",
        "It may help to physically release the energy first — walking, movement — before trying to process the emotion.",
        "One small step could be waiting a short time before responding in moments when anger peaks.",
        "Journaling what you're angry about, without filtering it, can sometimes help you understand what's driving it.",
        "If the anger keeps returning, speaking to a counselor can help explore what's beneath the surface.",
    ],
    "relationships": [
        "You might try expressing your own feelings using 'I' statements rather than focusing on what the other person did.",
        "It may help to choose a calm, low-pressure moment for an important conversation rather than in the heat of it.",
        "One small step could be asking what the other person is actually needing, even if that's hard to hear.",
        "Relationships often hit sticking points because both people have a need that isn't being met — understanding that can shift things.",
        "If the pattern keeps repeating, speaking to a couples counselor or therapist individually can offer a fresh perspective.",
    ],
}

_DEFAULT_GUIDANCE = [
    "You might try talking to someone you trust about what's been going on.",
    "It may help to give yourself permission to not have it all figured out right now.",
    "One small step could be reaching out to a counselor or support line if this feels too heavy to carry alone.",
]

# ---------------------------------------------------------------------------
# Follow-up question templates (3 per category)
# ---------------------------------------------------------------------------

_FOLLOWUPS: dict[str, list[str]] = {
    "anxiety": [
        "What feels like the most overwhelming part of this right now?",
        "Has this been something that comes and goes, or does it feel more constant lately?",
        "Is there a specific situation that seems to trigger it most?",
    ],
    "depression": [
        "How long have you been feeling this way?",
        "Is there anything — even something small — that's felt slightly easier recently?",
        "Would you like to share a bit more about what your days have been like?",
    ],
    "stress": [
        "Which part of this feels most urgent or hardest to set down?",
        "Has it been building for a while, or did something specific happen recently?",
        "What would even a small amount of relief look like for you right now?",
    ],
    "sleep": [
        "How long has sleep been difficult for you?",
        "What tends to go through your mind when you can't sleep?",
        "Does this happen every night, or does it come and go?",
    ],
    "loneliness": [
        "Is there someone in your life you feel you could reach out to, even a little?",
        "Has this been getting worse recently, or has it been a longer-term feeling?",
        "What kind of connection do you find yourself missing most?",
    ],
    "self_esteem": [
        "When did you first start feeling this way about yourself?",
        "Is there a specific situation that brings these feelings up most strongly?",
        "What would feeling 'enough' actually look like for you?",
    ],
    "grief": [
        "Would you like to tell me a little about them, or about what you've lost?",
        "How are you taking care of yourself through this?",
        "Is there someone around you who has been supportive?",
    ],
    "anger": [
        "What do you think is underneath the anger — is there a hurt or injustice driving it?",
        "Has anything specific happened recently that's brought this to the surface?",
        "How does the anger tend to show up for you — in your body, your thoughts, your behaviour?",
    ],
    "relationships": [
        "What feels like the hardest part of this situation right now?",
        "Have you been able to talk to the other person about how you're feeling?",
        "Is this something that's been building for a while, or did something specific shift recently?",
    ],
}

_DEFAULT_FOLLOWUPS = [
    "Would you like to tell me a bit more about what's been going on?",
    "How long have you been feeling this way?",
    "What feels most difficult about this right now?",
]

# ---------------------------------------------------------------------------
# Theme extraction from corpus examples
# ---------------------------------------------------------------------------

_THEME_KEYWORDS: dict[str, str] = {
    "breath": "focusing on slow, deliberate breathing",
    "grounding": "grounding yourself in the present moment",
    "calm": "finding moments of calm in the middle of the noise",
    "sleep": "giving your body the rest it needs",
    "rest": "making rest a genuine priority rather than an afterthought",
    "routine": "building a consistent daily rhythm",
    "talk": "talking to someone you trust about this",
    "reach out": "reaching out to someone who can listen",
    "support": "letting others offer support",
    "trust": "leaning on the people in your life",
    "self-compassion": "treating yourself with the same kindness you'd offer a friend",
    "self compassion": "treating yourself with the same kindness you'd offer a friend",
    "forgive": "practising a little self-forgiveness",
    "kind": "being genuinely kind to yourself",
    "small": "breaking things down into smaller, more manageable steps",
    "one step": "focusing on just one thing at a time",
    "step": "taking one step at a time rather than facing everything at once",
    "griev": "allowing grief its space rather than pushing it away",
    "mourn": "giving yourself permission to mourn properly",
    "loss": "honouring what you've lost in whatever way feels right",
    "express": "finding a healthy outlet to express what you are feeling",
    "journal": "writing out your thoughts to help untangle them",
    "counselor": "speaking with a counsellor or therapist",
    "therapist": "speaking with a counsellor or therapist",
    "professional": "speaking with a mental health professional",
    "doctor": "talking to your doctor about how you have been feeling",
}


def _extract_theme(examples: list[dict]) -> Optional[str]:
    """
    Extract a brief supportive theme from the top retrieved corpus examples.
    Scans the context and response text of up to 3 examples for known themes.
    """
    if not examples:
        return None
    for ex in examples[:3]:
        text = (ex.get("context", "") + " " + ex.get("response", "")).lower()
        for keyword, theme in _THEME_KEYWORDS.items():
            if keyword in text:
                return theme
    return None


# ---------------------------------------------------------------------------
# Deterministic variation selector
# ---------------------------------------------------------------------------

def _pick(options: list[str], seed: str, offset: int = 0) -> str:
    """
    Deterministically pick from a list using an MD5 hash of the seed string.
    Ensures different input messages get different template variants without
    randomness — same message always gets the same response.
    """
    if not options:
        return ""
    digest = int(hashlib.md5((seed + str(offset)).encode()).hexdigest(), 16)
    return options[digest % len(options)]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _is_greeting(text: str) -> bool:
    return bool(_GREETING_PATTERN.match(text.strip()))


def _is_thanks(text: str) -> bool:
    return bool(_THANKS_PATTERN.match(text.strip()))


def _is_affirmation(text: str) -> bool:
    return bool(_AFFIRMATION_PATTERN.match(text.strip()))


def _word_count(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def generate_local_response(
    user_message: str,
    predicted_category: Optional[str],
    classifier_confidence: float,
    is_relevant: bool,
    relevance_score: float,
    retrieved_examples: list[dict],
    session_history: Optional[list[dict]] = None,
) -> str:
    """
    Generate a fully local, retrieval-grounded empathetic response.

    Zero external API calls.  100% offline.

    Parameters
    ----------
    user_message          : The sanitised user input string
    predicted_category    : Classifier output (None if model unavailable)
    classifier_confidence : Confidence score [0, 1] for predicted_category
    is_relevant           : Whether the embedder relevance check passed
    relevance_score       : Raw cosine-similarity relevance score
    retrieved_examples    : Top-K corpus examples from the embedder
    session_history       : Recent conversation turns (unused directly but
                            reserved for future context-awareness extension)

    Returns
    -------
    str — A complete, natural-language supportive response
    """
    msg = user_message.strip()
    seed = msg[:80]  # Deterministic variation seed

    # ── Special case: pure greeting ───────────────────────────────────────────
    if _is_greeting(msg):
        options = [
            "Hi there! I'm MindBridge, and I'm here to listen. How are you feeling today?",
            "Hello! I'm glad you're here. How are you doing right now?",
            "Hey — welcome. I'm here whenever you're ready to talk. How are you feeling?",
            "Hi! I'm here to support you. What's on your mind today?",
        ]
        return _pick(options, seed)

    # ── Special case: thanks ──────────────────────────────────────────────────
    if _is_thanks(msg):
        options = [
            "You're very welcome — I'm here whenever you need to talk. \U0001f499",
            "Of course. Please don't hesitate to come back if you need to share more.",
            "I'm glad I could help a little. Take care of yourself, and reach out any time.",
        ]
        return _pick(options, seed)

    # ── Special case: short affirmation / one-word reply ─────────────────────
    if _is_affirmation(msg) or (_word_count(msg) <= 2 and not is_relevant):
        options = [
            "I'm still here with you. Take your time — share whatever feels right.",
            "That's okay. I'm here whenever you're ready to say more.",
            "No pressure at all. I'm listening whenever you want to continue.",
        ]
        return _pick(options, seed)

    # ── Special case: off-topic / irrelevant message ──────────────────────────
    if not is_relevant:
        options = [
            (
                "I'm best at supporting people through emotional challenges and mental wellbeing. "
                "That said, I'm still here — is there something you're feeling or going through "
                "that you'd like to talk about?"
            ),
            (
                "That's a bit outside what I'm set up to help with, but if there's something "
                "you're feeling or experiencing that you'd like to share, I'm listening."
            ),
            (
                "I'm not quite the right fit for that question, but if there's anything on your "
                "heart or mind that you'd like to talk through, I'm here."
            ),
        ]
        return _pick(options, seed)

    # ── Low confidence or unknown category ───────────────────────────────────
    low_confidence = (
        predicted_category is None
        or predicted_category == "ambiguous"
        or classifier_confidence < CONFIDENCE_THRESHOLD
    )

    if low_confidence:
        theme = _extract_theme(retrieved_examples)
        parts = [
            _pick([
                "It sounds like you're going through something difficult right now.",
                "I can hear that something has been weighing on you.",
                "Thank you for sharing that — it takes courage to put these things into words.",
                "It sounds like you've been carrying something that matters.",
            ], seed),
        ]
        if theme:
            parts.append(f"One thing that sometimes helps in moments like this is {theme}.")
        parts.append(_pick([
            "Would you like to tell me a little more about what's been happening?",
            "I'm here to listen — feel free to share as much or as little as feels right.",
            "What feels most difficult about this right now?",
            "How long have you been feeling this way?",
        ], seed, offset=1))
        return " ".join(parts)

    # ── Main path: category-aware structured response ─────────────────────────
    cat = predicted_category

    # PART 1 — Acknowledgement
    ack_options = _ACKNOWLEDGEMENTS.get(cat, _DEFAULT_ACKNOWLEDGEMENTS)
    acknowledgement = _pick(ack_options, seed, offset=0)

    # PART 2 — Retrieval-grounded theme (extracted from safe corpus examples)
    safe_examples = [ex for ex in retrieved_examples if ex.get("category") != "crisis"]
    theme = _extract_theme(safe_examples)

    # PART 3 — Practical guidance
    guidance_options = _GUIDANCE.get(cat, _DEFAULT_GUIDANCE)
    guidance = _pick(guidance_options, seed, offset=2)

    # PART 4 — Follow-up question (omit for very short / vague messages)
    include_followup = _word_count(msg) >= 5
    followup_options = _FOLLOWUPS.get(cat, _DEFAULT_FOLLOWUPS)
    followup = _pick(followup_options, seed, offset=3) if include_followup else ""

    # ── Assemble response ─────────────────────────────────────────────────────
    parts = [acknowledgement]

    if theme:
        bridge_options = [
            f"Something that often helps in moments like this is {theme}.",
            f"One thing worth considering is {theme}.",
            f"Many people find that {theme} can make a real difference.",
        ]
        parts.append(_pick(bridge_options, seed, offset=1))

    parts.append(guidance)

    if followup:
        parts.append(followup)

    return " ".join(parts)
