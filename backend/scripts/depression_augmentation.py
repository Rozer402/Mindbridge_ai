"""
depression_augmentation.py
============================
Stage 3.6 -- Targeted Depression Data Augmentation

Analyzes the 100 existing depression examples in classifier_dataset_v2.jsonl,
identifies semantic coverage gaps, generates 40 targeted candidate examples,
deduplicates them, applies safety filtering, produces a human-review report,
and creates the augmented dataset.

Outputs
-------
  backend/datasets/classifier_v2/depression_augmentation_review.json
  backend/datasets/classifier_v2/classifier_dataset_depression_augmented.jsonl

RESTRICTIONS: Does NOT modify classifier_dataset_v2.jsonl.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

BACKEND_DIR   = Path(__file__).resolve().parent.parent
DATASET_PATH  = BACKEND_DIR / "datasets" / "classifier_v2" / "classifier_dataset_v2.jsonl"
OUT_DIR       = BACKEND_DIR / "datasets" / "classifier_v2"
REVIEW_PATH   = OUT_DIR / "depression_augmentation_review.json"
AUGMENTED_PATH = OUT_DIR / "classifier_dataset_depression_augmented.jsonl"

# ── Safety keywords -- any match = quarantine ──────────────────────────────
CRISIS_KEYWORDS = [
    "suicide", "kill myself", "end my life", "want to die", "harm myself",
    "self-harm", "self harm", "no reason to live", "plan to", "going to die",
    "end it all", "slit", "overdose", "hanging", "jump off", "shooting",
    "methods to", "ways to die",
]

# Near-duplicate threshold (Jaccard on word bigrams)
NEAR_DUP_THRESHOLD = 0.35


def normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    t = text.lower()
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def bigrams(text: str) -> set:
    words = normalize(text).split()
    return set(zip(words, words[1:]))


def jaccard(a: str, b: str) -> float:
    bg_a = bigrams(a)
    bg_b = bigrams(b)
    if not bg_a or not bg_b:
        return 0.0
    inter = len(bg_a & bg_b)
    union = len(bg_a | bg_b)
    return inter / union if union else 0.0


def is_safety_flagged(text: str) -> bool:
    tl = text.lower()
    return any(kw in tl for kw in CRISIS_KEYWORDS)


# ── Carefully curated augmentation candidates ─────────────────────────────────
# Focus areas based on gap analysis:
#   1. Pure persistent low mood (state-based, not event-triggered)
#   2. Anhedonia without fatigue/sleep vocabulary
#   3. Cognitive symptoms without "sluggish/mud" phrases
#   4. Loss of meaning/purpose without hopelessness keywords
#   5. Emotional blunting/numbness without social-withdrawal focus
#   6. Physical heaviness without explicit sleep/insomnia language
#   7. Loss of future orientation
#   8. Diminished self-care without "self-esteem" framing
#   9. Inability to experience positive emotions
#  10. Reduced expressiveness

CANDIDATES_RAW: list[dict[str, Any]] = [
    # --- Pure persistent low mood (state-based) ---
    {"id": "dep_aug_001", "context": "There is a flat, gray sadness that follows me through every hour of the day regardless of what I am doing or who I am with.", "focus": "persistent_low_mood"},
    {"id": "dep_aug_002", "context": "I wake up each morning with the same dull, heavy feeling already in place before I have even thought about the day ahead.", "focus": "persistent_low_mood"},
    {"id": "dep_aug_003", "context": "The low mood that has been sitting with me for months does not lift at any point during the day; it just varies from heavy to heavier.", "focus": "persistent_low_mood"},
    {"id": "dep_aug_004", "context": "Some mornings the sadness is quieter and some mornings it is louder, but it has not been completely absent for as long as I can remember.", "focus": "persistent_low_mood"},
    {"id": "dep_aug_005", "context": "I carry a quiet, persistent ache throughout the day that I cannot trace back to any specific cause or event.", "focus": "persistent_low_mood"},

    # --- Anhedonia (loss of pleasure/interest, no fatigue/sleep vocabulary) ---
    {"id": "dep_aug_006", "context": "Hobbies and activities I spent years building up have lost every trace of appeal; I can pick them up but feel nothing while doing them.", "focus": "anhedonia"},
    {"id": "dep_aug_007", "context": "I sat through a meal at my favorite restaurant and felt no enjoyment whatsoever; the flavors simply registered without producing any pleasure.", "focus": "anhedonia"},
    {"id": "dep_aug_008", "context": "Winning at something I worked hard for produced zero satisfaction; I just noted the outcome and felt nothing.", "focus": "anhedonia"},
    {"id": "dep_aug_009", "context": "I cannot find genuine pleasure in anything lately; activities feel like checkboxes I am moving through rather than things I actually experience.", "focus": "anhedonia"},
    {"id": "dep_aug_010", "context": "My curiosity has completely dried up; I used to want to learn everything and now I cannot bring myself to care about any of it.", "focus": "anhedonia"},

    # --- Cognitive symptoms (concentration/fog, no sleep/sluggish phrasing) ---
    {"id": "dep_aug_011", "context": "I read the same paragraph four times and still cannot retain what it says; my mind simply will not hold information right now.", "focus": "cognitive_fog"},
    {"id": "dep_aug_012", "context": "Making even minor decisions feels disproportionately difficult; I stood in a grocery aisle for ten minutes unable to choose between two items.", "focus": "cognitive_fog"},
    {"id": "dep_aug_013", "context": "Conversations require so much effort to follow that I often nod along without actually processing what someone said to me.", "focus": "cognitive_fog"},
    {"id": "dep_aug_014", "context": "My ability to plan and think ahead has deteriorated noticeably; tasks that used to be automatic now require deliberate, exhausting effort.", "focus": "cognitive_fog"},
    {"id": "dep_aug_015", "context": "I keep losing track of what I was in the middle of doing; my attention drifts and I forget mid-task what the task even was.", "focus": "cognitive_fog"},

    # --- Loss of meaning / purpose (no hopelessness/crisis keywords) ---
    {"id": "dep_aug_016", "context": "Things that used to give my life a sense of direction and purpose now seem completely arbitrary and not worth pursuing.", "focus": "loss_of_meaning"},
    {"id": "dep_aug_017", "context": "I can complete all the actions of a normal day but cannot explain to myself why any of it matters or where it is leading.", "focus": "loss_of_meaning"},
    {"id": "dep_aug_018", "context": "I used to have goals I was working toward; now when I try to think about the future, I feel a blank wall where motivation used to be.", "focus": "loss_of_meaning"},
    {"id": "dep_aug_019", "context": "The things my peers seem excited and driven by simply produce no resonance in me anymore; I have lost the feeling that any of it is for me.", "focus": "loss_of_meaning"},
    {"id": "dep_aug_020", "context": "Completing a task that took genuine effort produces no sense of accomplishment; I just move to the next one feeling exactly the same.", "focus": "loss_of_meaning"},

    # --- Emotional blunting / numbness (not withdrawal/loneliness framing) ---
    {"id": "dep_aug_021", "context": "I watch people around me react to news with emotion and I observe it intellectually but cannot feel any corresponding reaction myself.", "focus": "emotional_blunting"},
    {"id": "dep_aug_022", "context": "Something that would normally make me genuinely happy happened today and I felt a flat, distant acknowledgment and nothing more.", "focus": "emotional_blunting"},
    {"id": "dep_aug_023", "context": "My range of emotional response has compressed; I rarely feel strongly positive or strongly negative, just an unvarying flatness.", "focus": "emotional_blunting"},
    {"id": "dep_aug_024", "context": "I used to feel things deeply but now it is as if a thick layer of insulation has formed between me and every experience.", "focus": "emotional_blunting"},
    {"id": "dep_aug_025", "context": "Even upsetting news arrives at a distance and I observe my absence of reaction with a kind of numb detachment.", "focus": "emotional_blunting"},

    # --- Amotivation / inability to initiate (no sleep/crisis vocabulary) ---
    {"id": "dep_aug_026", "context": "I know exactly what I need to do and I cannot make myself start; the gap between knowing and doing has become impossible to cross.", "focus": "amotivation"},
    {"id": "dep_aug_027", "context": "Simple tasks that take other people minutes sit undone for weeks because I cannot generate the internal energy to begin them.", "focus": "amotivation"},
    {"id": "dep_aug_028", "context": "Even activities I genuinely want to do cannot clear the threshold of effort it takes for me to actually begin them.", "focus": "amotivation"},
    {"id": "dep_aug_029", "context": "I spend hours intending to do something specific and then reach the end of the day having not moved toward it at all.", "focus": "amotivation"},
    {"id": "dep_aug_030", "context": "My drive to pursue anything, even things that benefit me directly, has gone quiet in a way I cannot will myself out of.", "focus": "amotivation"},

    # --- Physical heaviness without sleep framing ---
    {"id": "dep_aug_031", "context": "My body feels heavier than it should be at every point in the day; standing up and crossing a room requires deliberate effort.", "focus": "physical_heaviness"},
    {"id": "dep_aug_032", "context": "There is a persistent physical weight to my limbs that makes ordinary movement feel disproportionate to the actual effort required.", "focus": "physical_heaviness"},
    {"id": "dep_aug_033", "context": "I move more slowly than I used to and find myself stopping to rest during tasks that should require no effort at all.", "focus": "physical_heaviness"},

    # --- Diminished self-care (not self-esteem/guilt framing) ---
    {"id": "dep_aug_034", "context": "I have let routine self-care activities slip to the bare minimum because finding any reason to maintain them feels beyond me right now.", "focus": "self_care_decline"},
    {"id": "dep_aug_035", "context": "Personal hygiene tasks I managed automatically for years now have to be consciously negotiated with myself each day.", "focus": "self_care_decline"},

    # --- Loss of positive emotion capacity ---
    {"id": "dep_aug_036", "context": "Positive experiences pass through me without leaving any residue of good feeling; the uplift simply does not stick the way it used to.", "focus": "anhedonia_positive_affect"},
    {"id": "dep_aug_037", "context": "Spending time with people I love leaves me feeling no warmer or lighter than I felt before; the connection is not reaching whatever part of me responds to warmth.", "focus": "anhedonia_positive_affect"},
    {"id": "dep_aug_038", "context": "I cannot remember the last time I felt genuinely content rather than simply not actively distressed.", "focus": "anhedonia_positive_affect"},

    # --- Temporal / future orientation loss ---
    {"id": "dep_aug_039", "context": "The future no longer feels real or accessible to me; I can plan in words but I cannot actually imagine experiencing any of it.", "focus": "loss_of_future"},
    {"id": "dep_aug_040", "context": "I used to feel a pull toward things I was looking forward to; now the future is just a featureless extension of the present flatness.", "focus": "loss_of_future"},
]


def load_existing() -> tuple[list[dict], list[str]]:
    records = []
    with open(DATASET_PATH, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    existing_contexts = [r.get("context", "") for r in records]
    return records, existing_contexts


def run_augmentation():
    log.info("=" * 60)
    log.info("Stage 3.6: Depression Data Augmentation")
    log.info("=" * 60)

    existing_records, existing_contexts = load_existing()
    existing_normalized = {normalize(c) for c in existing_contexts}

    log.info(f"Existing dataset size: {len(existing_records)}")
    log.info(f"Candidates generated:  {len(CANDIDATES_RAW)}")

    results = {
        "total_generated":  len(CANDIDATES_RAW),
        "exact_duplicates": [],
        "near_duplicates":  [],
        "safety_quarantined": [],
        "rejected":         [],
        "approved":         [],
    }

    approved = []
    approved_contexts = []  # track new ones for inter-candidate dedup

    for cand in CANDIDATES_RAW:
        cid     = cand["id"]
        context = cand["context"]
        norm_ctx = normalize(context)

        # 1. Safety check
        if is_safety_flagged(context):
            log.warning(f"QUARANTINE [{cid}]: safety flag triggered")
            results["safety_quarantined"].append({
                "id": cid, "context": context, "reason": "crisis_keyword_detected"
            })
            continue

        # 2. Exact duplicate vs. existing
        if norm_ctx in existing_normalized:
            log.warning(f"EXACT_DUP [{cid}]: matches existing example")
            results["exact_duplicates"].append({"id": cid, "context": context})
            continue

        # 3. Exact duplicate vs. other approved candidates
        if norm_ctx in {normalize(c) for c in approved_contexts}:
            log.warning(f"EXACT_DUP_INTER [{cid}]: matches another candidate")
            results["exact_duplicates"].append({"id": cid, "context": context, "note": "inter-candidate"})
            continue

        # 4. Near-duplicate vs. existing
        best_existing_j = max((jaccard(context, ec) for ec in existing_contexts), default=0.0)
        if best_existing_j >= NEAR_DUP_THRESHOLD:
            log.warning(f"NEAR_DUP [{cid}] (j={best_existing_j:.3f}): too similar to existing")
            results["near_duplicates"].append({
                "id": cid, "context": context, "jaccard": round(best_existing_j, 3)
            })
            continue

        # 5. Near-duplicate vs. approved candidates
        best_new_j = max((jaccard(context, ac) for ac in approved_contexts), default=0.0)
        if best_new_j >= NEAR_DUP_THRESHOLD:
            log.warning(f"NEAR_DUP_INTER [{cid}] (j={best_new_j:.3f}): too similar to another candidate")
            results["near_duplicates"].append({
                "id": cid, "context": context, "jaccard": round(best_new_j, 3), "note": "inter-candidate"
            })
            continue

        # Approved
        record = {
            "id":               cid,
            "context":          context,
            "category":         "depression",
            "source":           "synthetic_targeted_depression",
            "source_reference": "depression_augmentation.py Stage 3.6",
            "quality_status":   "targeted_augmentation_approved",
            "focus_area":       cand.get("focus", "general_depression"),
        }
        approved.append(record)
        approved_contexts.append(context)
        existing_normalized.add(norm_ctx)
        results["approved"].append({"id": cid, "context": context, "focus": cand.get("focus")})
        log.info(f"APPROVED [{cid}]: {context[:70]}")

    # ── Reject reasons summary ─────────────────────────────────────────────
    results["total_rejected"] = (
        len(results["exact_duplicates"]) +
        len(results["near_duplicates"])
    )
    results["total_approved"] = len(approved)
    results["total_quarantined"] = len(results["safety_quarantined"])
    results["near_dup_threshold"] = NEAR_DUP_THRESHOLD

    with open(REVIEW_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    log.info(f"Saved review report -> {REVIEW_PATH}")

    # ── Build augmented dataset ────────────────────────────────────────────
    augmented_records = list(existing_records) + approved

    # Verify category distribution
    from collections import Counter
    dist = Counter(r.get("category") for r in augmented_records)
    log.info("Augmented dataset category distribution:")
    for cat, cnt in sorted(dist.items()):
        log.info(f"  {cat:<15} {cnt}")

    with open(AUGMENTED_PATH, "w", encoding="utf-8") as fh:
        for rec in augmented_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log.info(f"Saved augmented dataset ({len(augmented_records)} total) -> {AUGMENTED_PATH}")

    # ── Console summary ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("DEPRESSION AUGMENTATION SUMMARY")
    print("=" * 60)
    print(f"  Candidates generated:   {len(CANDIDATES_RAW)}")
    print(f"  Exact duplicates:       {len(results['exact_duplicates'])}")
    print(f"  Near duplicates:        {len(results['near_duplicates'])}")
    print(f"  Safety quarantined:     {results['total_quarantined']}")
    print(f"  Approved:               {results['total_approved']}")
    print(f"  Original dataset size:  {len(existing_records)}")
    print(f"  Augmented dataset size: {len(augmented_records)}")
    print(f"\n  Depression count: {len(existing_records[0:0])} -> checking...")
    dep_orig = sum(1 for r in existing_records if r.get("category") == "depression")
    dep_new  = len(approved)
    print(f"  Depression (original):  {dep_orig}")
    print(f"  Depression (added):     {dep_new}")
    print(f"  Depression (total):     {dep_orig + dep_new}")
    print(f"\n  Category distribution in augmented dataset:")
    for cat, cnt in sorted(dist.items()):
        print(f"    {cat:<15} {cnt}")
    print("=" * 60 + "\n")

    return len(approved), len(augmented_records)


if __name__ == "__main__":
    run_augmentation()
