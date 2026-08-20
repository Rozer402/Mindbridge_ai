"""
dedup_corpus.py
===============
Deduplicates the MindBridge AI mental-health corpus by normalized context hash.

Rules:
  - Normalize: context.strip().lower()
  - Key:       SHA-256 of normalized context
  - Keep:      First occurrence of each unique context
  - Log:       Every removed duplicate (removed_id → kept_id)
  - Output:    backend/corpus/mental_health_corpus_deduped.json
  - Safety:    NEVER overwrites the original corpus

Usage
-----
    cd backend
    python scripts/dedup_corpus.py
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from collections import Counter
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

BACKEND_DIR  = Path(__file__).resolve().parent.parent
CORPUS_PATH  = BACKEND_DIR / "corpus" / "mental_health_corpus.json"
OUTPUT_PATH  = BACKEND_DIR / "corpus" / "mental_health_corpus_deduped.json"

REQUIRED_FIELDS    = {"id", "category", "context", "response"}
KNOWN_CATEGORIES   = {
    "anxiety", "depression", "stress", "sleep", "loneliness",
    "self_esteem", "grief", "anger", "relationships", "crisis",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def sha256_context(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()


# ── Main ──────────────────────────────────────────────────────────────────────

def deduplicate() -> None:
    # Safety: refuse to overwrite original
    if OUTPUT_PATH.resolve() == CORPUS_PATH.resolve():
        logger.error("OUTPUT_PATH == CORPUS_PATH — aborting to protect original corpus.")
        sys.exit(1)

    logger.info(f"Loading corpus from {CORPUS_PATH} ...")
    with open(CORPUS_PATH, encoding="utf-8") as f:
        data: list[dict] = json.load(f)

    original_count = len(data)
    logger.info(f"Loaded {original_count} records.")

    seen_hashes: dict[str, str] = {}   # hash → first-seen id
    unique_records: list[dict] = []
    removed_log: list[dict]   = []

    for item in data:
        ctx  = item.get("context", "")
        h    = sha256_context(ctx)
        item_id = item.get("id", "UNKNOWN")

        if h not in seen_hashes:
            seen_hashes[h] = item_id
            unique_records.append(item)
        else:
            kept_id = seen_hashes[h]
            removed_log.append({
                "removed_id": item_id,
                "duplicate_of": kept_id,
                "context_preview": ctx[:80],
            })
            logger.info(f"  DUPLICATE removed: id={item_id!r} is identical to id={kept_id!r} | "
                        f"context: \"{ctx[:60]}...\"")

    unique_count   = len(unique_records)
    removed_count  = original_count - unique_count

    # ── Post-dedup validation ─────────────────────────────────────────────────
    logger.info("Running post-dedup validation ...")

    # 1. No remaining duplicates
    check_hashes = [sha256_context(r["context"]) for r in unique_records]
    if len(check_hashes) != len(set(check_hashes)):
        logger.error("VALIDATION FAILED: duplicate hashes still present after dedup!")
        sys.exit(1)

    # 2. All required fields present
    bad_records = []
    for r in unique_records:
        missing = REQUIRED_FIELDS - set(r.keys())
        empty   = {f for f in REQUIRED_FIELDS if f in r and not str(r.get(f, "")).strip()}
        if missing or empty:
            bad_records.append({"id": r.get("id"), "missing": list(missing), "empty": list(empty)})
    if bad_records:
        logger.error(f"VALIDATION FAILED: {len(bad_records)} malformed records: {bad_records}")
        sys.exit(1)

    # 3. All categories known
    cat_counts = Counter(r.get("category") for r in unique_records)
    unexpected = {c for c in cat_counts if c not in KNOWN_CATEGORIES}
    if unexpected:
        logger.error(f"VALIDATION FAILED: unexpected categories: {unexpected}")
        sys.exit(1)

    # 4. All 10 expected categories still present
    missing_cats = KNOWN_CATEGORIES - set(cat_counts.keys())
    if missing_cats:
        logger.error(f"VALIDATION FAILED: these categories disappeared after dedup: {missing_cats}")
        sys.exit(1)

    # 5. Crisis check
    crisis_count = cat_counts.get("crisis", 0)

    logger.info("All validation checks passed.")

    # ── Write output ──────────────────────────────────────────────────────────
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(unique_records, f, indent=2, ensure_ascii=False)
    logger.info(f"Deduplicated corpus written to {OUTPUT_PATH}")

    # ── Console summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("CORPUS DEDUPLICATION SUMMARY")
    print("=" * 60)
    print(f"  Original records:       {original_count}")
    print(f"  Unique records:         {unique_count}")
    print(f"  Duplicates removed:     {removed_count}")
    print()
    print("  CATEGORY DISTRIBUTION (unique examples only):")
    print(f"  {'Category':<18} {'Count':>6}  {'%':>6}")
    print(f"  {'-'*32}")
    for cat in sorted(KNOWN_CATEGORIES):
        cnt = cat_counts.get(cat, 0)
        pct = cnt / unique_count * 100
        print(f"  {cat:<18} {cnt:>6}  {pct:>5.1f}%")
    print(f"  {'-'*32}")
    print(f"  {'TOTAL':<18} {unique_count:>6}  100.0%")
    print()
    print(f"  Crisis examples (unique): {crisis_count}")
    print()

    if removed_log:
        print(f"  REMOVED DUPLICATES ({len(removed_log)} total):")
        for entry in removed_log:
            print(f"    {entry['removed_id']}  →  duplicate of  {entry['duplicate_of']}")

    print("=" * 60)
    print(f"\n  Output: {OUTPUT_PATH}")
    print(f"  Original corpus UNCHANGED: {CORPUS_PATH}")

    # Verify original is intact
    with open(CORPUS_PATH, encoding="utf-8") as f:
        reloaded = json.load(f)
    assert len(reloaded) == original_count, "Original corpus was modified! Aborting."
    print(f"  Original corpus integrity check: PASSED ({len(reloaded)} records)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    deduplicate()
