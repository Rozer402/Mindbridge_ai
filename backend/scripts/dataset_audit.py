"""
dataset_audit.py — Corpus audit script for MindBridge AI classifier v2
Reads backend/corpus/mental_health_corpus.json and produces a full audit.
Run from backend/ directory:
    python scripts/dataset_audit.py
"""
import json
import sys
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

BACKEND_DIR = Path(__file__).resolve().parent.parent
CORPUS_PATH = BACKEND_DIR / "corpus" / "mental_health_corpus.json"
OUTPUT_DIR  = BACKEND_DIR / "datasets" / "classifier_v2"

REQUIRED_FIELDS = {"id", "category", "context", "response"}
KNOWN_CATEGORIES = {
    "anxiety", "depression", "stress", "sleep", "loneliness",
    "self_esteem", "grief", "anger", "relationships", "crisis"
}
MIN_CONTEXT_WORDS = 4  # below this is too short to be useful

def load_corpus():
    with open(CORPUS_PATH, encoding="utf-8") as f:
        return json.load(f)

def sha256_context(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode()).hexdigest()

def token_overlap_ratio(a: str, b: str) -> float:
    """Jaccard similarity on word tokens (lowercase)."""
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)

def audit_corpus():
    data = load_corpus()
    total = len(data)

    # ── Field completeness ────────────────────────────────────────────────────
    malformed = []
    for idx, item in enumerate(data):
        missing = REQUIRED_FIELDS - set(item.keys())
        empty   = {f for f in REQUIRED_FIELDS if f in item and not str(item.get(f, "")).strip()}
        if missing or empty:
            malformed.append({
                "index": idx,
                "id": item.get("id", "MISSING"),
                "issues": list(missing) + [f"{f}=empty" for f in empty]
            })

    # ── Category counts & unexpected categories ───────────────────────────────
    category_counts = Counter(item.get("category", "MISSING") for item in data)
    unexpected_categories = {
        cat: count for cat, count in category_counts.items()
        if cat not in KNOWN_CATEGORIES
    }

    # ── Exact duplicates (context hash) ───────────────────────────────────────
    context_hash_map = defaultdict(list)
    for idx, item in enumerate(data):
        ctx = item.get("context", "")
        h = sha256_context(ctx)
        context_hash_map[h].append({
            "index": idx,
            "id": item.get("id"),
            "category": item.get("category"),
            "context": ctx
        })

    exact_dup_groups = [
        {"context": entries[0]["context"], "ids": [e["id"] for e in entries], "indices": [e["index"] for e in entries]}
        for entries in context_hash_map.values()
        if len(entries) > 1
    ]

    exact_dup_count = sum(len(g["ids"]) - 1 for g in exact_dup_groups)
    unique_contexts = len(context_hash_map)

    # ── Near-duplicates via Jaccard (pairwise among unique contexts) ──────────
    # Only check within same category for performance; threshold 0.8
    NEAR_DUP_THRESHOLD = 0.80
    unique_items = [next(iter(entries)) for entries in context_hash_map.values()]
    by_category = defaultdict(list)
    for item in unique_items:
        by_category[item["category"]].append(item)

    near_dup_pairs = []
    for cat, items in by_category.items():
        contexts = [it["context"] for it in items]
        n = len(contexts)
        for i in range(n):
            for j in range(i + 1, n):
                ratio = token_overlap_ratio(contexts[i], contexts[j])
                if ratio >= NEAR_DUP_THRESHOLD:
                    near_dup_pairs.append({
                        "category": cat,
                        "id_a": items[i]["id"],
                        "id_b": items[j]["id"],
                        "context_a": contexts[i],
                        "context_b": contexts[j],
                        "jaccard_similarity": round(ratio, 4)
                    })

    # ── Too-short contexts ─────────────────────────────────────────────────────
    short_examples = [
        {"index": idx, "id": item.get("id"), "category": item.get("category"),
         "context": item.get("context"), "word_count": len(str(item.get("context","")).split())}
        for idx, item in enumerate(data)
        if len(str(item.get("context","")).split()) < MIN_CONTEXT_WORDS
    ]

    # ── Questionable labels ───────────────────────────────────────────────────
    # Heuristic: crisis keywords in non-crisis examples
    CRISIS_KEYWORDS = {
        "suicide", "suicidal", "kill myself", "end my life", "can't go on",
        "want to die", "no reason to live", "self-harm", "cutting myself",
        "hurting myself", "harm myself", "overdose"
    }
    questionable = []
    for idx, item in enumerate(data):
        cat = item.get("category", "")
        ctx = item.get("context", "").lower()
        if cat != "crisis":
            for kw in CRISIS_KEYWORDS:
                if kw in ctx:
                    questionable.append({
                        "index": idx,
                        "id": item.get("id"),
                        "category": cat,
                        "context": item.get("context"),
                        "flag_reason": f"crisis keyword found: '{kw}' in non-crisis example"
                    })
                    break

    # Also flag items where category label may be ambiguous
    LABEL_AMBIGUITY_RULES = [
        ("depression", ["suicid", "hopeless", "no reason to live"]),
        ("anxiety", ["panic attack", "heart races", "can't breathe"]),
        ("sleep",   ["depressed", "empty", "no motivation"]),
        ("stress",  ["can't cope", "overwhelmed", "breaking down"]),
    ]
    for idx, item in enumerate(data):
        cat = item.get("category", "")
        ctx = item.get("context", "").lower()
        for target_cat, signals in LABEL_AMBIGUITY_RULES:
            if cat != target_cat:
                for sig in signals:
                    if sig in ctx:
                        already = any(q["index"] == idx for q in questionable)
                        if not already:
                            questionable.append({
                                "index": idx,
                                "id": item.get("id"),
                                "category": cat,
                                "context": item.get("context"),
                                "flag_reason": f"'{sig}' found — possible mis-label, expected '{target_cat}'"
                            })
                        break

    # ── Crisis count ──────────────────────────────────────────────────────────
    crisis_count = category_counts.get("crisis", 0)

    # ── Per-category distribution ─────────────────────────────────────────────
    distribution = {
        cat: {
            "count": count,
            "pct": round(count / total * 100, 2)
        }
        for cat, count in sorted(category_counts.items(), key=lambda x: -x[1])
    }

    # ── Unique examples per category (after dedup) ────────────────────────────
    unique_by_cat = Counter(item["category"] for item in unique_items)

    # ── Recommendations ───────────────────────────────────────────────────────
    TARGET_MIN = 100  # target unique examples per category for robust stratified split
    recommendations = []

    recommendations.append(
        f"CRITICAL: {exact_dup_count} exact duplicate contexts detected across {len(exact_dup_groups)} "
        f"duplicate groups. These must be removed before any new split — effective unique corpus "
        f"size is {unique_contexts} (not {total})."
    )

    if near_dup_pairs:
        recommendations.append(
            f"WARNING: {len(near_dup_pairs)} near-duplicate pairs (Jaccard >= {NEAR_DUP_THRESHOLD}) "
            "found within categories. Review before expansion."
        )

    for cat, ucount in sorted(unique_by_cat.items(), key=lambda x: x[1]):
        gap = TARGET_MIN - ucount
        if gap > 0:
            recommendations.append(
                f"Category '{cat}': only {ucount} unique examples — needs +{gap} to reach target of {TARGET_MIN}."
            )
        else:
            recommendations.append(
                f"Category '{cat}': {ucount} unique examples — at or above target of {TARGET_MIN}. ✓"
            )

    recommendations.append(
        "Crisis category: expand CAREFULLY. Use only professionally-vetted or clinician-authored content. "
        "Do NOT use Reddit/social-media scraped suicide posts. Target 100 unique, clinically-appropriate examples."
    )
    recommendations.append(
        "External dataset candidates: "
        "(1) EmotionLines (MIT License), "
        "(2) DailyDialog (CC BY-NC-SA), "
        "(3) IMDB Movie Review subset for sentiment baselines, "
        "(4) HuggingFace 'dair-ai/emotion' (CC BY 4.0), "
        "(5) CounselChat (public domain, professional therapist responses). "
        "Each requires license review before use."
    )
    recommendations.append(
        "Ethical requirement: All imported data must be reviewed for PII, crisis content, "
        "and harmful stereotypes before inclusion. Obtain IRB or equivalent ethics clearance "
        "if any real user conversations are used."
    )
    recommendations.append(
        "Pipeline requirement: Before next training run, deduplicate corpus by context hash, "
        "then group-aware stratified split so no duplicate pair straddles train/test boundary."
    )

    # ── Sample examples per category (unique only, first 3) ──────────────────
    cat_samples = defaultdict(list)
    seen_hashes = set()
    for item in data:
        h = sha256_context(item.get("context", ""))
        cat = item.get("category", "MISSING")
        if h not in seen_hashes and len(cat_samples[cat]) < 3:
            cat_samples[cat].append({
                "id": item.get("id"),
                "context": item.get("context"),
                "word_count": len(str(item.get("context","")).split())
            })
            seen_hashes.add(h)

    # ── Assemble audit JSON ───────────────────────────────────────────────────
    audit = {
        "corpus_path": str(CORPUS_PATH),
        "total_examples": total,
        "unique_examples": unique_contexts,
        "exact_duplicate_contexts": exact_dup_count,
        "exact_duplicate_groups": len(exact_dup_groups),
        "near_duplicate_pairs": len(near_dup_pairs),
        "categories": {
            cat: {
                "total_count": category_counts.get(cat, 0),
                "unique_count": unique_by_cat.get(cat, 0),
                "duplicate_count": category_counts.get(cat, 0) - unique_by_cat.get(cat, 0),
                "pct_of_total": round(category_counts.get(cat, 0) / total * 100, 2)
            }
            for cat in sorted(KNOWN_CATEGORIES)
        },
        "unexpected_categories": unexpected_categories,
        "category_distribution": distribution,
        "duplicates": exact_dup_groups[:20],  # first 20 groups
        "near_duplicate_pairs": near_dup_pairs[:20],  # first 20
        "malformed_examples": malformed,
        "short_examples": short_examples,
        "questionable_labels": questionable,
        "crisis_examples_count": crisis_count,
        "crisis_examples_unique": unique_by_cat.get("crisis", 0),
        "category_samples": dict(cat_samples),
        "recommendations": recommendations
    }

    # ── Write JSON ─────────────────────────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = OUTPUT_DIR / "dataset_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    # ── Human-readable console summary ────────────────────────────────────────
    print("=" * 70)
    print("MINDBRIDGE AI — DATASET AUDIT REPORT")
    print("=" * 70)
    print(f"\nCorpus: {CORPUS_PATH}")
    print(f"\n{'─'*50}")
    print(f"  Total records in file:     {total}")
    print(f"  Unique context strings:    {unique_contexts}")
    print(f"  Exact duplicate contexts:  {exact_dup_count}  (in {len(exact_dup_groups)} groups)")
    print(f"  Near-duplicate pairs:      {len(near_dup_pairs)}  (Jaccard >= {NEAR_DUP_THRESHOLD})")
    print(f"  Malformed records:         {len(malformed)}")
    print(f"  Too-short contexts:        {len(short_examples)}  (< {MIN_CONTEXT_WORDS} words)")
    print(f"  Questionable labels:       {len(questionable)}")
    print(f"\n{'─'*50}")
    print("  CATEGORY BREAKDOWN (total | unique | dupes | % of file):")
    print(f"  {'Category':<16} {'Total':>7} {'Unique':>7} {'Dupes':>7} {'% file':>7}")
    print(f"  {'─'*44}")
    for cat in sorted(KNOWN_CATEGORIES):
        tc = category_counts.get(cat, 0)
        uc = unique_by_cat.get(cat, 0)
        dc = tc - uc
        pct = tc / total * 100
        print(f"  {cat:<16} {tc:>7} {uc:>7} {dc:>7} {pct:>6.1f}%")
    if unexpected_categories:
        print(f"\n  ⚠ UNEXPECTED CATEGORIES: {unexpected_categories}")

    print(f"\n{'─'*50}")
    print("  CRISIS EXAMPLES:")
    print(f"    Total crisis records:  {crisis_count}")
    print(f"    Unique crisis records: {unique_by_cat.get('crisis', 0)}")

    print(f"\n{'─'*50}")
    print("  EXACT DUPLICATE GROUPS (showing up to 5):")
    for g in exact_dup_groups[:5]:
        print(f"    IDs: {g['ids']} → context: \"{g['context'][:60]}...\"")

    if near_dup_pairs:
        print(f"\n{'─'*50}")
        print("  NEAR-DUPLICATE PAIRS (Jaccard >= 0.80, showing up to 5):")
        for p in near_dup_pairs[:5]:
            print(f"    [{p['category']}] J={p['jaccard_similarity']} | A: \"{p['context_a'][:45]}...\"")
            print(f"                                          | B: \"{p['context_b'][:45]}...\"")

    if questionable:
        print(f"\n{'─'*50}")
        print("  QUESTIONABLE LABELS (showing up to 5):")
        for q in questionable[:5]:
            print(f"    [{q['category']}] id={q['id']} — {q['flag_reason']}")
            print(f"    context: \"{q['context']}\"")

    print(f"\n{'─'*50}")
    print("  SAMPLE EXAMPLES PER CATEGORY (unique, first 3):")
    for cat in sorted(KNOWN_CATEGORIES):
        samples = cat_samples.get(cat, [])
        print(f"\n  [{cat.upper()}]")
        for s in samples:
            wc = s["word_count"]
            quality = "✓ useful" if wc >= MIN_CONTEXT_WORDS else "⚠ too short"
            print(f"    id={s['id']} ({wc}w) {quality}: \"{s['context']}\"")

    print(f"\n{'─'*50}")
    print("  RECOMMENDATIONS:")
    for i, r in enumerate(recommendations, 1):
        print(f"\n  {i}. {r}")

    print(f"\n{'─'*50}")
    print(f"\n  Audit report saved to: {audit_path}")
    print("=" * 70)

    return audit

if __name__ == "__main__":
    audit_corpus()
