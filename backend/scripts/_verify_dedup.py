"""Quick independent verification of the deduplicated corpus."""
import json
import hashlib
from collections import Counter
from pathlib import Path

BACKEND = Path(__file__).parent.parent

orig   = json.load(open(BACKEND / "corpus" / "mental_health_corpus.json", encoding="utf-8"))
deduped = json.load(open(BACKEND / "corpus" / "mental_health_corpus_deduped.json", encoding="utf-8"))

print("=== INDEPENDENT VERIFICATION ===")
print(f"Original corpus size:   {len(orig)}")
print(f"Deduped corpus size:    {len(deduped)}")

# 1. No duplicate normalized contexts
hashes = [hashlib.sha256(r["context"].strip().lower().encode()).hexdigest() for r in deduped]
assert len(hashes) == len(set(hashes)), "FAIL: duplicates still present!"
print("No duplicate contexts remaining: PASS")

# 2. All required fields
required = {"id", "category", "context", "response"}
bad = [r.get("id", "?") for r in deduped if not required.issubset(set(r.keys()))]
assert not bad, f"FAIL: malformed records: {bad}"
print("All required fields present: PASS")

# 3. All 10 categories
known = {"anxiety","depression","stress","sleep","loneliness","self_esteem","grief","anger","relationships","crisis"}
cats = Counter(r["category"] for r in deduped)
assert set(cats.keys()) == known, f"FAIL: {set(cats.keys()) ^ known}"
print("All 10 categories present: PASS")

# 4. Crisis count
assert cats["crisis"] == 30, f"FAIL: crisis count {cats['crisis']} != 30"
print(f"Crisis count = {cats['crisis']}: PASS")

# 5. Counts match audit
expected = {"anger":35,"anxiety":15,"crisis":30,"depression":15,"grief":55,
            "loneliness":15,"relationships":55,"self_esteem":15,"sleep":15,"stress":15}
for cat, exp in expected.items():
    assert cats[cat] == exp, f"FAIL: {cat} expected {exp} got {cats[cat]}"
print("All per-category counts match audit: PASS")

print()
print("Category distribution (deduped):")
print(f"  {'Category':<16} {'Count':>6}  {'%':>7}")
print(f"  {'-'*31}")
for cat in sorted(known):
    c = cats[cat]
    print(f"  {cat:<16} {c:>6}  {c/len(deduped)*100:>6.1f}%")
print(f"  {'-'*31}")
print(f"  {'TOTAL':<16} {len(deduped):>6}  100.0%")

# 6. Original untouched
assert len(orig) == 330, f"FAIL: original modified! {len(orig)}"
print()
print(f"Original corpus UNTOUCHED ({len(orig)} records): PASS")
print()
print("ALL VERIFICATIONS PASSED.")
