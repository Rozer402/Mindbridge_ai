"""Temporary: audit existing depression examples in classifier_dataset_v2.jsonl"""
import json
from pathlib import Path
from collections import Counter

p = Path(__file__).parent.parent / "datasets" / "classifier_v2" / "classifier_dataset_v2.jsonl"
records = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
dep = [r for r in records if r.get("category") == "depression"]

print(f"Total depression examples: {len(dep)}\n")

TAGS = {
    "sleep": ["sleep", "insomnia", "awake", "nightmares", "tired", "rest", "fatigue", "exhaust", "lying"],
    "self_esteem/guilt": ["letting down", "guilt", "imposter", "worth", "failure", "shame", "embarrass", "inadequate", "disappoint"],
    "loneliness/withdrawal": ["alone", "isolated", "lonely", "nobody", "friends", "social", "silent", "invisible", "withdrawn"],
    "anxiety/stress": ["anxious", "nervous", "worry", "panic", "stress", "overwhelm", "pressure", "fear", "scared"],
    "crisis/hopelessness": ["hopeless", "no point", "can't go on", "end", "die", "harm", "suicide"],
    "anhedonia": ["enjoy", "interest", "pleasure", "fun", "hobbies", "used to love", "stopped caring", "numb"],
    "low_motivation": ["motivation", "can't get up", "effort", "pointless", "apathy", "nothing matters"],
    "mood/sadness": ["sad", "empty", "hollow", "gray", "heavy", "bleak", "tearful", "crying", "dark"],
}

source_counts = Counter(r.get("source", "?") for r in dep)
print("Sources:")
for src, cnt in source_counts.most_common():
    print(f"  {src}: {cnt}")
print()

coverage = {tag: [] for tag in TAGS}
untagged = []

for i, d in enumerate(dep):
    ctx = d.get("context", "").lower()
    found = []
    for tag, keywords in TAGS.items():
        if any(kw in ctx for kw in keywords):
            found.append(tag)
            coverage[tag].append(i+1)
    if not found:
        untagged.append((i+1, d.get("context","")))

print("Coverage tag distribution (examples can match multiple tags):")
for tag, indices in coverage.items():
    print(f"  {tag:<30} {len(indices):>3}  (examples: {indices[:5]}{'...' if len(indices)>5 else ''})")
print(f"\n  Untagged (no matching keyword): {len(untagged)}")
for idx, ctx in untagged:
    print(f"    {idx:>3}: {ctx[:80]}")

print("\n--- ALL DEPRESSION EXAMPLES ---")
for i, d in enumerate(dep):
    ctx = d.get("context", "")
    src = d.get("source", "?")
    print(f"{i+1:>3}. [{src[:30]}]  {ctx[:95]}")
