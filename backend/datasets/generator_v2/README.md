# Generator v2 Dataset — Format & Intent

## Purpose

This directory will hold the **fine-tuning dataset for the generator component** of MindBridge AI: a causal language model (initially planned as Qwen2.5-1.5B-Instruct + LoRA) that produces empathetic, evidence-based mental-health support responses.

This dataset is **separate** from the classifier training data in `../classifier_v2/`. The classifier learns to *route* user messages; the generator learns to *respond* to them.

---

## Intended Data Format

Each example is a single JSON object (one per line in `.jsonl` files, or as an array in `.json` files):

```json
{
  "instruction": "You are a compassionate mental health support assistant. Respond empathetically and supportively to the following user message. Do not diagnose. Suggest professional help when appropriate.",
  "input": "I've been feeling really hopeless lately and I can't see any way forward.",
  "output": "What you're describing — that feeling of a door closed with no way through — is one of the heaviest things a person can carry. You're not broken for feeling this way, and you're not alone in it. Can you tell me a little more about what's been going on? Sometimes just naming it out loud can shift something slightly.",
  "category": "depression",
  "source": "curated_seed_v1",
  "quality_tier": "A"
}
```

### Field definitions

| Field | Type | Required | Description |
|---|---|---|---|
| `instruction` | string | Yes | System prompt describing the assistant's role and constraints |
| `input` | string | Yes | The user's raw message (context) |
| `output` | string | Yes | The target empathetic response |
| `category` | string | Yes | Classifier-aligned category (`anxiety`, `depression`, etc.) |
| `source` | string | Yes | Data provenance (`curated_seed_v1`, `counselchat_filtered`, etc.) |
| `quality_tier` | string | Yes | `A` = human-verified, `B` = human-reviewed, `C` = filtered synthetic |

---

## Planned LoRA Fine-tuning Target

**Base model:** `Qwen/Qwen2.5-1.5B-Instruct`  
**Adapter type:** LoRA (rank 8–16, alpha 32)  
**Training framework:** HuggingFace `transformers` + `peft` + `trl` (`SFTTrainer`)  
**Hardware target:** Single consumer GPU (≥12 GB VRAM) or CPU with quantization fallback  
**Expected dataset size at training time:** ≥1,000 high-quality examples minimum

---

## Data Pipeline (Not Yet Implemented)

```
Raw sources (curated seed + filtered external)
        ↓
Deduplication (context hash + Jaccard near-dedup)
        ↓
PII removal (regex + manual review)
        ↓
Category normalization (align with classifier labels)
        ↓
Quality review (human-in-the-loop tier A/B assignment)
        ↓
Source/conversation grouping (no cross-split leakage)
        ↓
Stratified 70 / 15 / 15 split
        ↓
train.jsonl / val.jsonl / test.jsonl
```

The **test split must remain sealed** (not used for any prompt engineering or hyperparameter tuning) until final model evaluation.

---

## Ethical & Licensing Requirements

Before any external data source is imported:

1. **License verification** — confirm the data license permits research and AI training use (CC-BY, MIT, public domain preferred; avoid restrictive NC clauses if planning commercial use).
2. **PII scrub** — remove names, phone numbers, email addresses, location data.
3. **Crisis content handling** — all crisis-adjacent examples (suicidal ideation, self-harm) must be reviewed by a qualified mental-health professional before inclusion. Do NOT use raw Reddit posts.
4. **Consent** — do not use data from users who did not consent to AI training use.
5. **IRB / ethics clearance** — if any real user conversation data is used, obtain institutional review board or equivalent ethics clearance.

---

## Status

> ⏳ **Not yet populated.** Dataset expansion begins after audit review and strategy approval.  
> See `../classifier_v2/dataset_audit.json` for the current corpus quality report.
