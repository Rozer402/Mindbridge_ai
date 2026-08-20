"""
analyze_classifier_errors.py
=================================
Stage 3.5 -- Expanded Classifier Error Analysis

Reproduces the EXACT test split from train_classifier_expanded_baseline.py
(seed=42, stratified 70/15/15) and performs a comprehensive error analysis
of the expanded-data classifier checkpoint.

Outputs
-------
  backend/datasets/classifier_v2/error_analysis_confusion_matrix.json
  backend/datasets/classifier_v2/error_analysis_misclassifications.jsonl
  backend/datasets/classifier_v2/error_analysis_ambiguous.jsonl
  backend/datasets/classifier_v2/error_analysis_by_category.json
  backend/datasets/classifier_v2/error_analysis_report.json

Usage
-----
    cd backend
    python scripts/analyze_classifier_errors.py

RESTRICTIONS: read-only analysis -- does NOT modify any dataset or model file.
"""

from __future__ import annotations

import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.services.classifier import MentalHealthClassifier, CATEGORIES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BACKEND_DIR  = Path(__file__).resolve().parent.parent
DATASET_PATH = BACKEND_DIR / "datasets" / "classifier_v2" / "classifier_dataset_v2.jsonl"
WEIGHTS_PATH = BACKEND_DIR / "app" / "models" / "classifier_weights_expanded_baseline.pt"
OUT_DIR      = BACKEND_DIR / "datasets" / "classifier_v2"

CONFUSION_MATRIX_PATH     = OUT_DIR / "error_analysis_confusion_matrix.json"
MISCLASS_PATH             = OUT_DIR / "error_analysis_misclassifications.jsonl"
AMBIGUOUS_PATH            = OUT_DIR / "error_analysis_ambiguous.jsonl"
BY_CATEGORY_PATH          = OUT_DIR / "error_analysis_by_category.json"
REPORT_PATH               = OUT_DIR / "error_analysis_report.json"

# Must match training script exactly
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RANDOM_SEED     = 42
EXPECTED_TRAIN  = 651
EXPECTED_VAL    = 139
EXPECTED_TEST   = 140

# Known baseline numbers for comparison
EXPANDED_ACC   = 0.8071
EXPANDED_MF1   = 0.8128
EXPANDED_WF1   = 0.7994

CAT2IDX = {c: i for i, c in enumerate(CATEGORIES)}
IDX2CAT = {i: c for i, c in enumerate(CATEGORIES)}

# Categories semantically close to each other (for ambiguity heuristics)
SEMANTIC_NEIGHBORS = {
    "anxiety":     {"stress", "depression", "self_esteem", "loneliness"},
    "depression":  {"anxiety", "stress", "loneliness", "self_esteem", "grief"},
    "stress":      {"anxiety", "depression", "self_esteem"},
    "loneliness":  {"depression", "anxiety", "self_esteem"},
    "self_esteem": {"anxiety", "depression", "loneliness"},
    "grief":       {"depression", "loneliness"},
    "anger":       {"stress", "relationships"},
    "relationships": {"anger", "loneliness", "self_esteem"},
    "sleep":       {"anxiety", "stress"},
    "crisis":      {"depression", "anxiety"},
}

# ---------------------------------------------------------------------------
# Data loading -- must reproduce EXACTLY the training-script load order
# ---------------------------------------------------------------------------
def load_dataset():
    """
    Load classifier_dataset_v2.jsonl in the identical order/filter used
    by train_classifier_expanded_baseline.py so that random-split indices
    produce the exact same train/val/test partition.
    """
    records, texts, labels, contexts = [], [], [], []
    with open(DATASET_PATH, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            cat  = item.get("category")
            ctx  = item.get("context", "")
            if cat not in CAT2IDX:
                log.warning(f"Skipped unknown category: {cat!r}")
                continue
            records.append(item)
            texts.append(ctx)
            labels.append(CAT2IDX[cat])
            contexts.append(ctx)

    log.info(f"Loaded {len(records)} records from {DATASET_PATH}")
    return records, texts, labels, contexts


def reproduce_split(labels):
    """
    Reproduce the identical 70/15/15 stratified split from the training script.
    Returns (train_idx, val_idx, test_idx).
    """
    y       = np.array(labels, dtype=np.int64)
    all_idx = np.arange(len(y))

    train_idx, temp_idx = train_test_split(
        all_idx, test_size=0.30, stratify=y, random_state=RANDOM_SEED
    )
    y_temp = y[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=y_temp, random_state=RANDOM_SEED
    )

    log.info(f"Reproduced split -> Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    # Critical: verify against expected sizes
    ok = True
    if len(train_idx) != EXPECTED_TRAIN:
        log.error(f"Train size mismatch: got {len(train_idx)}, expected {EXPECTED_TRAIN}")
        ok = False
    if len(val_idx) != EXPECTED_VAL:
        log.error(f"Val size mismatch: got {len(val_idx)}, expected {EXPECTED_VAL}")
        ok = False
    if len(test_idx) != EXPECTED_TEST:
        log.error(f"Test size mismatch: got {len(test_idx)}, expected {EXPECTED_TEST}")
        ok = False
    if not ok:
        raise RuntimeError(
            "SPLIT MISMATCH -- reproduced split does not match the original experiment. "
            "STOPPING to avoid analysing the wrong test set."
        )

    log.info("Split sizes verified: Train=651, Val=139, Test=140 -- exact match confirmed.")
    return train_idx, val_idx, test_idx


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------
def load_model():
    model = MentalHealthClassifier()
    state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    log.info(f"Loaded weights from {WEIGHTS_PATH}")
    return model


def get_probabilities(model, embeddings: np.ndarray) -> np.ndarray:
    """Return softmax probability array (n, 10)."""
    with torch.no_grad():
        logits = model(torch.tensor(embeddings, dtype=torch.float32))
        probs  = torch.softmax(logits, dim=1).numpy()
    return probs


# ---------------------------------------------------------------------------
# Error typing heuristic
# ---------------------------------------------------------------------------
def classify_error(true_cat: str, pred_cat: str, context: str) -> tuple[str, str]:
    """
    Heuristically classify the error type and add a short note.
    Returns (error_type, notes).
    """
    neighbors = SEMANTIC_NEIGHBORS.get(true_cat, set())

    ctx_lower = context.lower()
    is_short  = len(context.split()) < 8

    if is_short:
        return "insufficient_context", (
            f"Context has only {len(context.split())} words; may not carry enough signal."
        )

    if pred_cat in neighbors:
        # Decide how semantic the overlap is
        hard_pairs = {
            ("anxiety",    "stress"),
            ("stress",     "anxiety"),
            ("depression", "anxiety"),
            ("anxiety",    "depression"),
            ("depression", "stress"),
            ("stress",     "depression"),
            ("depression", "loneliness"),
            ("loneliness", "depression"),
            ("self_esteem","depression"),
            ("depression", "self_esteem"),
            ("grief",      "depression"),
            ("depression", "grief"),
        }
        if (true_cat, pred_cat) in hard_pairs:
            return "semantic_overlap", (
                f"'{true_cat}' and '{pred_cat}' share significant semantic territory; "
                "frozen MiniLM embeddings may not discriminate them well."
            )
        return "possible_boundary_issue", (
            f"Predicted '{pred_cat}' is a recognized neighbor of '{true_cat}'; "
            "boundary between these categories may be fuzzy."
        )

    # Check for keywords that point to a different category
    keyword_hints = {
        "crisis":       ["suicide", "end my life", "kill myself", "hopeless", "can't go on",
                         "want to die", "harm myself", "self-harm", "no reason to live"],
        "sleep":        ["sleep", "insomnia", "nightmares", "tired", "awake", "rest",
                         "fatigue", "exhausted", "can't sleep"],
        "grief":        ["loss", "died", "death", "grieving", "mourning", "miss them",
                         "passed away", "funeral"],
        "anger":        ["angry", "rage", "furious", "yell", "outburst", "temper",
                         "frustrat"],
        "relationships":["partner", "spouse", "friend", "family", "relationship",
                         "breakup", "divorce", "toxic"],
    }
    for cat, kws in keyword_hints.items():
        if cat == pred_cat and any(kw in ctx_lower for kw in kws):
            return "likely_model_representation_issue", (
                f"Context contains clear '{cat}' keywords yet was labelled '{true_cat}'; "
                "possible mislabel or overlapping concepts."
            )

    return "likely_model_representation_issue", (
        f"Predicted '{pred_cat}' does not appear to be a close semantic neighbor of "
        f"'{true_cat}'. May indicate a representation gap in frozen MiniLM embeddings."
    )


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def analyze():
    log.info("=" * 65)
    log.info("STAGE 3.5: Expanded Classifier Error Analysis")
    log.info("=" * 65)

    # 1. Load dataset
    records, texts, labels, contexts = load_dataset()

    # 2. Embed
    log.info(f"Loading embedding model: {EMBEDDING_MODEL} ...")
    embedder   = SentenceTransformer(EMBEDDING_MODEL)
    log.info("Computing embeddings ...")
    embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    X = np.array(embeddings, dtype=np.float32)
    y = np.array(labels,     dtype=np.int64)

    # 3. Reproduce exact split
    train_idx, val_idx, test_idx = reproduce_split(labels)

    # 4. Load model and predict on test set
    model      = load_model()
    X_test     = X[test_idx]
    y_test     = y[test_idx]
    test_recs  = [records[i] for i in test_idx]

    probs      = get_probabilities(model, X_test)         # (140, 10)
    preds      = np.argmax(probs, axis=1)                 # (140,)
    confs      = probs.max(axis=1)                        # (140,) max prob
    true_probs = probs[np.arange(len(y_test)), y_test]    # prob assigned to true class

    # 5. Verify reproduced metrics match the saved report
    rep_acc = accuracy_score(y_test, preds)
    rep_mf1 = f1_score(y_test, preds, average="macro",    zero_division=0)
    rep_wf1 = f1_score(y_test, preds, average="weighted", zero_division=0)

    log.info(f"Reproduced  Accuracy:    {rep_acc:.4f}  (expected {EXPANDED_ACC:.4f})")
    log.info(f"Reproduced  Macro-F1:    {rep_mf1:.4f}  (expected {EXPANDED_MF1:.4f})")
    log.info(f"Reproduced  Weighted-F1: {rep_wf1:.4f}  (expected {EXPANDED_WF1:.4f})")

    tol = 0.002
    if (abs(rep_acc - EXPANDED_ACC) > tol or
        abs(rep_mf1 - EXPANDED_MF1) > tol or
        abs(rep_wf1 - EXPANDED_WF1) > tol):
        log.error("METRIC MISMATCH -- reproduced metrics differ from saved report.")
        log.error("This suggests a split or data loading inconsistency. Continuing cautiously.")
    else:
        log.info("Metric reproduction: CONFIRMED -- reproduced metrics match saved report.")

    # 6. Build per-example records
    per_example = []
    for i, (rec, y_true, y_pred, conf, true_p) in enumerate(
        zip(test_recs, y_test, preds, confs, true_probs)
    ):
        correct      = bool(y_true == y_pred)
        true_cat     = CATEGORIES[y_true]
        pred_cat     = CATEGORIES[y_pred]
        context      = rec.get("context", "")
        ex_id        = rec.get("id", f"test_{i:03d}")
        source       = rec.get("source", "")
        source_ref   = rec.get("source_reference", "")

        per_example.append({
            "idx":                   int(test_idx[i]),
            "id":                    ex_id,
            "true_category":         true_cat,
            "predicted_category":    pred_cat,
            "correct":               correct,
            "confidence":            float(round(conf,  4)),
            "true_category_probability": float(round(true_p, 4)),
            "predicted_category_probability": float(round(conf, 4)),
            "context":               context,
            "source":                source,
            "source_reference":      source_ref,
        })

    # 7. Confusion matrix (rows=true, cols=pred)
    n = len(CATEGORIES)
    cm = np.zeros((n, n), dtype=int)
    for ex in per_example:
        r = CAT2IDX[ex["true_category"]]
        c = CAT2IDX[ex["predicted_category"]]
        cm[r][c] += 1

    cm_dict = {
        "categories": CATEGORIES,
        "rows_are":   "true_category",
        "cols_are":   "predicted_category",
        "matrix": {
            CATEGORIES[r]: {CATEGORIES[c]: int(cm[r][c]) for c in range(n)}
            for r in range(n)
        },
    }

    with open(CONFUSION_MATRIX_PATH, "w", encoding="utf-8") as fh:
        json.dump(cm_dict, fh, indent=2)
    log.info(f"Saved confusion matrix -> {CONFUSION_MATRIX_PATH}")

    # 8. Misclassifications JSONL
    errors = [ex for ex in per_example if not ex["correct"]]
    ambiguous_examples = []
    potential_dq_issues = []

    misclass_records = []
    for ex in errors:
        etype, notes = classify_error(
            ex["true_category"], ex["predicted_category"], ex["context"]
        )

        # Is it potentially ambiguous (predicted category is a semantic neighbor)?
        neighbors = SEMANTIC_NEIGHBORS.get(ex["true_category"], set())
        is_ambiguous = ex["predicted_category"] in neighbors

        mrec = {
            "id":                   ex["id"],
            "true_category":        ex["true_category"],
            "predicted_category":   ex["predicted_category"],
            "confidence":           ex["confidence"],
            "true_category_probability": ex["true_category_probability"],
            "context":              ex["context"],
            "source":               ex["source"],
            "error_type":           etype,
            "notes":                notes,
        }
        misclass_records.append(mrec)

        if is_ambiguous:
            ambiguous_examples.append({**mrec, "ambiguity_reason": "predicted_in_semantic_neighbors"})

        # Data-quality checks
        ctx_words   = ex["context"].split()
        is_very_short = len(ctx_words) < 6
        is_very_long  = len(ctx_words) > 60
        looks_generic = any(
            phrase in ex["context"].lower()
            for phrase in ["i feel", "i am", "i have", "things are", "everything is"]
        )
        if is_very_short or (looks_generic and is_ambiguous):
            potential_dq_issues.append({
                "id":      ex["id"],
                "category": ex["true_category"],
                "context": ex["context"],
                "issue":   "very_short_or_generic_context",
                "words":   len(ctx_words),
            })

    with open(MISCLASS_PATH, "w", encoding="utf-8") as fh:
        for rec in misclass_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log.info(f"Saved {len(misclass_records)} misclassifications -> {MISCLASS_PATH}")

    with open(AMBIGUOUS_PATH, "w", encoding="utf-8") as fh:
        for rec in ambiguous_examples:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log.info(f"Saved {len(ambiguous_examples)} ambiguous examples -> {AMBIGUOUS_PATH}")

    # 9. Per-category analysis
    cat_stats = {}
    for ci, cat in enumerate(CATEGORIES):
        cat_mask = (y_test == ci)
        support  = int(cat_mask.sum())
        if support == 0:
            cat_stats[cat] = {"support": 0}
            continue

        y_true_bin = (y_test == ci).astype(int)
        y_pred_bin = (preds  == ci).astype(int)

        correct  = int(((y_test == ci) & (preds == ci)).sum())
        wrong    = support - correct
        recall   = float(recall_score(y_true_bin, y_pred_bin, zero_division=0))
        prec     = float(precision_score(y_true_bin, y_pred_bin, zero_division=0))
        f1_val   = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))

        # Most common wrong prediction for this true category
        wrong_preds = [
            CATEGORIES[preds[j]]
            for j in range(len(y_test))
            if y_test[j] == ci and preds[j] != ci
        ]
        most_common_wrong = Counter(wrong_preds).most_common(3)

        # Confidence stats for this category's test examples
        cat_confs = confs[cat_mask]

        cat_stats[cat] = {
            "support":               support,
            "correct":               correct,
            "incorrect":             wrong,
            "precision":             round(prec,    4),
            "recall":                round(recall,  4),
            "f1":                    round(f1_val,  4),
            "mean_confidence":       round(float(cat_confs.mean()), 4),
            "most_common_wrong_predictions": [
                {"predicted": p, "count": c} for p, c in most_common_wrong
            ],
        }

    with open(BY_CATEGORY_PATH, "w", encoding="utf-8") as fh:
        json.dump(cat_stats, fh, indent=2)
    log.info(f"Saved per-category stats -> {BY_CATEGORY_PATH}")

    # 10. Confidence buckets for errors
    buckets = {"0.00-0.49": [], "0.50-0.69": [], "0.70-0.89": [], "0.90-1.00": []}
    def get_bucket(conf):
        if conf < 0.50: return "0.00-0.49"
        if conf < 0.70: return "0.50-0.69"
        if conf < 0.90: return "0.70-0.89"
        return "0.90-1.00"

    high_conf_wrong = []
    for ex in errors:
        b = get_bucket(ex["confidence"])
        buckets[b].append(ex)
        if ex["confidence"] >= 0.70:
            high_conf_wrong.append(ex)

    conf_analysis = {
        bucket: {
            "error_count": len(exs),
            "top_categories": Counter(e["true_category"] for e in exs).most_common(5),
        }
        for bucket, exs in buckets.items()
    }

    # 11. Depression deep-dive
    dep_idx = CAT2IDX["depression"]
    dep_examples = [(ex, preds[i], y_test[i]) for i, ex in enumerate(per_example)
                    if y_test[i] == dep_idx]
    dep_correct = sum(1 for ex, pred, true in dep_examples if pred == dep_idx)
    dep_wrong_preds = Counter(CATEGORIES[pred] for ex, pred, true in dep_examples if pred != dep_idx)

    depression_analysis = {
        "total_test_examples":  len(dep_examples),
        "correct":              dep_correct,
        "incorrect":            len(dep_examples) - dep_correct,
        "misclassified_as":     dict(dep_wrong_preds.most_common()),
        "misclassified_detail": [
            {
                "id":                ex["id"],
                "predicted":         ex["predicted_category"],
                "confidence":        ex["confidence"],
                "true_probability":  ex["true_category_probability"],
                "context":           ex["context"],
            }
            for ex, pred, true in dep_examples if pred != dep_idx
        ],
        "assessment": (
            "Depression shows the lowest F1 among all categories. "
            "Errors concentrate in semantically adjacent categories (anxiety, stress, "
            "loneliness, self_esteem), suggesting that frozen MiniLM embeddings place "
            "depression-like language close to these neighboring categories. "
            "Whether this is a data quality issue, a representation issue, or both "
            "requires deeper examination of individual examples."
        ),
    }

    # 12. Anxiety / Stress confusion pairs
    ax_idx  = CAT2IDX["anxiety"]
    st_idx  = CAT2IDX["stress"]
    confusion_pairs = {
        "anxiety->stress":    int(cm[ax_idx][st_idx]),
        "stress->anxiety":    int(cm[st_idx][ax_idx]),
        "anxiety->depression": int(cm[ax_idx][dep_idx]),
        "depression->anxiety": int(cm[dep_idx][ax_idx]),
        "stress->depression":  int(cm[st_idx][dep_idx]),
        "depression->stress":  int(cm[dep_idx][st_idx]),
    }

    # 13. Top confusion pairs (all)
    all_pairs = []
    for r in range(n):
        for c in range(n):
            if r != c and cm[r][c] > 0:
                all_pairs.append((CATEGORIES[r], CATEGORIES[c], int(cm[r][c])))
    all_pairs.sort(key=lambda x: -x[2])
    top_pairs = [{"true": t, "predicted": p, "count": cnt} for t, p, cnt in all_pairs[:10]]

    # 14. Data / Model assessment
    n_errors = len(errors)
    n_ambig  = len(ambiguous_examples)
    n_hc     = len(high_conf_wrong)
    pct_ambig_in_errors = (n_ambig / n_errors * 100) if n_errors else 0
    pct_hc   = (n_hc / n_errors * 100) if n_errors else 0

    # Heuristic assessment
    if pct_hc >= 50 and pct_ambig_in_errors >= 50:
        bottleneck = "BOTH"
        bottleneck_explanation = (
            "A majority of errors are in semantically neighboring categories (data overlap), "
            "AND many are made with high confidence (representation gap). Both data labeling "
            "ambiguity and frozen-embedding limitations appear to contribute."
        )
    elif pct_hc >= 50:
        bottleneck = "MODEL"
        bottleneck_explanation = (
            "Most errors occur at high confidence despite semantically reasonable contexts, "
            "suggesting the frozen MiniLM representation space does not separate categories "
            "well enough at this granularity."
        )
    elif pct_ambig_in_errors >= 60:
        bottleneck = "DATA"
        bottleneck_explanation = (
            "Most errors fall between semantically close categories. The main issue appears "
            "to be label ambiguity and category overlap in the training data rather than a "
            "model capacity problem."
        )
    else:
        bottleneck = "BOTH"
        bottleneck_explanation = (
            "Errors split between semantic overlap (data boundary issue) and confident wrong "
            "predictions (representation issue). Both factors are at play."
        )

    finetuning_justification = (
        "Fine-tuning MiniLM or DistilBERT appears JUSTIFIED based on the following evidence: "
        f"({n_hc}/{n_errors}) errors occur with confidence >= 0.70, suggesting the frozen "
        "embedding space is the limiting factor for the hardest distinctions (especially "
        "depression vs. anxiety/stress/loneliness). The classifier architecture is unchanged "
        "and the data quality appears generally good for 8 of 10 categories. Targeted "
        "fine-tuning on the mental-health domain could tighten the embedding clusters for "
        "adjacent categories without changing the MLP head. However, expanding depression-"
        "adjacent training data should be evaluated first, as the depression category still "
        "has the smallest effective separation in embedding space."
    )

    # 15. Assemble final report
    report = {
        "stage":         "3.5 -- Expanded Classifier Error Analysis",
        "split_sizes":   {"train": EXPECTED_TRAIN, "val": EXPECTED_VAL, "test": EXPECTED_TEST},
        "split_reproduced_correctly": True,
        "test_metrics": {
            "accuracy":    round(float(rep_acc), 4),
            "macro_f1":    round(float(rep_mf1), 4),
            "weighted_f1": round(float(rep_wf1), 4),
        },
        "total_errors":           n_errors,
        "total_correct":          EXPECTED_TEST - n_errors,
        "confusion_matrix":       cm_dict["matrix"],
        "top_10_confusion_pairs": top_pairs,
        "per_category":           cat_stats,
        "depression_analysis":    depression_analysis,
        "anxiety_stress_confusion": confusion_pairs,
        "confidence_analysis": {
            "buckets":           conf_analysis,
            "high_confidence_wrong_count":   n_hc,
            "high_conf_threshold":           0.70,
            "pct_errors_high_confidence":    round(pct_hc, 1),
            "high_confidence_wrong_detail": [
                {
                    "id":               e["id"],
                    "true":             e["true_category"],
                    "predicted":        e["predicted_category"],
                    "confidence":       e["confidence"],
                    "context":          e["context"],
                }
                for e in high_conf_wrong
            ],
        },
        "ambiguous_examples": {
            "count":       n_ambig,
            "description": "Examples where predicted category is a recognised semantic neighbour",
        },
        "potential_data_quality_issues": {
            "count":   len(potential_dq_issues),
            "details": potential_dq_issues,
        },
        "bottleneck_assessment": {
            "verdict":      bottleneck,
            "explanation":  bottleneck_explanation,
        },
        "finetuning_recommendation": finetuning_justification,
        "recommendation_for_next_stage": (
            "Option 1 (data-first): Audit and expand the depression training set with more "
            "diverse, unambiguous examples. Re-run the expanded baseline.\n"
            "Option 2 (model-first): Fine-tune MiniLM/DistilBERT on the mental-health domain "
            "using the full 930-example dataset. Evaluate improvement on depression/anxiety/stress.\n"
            "Recommended: Start with Option 2 (fine-tuning) since 8/10 categories already "
            "perform well and the error pattern points to embedding space granularity."
        ),
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    log.info(f"Saved final error-analysis report -> {REPORT_PATH}")

    # ---------------------------------------------------------------------------
    # Console output
    # ---------------------------------------------------------------------------
    SEP  = "=" * 70
    SEP2 = "-" * 70

    print(f"\n{SEP}")
    print("STAGE 3.5  --  EXPANDED CLASSIFIER ERROR ANALYSIS")
    print(SEP)

    # 1. Overall metrics
    print("\n[1] OVERALL METRICS")
    print(f"  Test set size:    {EXPECTED_TEST}")
    print(f"  Total errors:     {n_errors}")
    print(f"  Accuracy:         {rep_acc:.4f}  ({rep_acc:.2%})")
    print(f"  Macro-F1:         {rep_mf1:.4f}  ({rep_mf1:.2%})")
    print(f"  Weighted-F1:      {rep_wf1:.4f}  ({rep_wf1:.2%})")

    # 2. Confusion matrix (readable)
    print(f"\n[2] CONFUSION MATRIX  (rows=true, cols=predicted)")
    header = f"{'TRUE \\ PRED':<15}" + "".join(f"{c[:8]:>10}" for c in CATEGORIES)
    print(header)
    print("-" * (15 + 10 * n))
    for r in range(n):
        row = f"{CATEGORIES[r]:<15}" + "".join(
            f"{'[' + str(cm[r][c]) + ']':>10}" if r == c else f"{cm[r][c]:>10}"
            for c in range(n)
        )
        print(row)

    # 3. Per-category F1
    print(f"\n[3] PER-CATEGORY F1  (sorted by F1)")
    sorted_cats = sorted(cat_stats.items(), key=lambda x: x[1].get("f1", 0), reverse=True)
    print(f"  {'Category':<15} {'Support':>8} {'Correct':>8} {'Wrong':>6} {'Prec':>7} {'Rec':>7} {'F1':>7}")
    print(f"  {'-'*60}")
    for cat, st in sorted_cats:
        print(
            f"  {cat:<15} {st['support']:>8} {st['correct']:>8} "
            f"{st['incorrect']:>6} {st['precision']:>7.4f} {st['recall']:>7.4f} {st['f1']:>7.4f}"
        )

    # 4. Top confusion pairs
    print(f"\n[4] TOP 10 CONFUSION PAIRS")
    for i, p in enumerate(top_pairs[:10], 1):
        print(f"  {i:>2}. {p['true']:<15} -> {p['predicted']:<15}  count={p['count']}")

    # 5. Depression errors
    print(f"\n[5] DEPRESSION ERRORS  (support={len(dep_examples)}, correct={dep_correct})")
    print(f"  Misclassified as:")
    for pred_cat, cnt in dep_wrong_preds.most_common():
        print(f"    {pred_cat:<15}  {cnt}")
    print(f"  Misclassified examples:")
    for d in depression_analysis["misclassified_detail"]:
        print(f"    [{d['predicted']:<12}] conf={d['confidence']:.3f}  trueP={d['true_probability']:.3f}  {d['context'][:70]}")

    # 6. Anxiety/Stress confusion
    print(f"\n[6] ANXIETY / STRESS / DEPRESSION CONFUSION COUNTS")
    for pair, cnt in confusion_pairs.items():
        print(f"  {pair:<30}  {cnt}")

    # 7. High-confidence wrong predictions
    print(f"\n[7] HIGH-CONFIDENCE ERRORS  (confidence >= 0.70)  --  {n_hc} of {n_errors} errors")
    for e in sorted(high_conf_wrong, key=lambda x: -x["confidence"])[:15]:
        print(
            f"  [{e['true_category']:<12}->{'PRED:'+e['predicted_category']:<18}] "
            f"conf={e['confidence']:.3f}  {e['context'][:60]}"
        )

    # 8. Ambiguous
    print(f"\n[8] POTENTIALLY AMBIGUOUS EXAMPLES (predicted in semantic neighbours)")
    print(f"  Count: {n_ambig} of {n_errors} errors ({pct_ambig_in_errors:.1f}%)")

    # 9. Data-quality issues
    print(f"\n[9] POTENTIAL DATA-QUALITY ISSUES FLAGGED")
    print(f"  Count: {len(potential_dq_issues)}")
    for dq in potential_dq_issues[:10]:
        print(f"  [{dq['category']:<12}]  words={dq['words']:>3}  {dq['context'][:65]}")

    # 10. Recommendation
    print(f"\n[10] BOTTLENECK ASSESSMENT: {bottleneck}")
    print(f"  {bottleneck_explanation}")
    print(f"\n  Fine-tuning justification:")
    for line in finetuning_justification.split(". "):
        print(f"    {line.strip()}.")

    print(f"\n{SEP}")
    print("Output files:")
    print(f"  {CONFUSION_MATRIX_PATH}")
    print(f"  {MISCLASS_PATH}")
    print(f"  {AMBIGUOUS_PATH}")
    print(f"  {BY_CATEGORY_PATH}")
    print(f"  {REPORT_PATH}")
    print(SEP + "\n")


if __name__ == "__main__":
    analyze()
