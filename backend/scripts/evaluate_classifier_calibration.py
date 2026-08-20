"""
evaluate_classifier_calibration.py
==================================
Stage 5: Classifier Calibration & Threshold Optimization

Investigates whether probability calibration (Temperature Scaling) or class-specific
threshold tuning can improve classification performance on the best existing model
(frozen MiniLM + MLP on 930 examples) WITHOUT modifying model weights or retraining.

Key Guarantees:
1. Exact reproduction of the 930-example split (seed=42, 651 train, 139 val, 140 test).
2. Validation set (139 examples) ONLY is used to:
   - Learn temperature parameter T (minimize NLL).
   - Search/optimize class-specific thresholds/multipliers.
   - Enforce 100% Crisis recall constraint.
3. Test set (140 examples) is held out and evaluated ONCE per method.
4. No model retraining or weight modification.

Outputs:
  backend/datasets/classifier_v2/calibration_report.json

Usage:
    cd backend
    python scripts/evaluate_classifier_calibration.py
"""

from __future__ import annotations

import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sentence_transformers import SentenceTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.services.classifier import CATEGORIES, MentalHealthClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BACKEND_DIR / "datasets" / "classifier_v2" / "classifier_dataset_v2.jsonl"
WEIGHTS_PATH = BACKEND_DIR / "app" / "models" / "classifier_weights_expanded_baseline.pt"
REPORT_PATH = BACKEND_DIR / "datasets" / "classifier_v2" / "calibration_report.json"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RANDOM_SEED = 42
EXPECTED_TOTAL = 930
EXPECTED_TRAIN = 651
EXPECTED_VAL = 139
EXPECTED_TEST = 140

CAT2IDX = {c: i for i, c in enumerate(CATEGORIES)}
IDX2CAT = {i: c for i, c in enumerate(CATEGORIES)}


# ---------------------------------------------------------------------------
# Metrics Helpers: Expected Calibration Error (ECE) & NLL
# ---------------------------------------------------------------------------
def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """
    Computes Expected Calibration Error (ECE) for multi-class classification.
    """
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return float(ece)


def compute_nll(probs: np.ndarray, labels: np.ndarray) -> float:
    """Computes Negative Log-Likelihood."""
    eps = 1e-12
    probs_clipped = np.clip(probs, eps, 1.0 - eps)
    nll = -np.mean(np.log(probs_clipped[np.arange(len(labels)), labels]))
    return float(nll)


# ---------------------------------------------------------------------------
# Data Loading & Exact Split
# ---------------------------------------------------------------------------
def load_dataset() -> tuple[list[dict], list[str], list[int]]:
    records, texts, labels = [], [], []
    with open(DATASET_PATH, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            cat = item.get("category")
            if cat in CAT2IDX:
                records.append(item)
                texts.append(item.get("context", ""))
                labels.append(CAT2IDX[cat])

    if len(records) != EXPECTED_TOTAL:
        raise RuntimeError(f"Expected {EXPECTED_TOTAL} records, got {len(records)}")

    log.info(f"Loaded {len(records)} examples from {DATASET_PATH}")
    return records, texts, labels


def reproduce_split(labels: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.array(labels, dtype=np.int64)
    all_idx = np.arange(len(y))

    train_idx, temp_idx = train_test_split(
        all_idx, test_size=0.30, stratify=y, random_state=RANDOM_SEED
    )
    y_temp = y[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=y_temp, random_state=RANDOM_SEED
    )

    if len(train_idx) != EXPECTED_TRAIN or len(val_idx) != EXPECTED_VAL or len(test_idx) != EXPECTED_TEST:
        raise RuntimeError(
            f"Split mismatch! Got train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
        )

    log.info(f"Split verified: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")
    return train_idx, val_idx, test_idx


# ---------------------------------------------------------------------------
# Model Inference
# ---------------------------------------------------------------------------
def get_logits_and_probs(
    model: MentalHealthClassifier,
    embeddings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        x_tensor = torch.tensor(embeddings, dtype=torch.float32)
        logits = model(x_tensor).numpy()
        # Stable softmax
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    return logits, probs


# ---------------------------------------------------------------------------
# Temperature Scaling Optimization
# ---------------------------------------------------------------------------
def learn_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """
    Finds optimal temperature T > 0 on validation set by minimizing NLL.
    """
    def nll_func(t: float) -> float:
        scaled_logits = val_logits / t
        exp_l = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        return compute_nll(probs, val_labels)

    res = minimize_scalar(nll_func, bounds=(0.05, 10.0), method="bounded")
    optimal_t = float(res.x)
    log.info(f"Learned optimal temperature T = {optimal_t:.4f} (Validation NLL: {res.fun:.4f})")
    return optimal_t


def apply_temperature(logits: np.ndarray, temp: float) -> np.ndarray:
    scaled_logits = logits / temp
    exp_l = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Class-Specific Threshold Search
# ---------------------------------------------------------------------------
def predict_with_thresholds(probs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """
    score_c = prob_c / threshold_c
    prediction = argmax_c score_c
    """
    scores = probs / thresholds
    return np.argmax(scores, axis=1)


def search_class_thresholds(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Performs a disciplined, validation-only search over class thresholds.
    Decision rule: score_c = prob_c / threshold_c, pred = argmax score_c.
    Enforces STRICT constraint: Validation Crisis Recall MUST be 100%.
    """
    crisis_idx = CAT2IDX["crisis"]
    dep_idx = CAT2IDX["depression"]
    n_classes = len(CATEGORIES)

    # Baseline thresholds (all 1.0)
    best_thresholds = np.ones(n_classes, dtype=float)
    base_preds = np.argmax(val_probs, axis=1)
    best_val_macro_f1 = f1_score(val_labels, base_preds, average="macro", zero_division=0)
    best_val_acc = accuracy_score(val_labels, base_preds)

    log.info(f"Validation Baseline before thresholds: Acc={best_val_acc:.4f}, Macro-F1={best_val_macro_f1:.4f}")

    # Coordinate descent sweep across categories with grid [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
    candidate_grid = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
    
    current_thresholds = np.ones(n_classes, dtype=float)
    improved = True
    iterations = 0
    max_iter = 3

    while improved and iterations < max_iter:
        improved = False
        iterations += 1
        for cat_i in range(n_classes):
            cat_name = CATEGORIES[cat_i]
            best_val_for_cat = current_thresholds[cat_i]
            
            for t_val in candidate_grid:
                test_thresh = current_thresholds.copy()
                test_thresh[cat_i] = t_val
                
                preds = predict_with_thresholds(val_probs, test_thresh)
                
                # Check crisis recall safety constraint
                crisis_mask = (val_labels == crisis_idx)
                crisis_rec = recall_score(
                    val_labels == crisis_idx, preds == crisis_idx, zero_division=0
                )
                if crisis_rec < 1.0:
                    continue  # REJECT configuration if any crisis is missed
                
                mf1 = f1_score(val_labels, preds, average="macro", zero_division=0)
                
                # We require strict improvement on validation Macro-F1
                if mf1 > best_val_macro_f1 + 1e-4:
                    best_val_macro_f1 = mf1
                    best_thresholds = test_thresh.copy()
                    best_val_for_cat = t_val
                    improved = True
                    log.info(
                        f"[Iter {iterations}] Improved Val Macro-F1 -> {best_val_macro_f1:.4f} "
                        f"by setting {cat_name} threshold to {t_val}"
                    )
            
            current_thresholds[cat_i] = best_val_for_cat

    search_meta = {
        "iterations": iterations,
        "selected_thresholds": {CATEGORIES[i]: round(float(best_thresholds[i]), 3) for i in range(n_classes)},
        "val_best_macro_f1": round(float(best_val_macro_f1), 4),
    }

    log.info(f"Final selected thresholds from Validation search: {search_meta['selected_thresholds']}")
    log.info(f"Validation Macro-F1 with selected thresholds: {best_val_macro_f1:.4f}")
    return best_thresholds, search_meta


# ---------------------------------------------------------------------------
# Evaluation Routine
# ---------------------------------------------------------------------------
def compute_complete_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
) -> dict[str, Any]:
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    nll = compute_nll(probs, y_true)
    ece = compute_ece(probs, y_true)

    report_dict = classification_report(
        y_true, y_pred, target_names=CATEGORIES, output_dict=True, zero_division=0
    )

    per_cat = {}
    for cat in CATEGORIES:
        d = report_dict.get(cat, {})
        per_cat[cat] = {
            "precision": round(float(d.get("precision", 0.0)), 4),
            "recall": round(float(d.get("recall", 0.0)), 4),
            "f1": round(float(d.get("f1-score", 0.0)), 4),
            "support": int(d.get("support", 0)),
        }

    return {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "nll": round(float(nll), 4),
        "ece": round(float(ece), 4),
        "per_category": per_cat,
        "classification_report": report_dict,
    }


# ---------------------------------------------------------------------------
# Main Routine
# ---------------------------------------------------------------------------
def main():
    log.info("=" * 65)
    log.info("Stage 5: Classifier Calibration & Threshold Optimization")
    log.info("=" * 65)

    # 1. Load dataset & reproduce split
    records, texts, labels = load_dataset()
    train_idx, val_idx, test_idx = reproduce_split(labels)

    # 2. Embed
    log.info(f"Loading embedding model: {EMBEDDING_MODEL} ...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    X = np.array(embeddings, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    test_records = [records[i] for i in test_idx]

    # 3. Load model weights (Frozen baseline B)
    log.info(f"Loading model weights from {WEIGHTS_PATH} ...")
    model = MentalHealthClassifier()
    state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    # 4. Extract raw logits
    val_logits, val_probs_raw = get_logits_and_probs(model, X_val)
    test_logits, test_probs_raw = get_logits_and_probs(model, X_test)

    # -----------------------------------------------------------------------
    # METHOD A: Baseline Argmax
    # -----------------------------------------------------------------------
    val_preds_base = np.argmax(val_probs_raw, axis=1)
    test_preds_base = np.argmax(test_probs_raw, axis=1)

    val_metrics_base = compute_complete_metrics(y_val, val_preds_base, val_probs_raw)
    test_metrics_base = compute_complete_metrics(y_test, test_preds_base, test_probs_raw)

    log.info("Baseline Argmax Test Results:")
    log.info(f"  Accuracy:    {test_metrics_base['accuracy']:.4f} (expected 0.8071)")
    log.info(f"  Macro-F1:    {test_metrics_base['macro_f1']:.4f} (expected 0.8128)")
    log.info(f"  Depression F1: {test_metrics_base['per_category']['depression']['f1']:.4f} (expected 0.4167)")
    log.info(f"  Crisis Recall: {test_metrics_base['per_category']['crisis']['recall']:.4f} (expected 1.0000)")

    # -----------------------------------------------------------------------
    # METHOD B: Temperature Scaling (Validation ONLY)
    # -----------------------------------------------------------------------
    log.info("\n--- Temperature Calibration ---")
    optimal_T = learn_temperature(val_logits, y_val)
    val_probs_temp = apply_temperature(val_logits, optimal_T)
    test_probs_temp = apply_temperature(test_logits, optimal_T)

    val_preds_temp = np.argmax(val_probs_temp, axis=1)
    test_preds_temp = np.argmax(test_probs_temp, axis=1)

    val_metrics_temp = compute_complete_metrics(y_val, val_preds_temp, val_probs_temp)
    test_metrics_temp = compute_complete_metrics(y_test, test_preds_temp, test_probs_temp)

    # -----------------------------------------------------------------------
    # METHOD C: Class-Specific Threshold Optimization (Validation ONLY)
    # -----------------------------------------------------------------------
    log.info("\n--- Threshold Optimization (Validation ONLY) ---")
    selected_thresholds, search_meta = search_class_thresholds(val_probs_raw, y_val)

    val_preds_thresh = predict_with_thresholds(val_probs_raw, selected_thresholds)
    test_preds_thresh = predict_with_thresholds(test_probs_raw, selected_thresholds)

    val_metrics_thresh = compute_complete_metrics(y_val, val_preds_thresh, val_probs_raw)
    test_metrics_thresh = compute_complete_metrics(y_test, test_preds_thresh, test_probs_raw)

    # -----------------------------------------------------------------------
    # Analysis of Changed Predictions on Test Set (Threshold vs Baseline)
    # -----------------------------------------------------------------------
    changed_indices = np.where(test_preds_thresh != test_preds_base)[0]
    changed_count = len(changed_indices)

    newly_correct = []
    newly_incorrect = []
    neutral_flips = []

    for idx in changed_indices:
        true_c = CATEGORIES[y_test[idx]]
        base_p = CATEGORIES[test_preds_base[idx]]
        thresh_p = CATEGORIES[test_preds_thresh[idx]]
        ctx = test_records[idx]["context"]

        was_correct = (test_preds_base[idx] == y_test[idx])
        is_correct = (test_preds_thresh[idx] == y_test[idx])

        detail = {
            "id": test_records[idx].get("id", f"test_{idx}"),
            "true_category": true_c,
            "baseline_predicted": base_p,
            "threshold_predicted": thresh_p,
            "context": ctx,
        }

        if not was_correct and is_correct:
            newly_correct.append(detail)
        elif was_correct and not is_correct:
            newly_incorrect.append(detail)
        else:
            neutral_flips.append(detail)

    # -----------------------------------------------------------------------
    # Final Decision Rule
    # -----------------------------------------------------------------------
    test_crisis_recall = test_metrics_thresh["per_category"]["crisis"]["recall"]
    test_macro_f1_base = test_metrics_base["macro_f1"]
    test_macro_f1_thresh = test_metrics_thresh["macro_f1"]

    if test_crisis_recall < 1.0:
        decision = "SAFETY_REGRESSION"
        decision_reason = f"Crisis recall fell below 100% (got {test_crisis_recall:.2%})"
    elif test_macro_f1_thresh > test_macro_f1_base + 0.005:
        # Check core regressions
        regressions = []
        for cat in ["anxiety", "depression", "stress", "sleep", "loneliness", "self_esteem"]:
            diff = test_metrics_thresh["per_category"][cat]["f1"] - test_metrics_base["per_category"][cat]["f1"]
            if diff < -0.05:
                regressions.append(f"{cat} (-{abs(diff)*100:.1f} pp)")
        if not regressions:
            decision = "CALIBRATION_SUCCESSFUL"
            decision_reason = f"Test Macro-F1 improved from {test_macro_f1_base:.2%} to {test_macro_f1_thresh:.2%} with 100% Crisis Recall"
        else:
            decision = "CALIBRATION_NOT_BENEFICIAL"
            decision_reason = f"Macro-F1 improved but caused regressions in: {', '.join(regressions)}"
    else:
        decision = "CALIBRATION_NOT_BENEFICIAL"
        decision_reason = (
            f"Threshold tuning on validation did not meaningfully generalize on held-out test "
            f"(Baseline Macro-F1: {test_macro_f1_base:.2%}, Threshold Macro-F1: {test_macro_f1_thresh:.2%})"
        )

    # -----------------------------------------------------------------------
    # Assemble & Save Report
    # -----------------------------------------------------------------------
    report_data = {
        "stage": "5 -- Classifier Calibration & Threshold Optimization",
        "dataset_split": {
            "total": EXPECTED_TOTAL,
            "train": EXPECTED_TRAIN,
            "val": EXPECTED_VAL,
            "test": EXPECTED_TEST,
        },
        "temperature_calibration": {
            "optimal_temperature": round(optimal_T, 4),
            "val_nll_before": val_metrics_base["nll"],
            "val_nll_after": val_metrics_temp["nll"],
            "val_ece_before": val_metrics_base["ece"],
            "val_ece_after": val_metrics_temp["ece"],
            "test_nll_before": test_metrics_base["nll"],
            "test_nll_after": test_metrics_temp["nll"],
            "test_ece_before": test_metrics_base["ece"],
            "test_ece_after": test_metrics_temp["ece"],
        },
        "threshold_optimization": {
            "search_metadata": search_meta,
            "selected_thresholds": search_meta["selected_thresholds"],
            "val_macro_f1_before": val_metrics_base["macro_f1"],
            "val_macro_f1_after": val_metrics_thresh["macro_f1"],
        },
        "comparison_table": {
            "Baseline": {
                "accuracy": test_metrics_base["accuracy"],
                "macro_f1": test_metrics_base["macro_f1"],
                "weighted_f1": test_metrics_base["weighted_f1"],
                "depression_f1": test_metrics_base["per_category"]["depression"]["f1"],
                "crisis_recall": test_metrics_base["per_category"]["crisis"]["recall"],
            },
            "Temperature": {
                "accuracy": test_metrics_temp["accuracy"],
                "macro_f1": test_metrics_temp["macro_f1"],
                "weighted_f1": test_metrics_temp["weighted_f1"],
                "depression_f1": test_metrics_temp["per_category"]["depression"]["f1"],
                "crisis_recall": test_metrics_temp["per_category"]["crisis"]["recall"],
            },
            "Threshold": {
                "accuracy": test_metrics_thresh["accuracy"],
                "macro_f1": test_metrics_thresh["macro_f1"],
                "weighted_f1": test_metrics_thresh["weighted_f1"],
                "depression_f1": test_metrics_thresh["per_category"]["depression"]["f1"],
                "crisis_recall": test_metrics_thresh["per_category"]["crisis"]["recall"],
            },
        },
        "all_category_metrics_test": {
            cat: {
                "Baseline_F1": test_metrics_base["per_category"][cat]["f1"],
                "Temperature_F1": test_metrics_temp["per_category"][cat]["f1"],
                "Threshold_F1": test_metrics_thresh["per_category"][cat]["f1"],
            }
            for cat in CATEGORIES
        },
        "error_analysis_test": {
            "changed_predictions_count": changed_count,
            "newly_corrected_count": len(newly_correct),
            "newly_incorrect_count": len(newly_incorrect),
            "newly_corrected_examples": newly_correct,
            "newly_incorrect_examples": newly_incorrect,
        },
        "final_decision": decision,
        "decision_reason": decision_reason,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report_data, fh, indent=2)
    log.info(f"Saved calibration report -> {REPORT_PATH}")

    # -----------------------------------------------------------------------
    # Console Summary
    # -----------------------------------------------------------------------
    sep = "=" * 70
    d = "-" * 70
    print(f"\n{sep}")
    print("STAGE 5: CLASSIFIER CALIBRATION & THRESHOLD OPTIMIZATION RESULTS")
    print(sep)

    print("\n1. REQUIRED COMPARISON TABLE (Held-Out Test Set, n=140):")
    print(f"{'Metric':<20} {'Baseline':>12} {'Temperature':>14} {'Threshold':>12}")
    print(d)
    print(f"{'Accuracy':<20} {test_metrics_base['accuracy']:>11.2%} {test_metrics_temp['accuracy']:>13.2%} {test_metrics_thresh['accuracy']:>11.2%}")
    print(f"{'Macro-F1':<20} {test_metrics_base['macro_f1']:>11.2%} {test_metrics_temp['macro_f1']:>13.2%} {test_metrics_thresh['macro_f1']:>11.2%}")
    print(f"{'Weighted-F1':<20} {test_metrics_base['weighted_f1']:>11.2%} {test_metrics_temp['weighted_f1']:>13.2%} {test_metrics_thresh['weighted_f1']:>11.2%}")
    print(f"{'Depression F1':<20} {test_metrics_base['per_category']['depression']['f1']:>11.2%} {test_metrics_temp['per_category']['depression']['f1']:>13.2%} {test_metrics_thresh['per_category']['depression']['f1']:>11.2%}")
    print(f"{'Crisis Recall':<20} {test_metrics_base['per_category']['crisis']['recall']:>11.2%} {test_metrics_temp['per_category']['crisis']['recall']:>13.2%} {test_metrics_thresh['per_category']['crisis']['recall']:>11.2%}")

    print("\n2. PER-CATEGORY F1 COMPARISON (Held-Out Test Set):")
    print(f"{'Category':<16} {'Support':>8} {'Baseline F1':>13} {'Temp F1':>10} {'Thresh F1':>11} {'Delta':>8}")
    print(d)
    for cat in CATEGORIES:
        b_f1 = test_metrics_base['per_category'][cat]['f1']
        t_f1 = test_metrics_temp['per_category'][cat]['f1']
        th_f1 = test_metrics_thresh['per_category'][cat]['f1']
        delta_pp = (th_f1 - b_f1) * 100
        print(f"{cat:<16} {test_metrics_base['per_category'][cat]['support']:>8} {b_f1:>12.2%} {t_f1:>9.2%} {th_f1:>10.2%} {delta_pp:>+7.2f}%")

    print("\n3. TEMPERATURE CALIBRATION SUMMARY:")
    print(f"  Learned T:            {optimal_T:.4f}")
    print(f"  Validation NLL:       {val_metrics_base['nll']:.4f} -> {val_metrics_temp['nll']:.4f}")
    print(f"  Validation ECE:       {val_metrics_base['ece']:.4f} -> {val_metrics_temp['ece']:.4f} ({(val_metrics_temp['ece'] - val_metrics_base['ece'])*100:+.2f} pp)")
    print(f"  Test NLL:             {test_metrics_base['nll']:.4f} -> {test_metrics_temp['nll']:.4f}")
    print(f"  Test ECE:             {test_metrics_base['ece']:.4f} -> {test_metrics_temp['ece']:.4f} ({(test_metrics_temp['ece'] - test_metrics_base['ece'])*100:+.2f} pp)")

    print("\n4. THRESHOLD OPTIMIZATION SUMMARY:")
    print(f"  Selected Thresholds:  {search_meta['selected_thresholds']}")
    print(f"  Validation Macro-F1:  {val_metrics_base['macro_f1']:.2%} -> {val_metrics_thresh['macro_f1']:.2%}")
    print(f"  Test Predictions Changed: {changed_count} / 140")
    print(f"  Newly Correct:        {len(newly_correct)}")
    print(f"  Newly Incorrect:      {len(newly_incorrect)}")

    if newly_correct:
        print("\n  Examples Newly Corrected by Thresholding:")
        for ex in newly_correct:
            print(f"    [+] True: {ex['true_category']:<12} BasePred: {ex['baseline_predicted']:<12} -> ThreshPred: {ex['threshold_predicted']:<12} | {ex['context'][:65]}")
    if newly_incorrect:
        print("\n  Examples Newly Damaged by Thresholding:")
        for ex in newly_incorrect:
            print(f"    [-] True: {ex['true_category']:<12} BasePred: {ex['baseline_predicted']:<12} -> ThreshPred: {ex['threshold_predicted']:<12} | {ex['context'][:65]}")

    print(f"\n5. FINAL DECISION: {decision}")
    print(f"   Reason: {decision_reason}")
    print(f"{sep}\n")


if __name__ == "__main__":
    main()
