"""
train_classifier_depression_augmented.py
==========================================
Stage 3.6 -- Train on depression-augmented dataset with FIXED original test set.

Key design constraint:
  The original 140 held-out test examples (from the 930-example split, seed=42)
  are preserved exactly. New depression examples are added ONLY to the train/val
  pool. The test set is never touched.

Split strategy:
  1. Reproduce the original 930-example split (seed=42) to identify the 140
     test indices.
  2. Pool the remaining 790 examples (651 train + 139 val) plus the 40 new
     depression candidates (total: 830 train/val pool).
  3. Stratified 80/20 split on this 830-example pool to form new train and val
     sets. (80/20 on 830 approximates the 651/139 ratio of the original.)
  4. Evaluate ONCE on the original fixed 140 test examples.

Architecture (UNCHANGED):
  all-MiniLM-L6-v2 -> 384-dim frozen embedding -> 384->64->10 MLP

Output:
  backend/app/models/classifier_weights_depression_augmented.pt
  backend/app/models/training_report_depression_augmented.json

IMPORTANT: Does NOT modify any existing checkpoint or dataset file.
"""

from __future__ import annotations

import json
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.services.classifier import MentalHealthClassifier, CATEGORIES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

BACKEND_DIR      = Path(__file__).resolve().parent.parent
ORIG_DATASET     = BACKEND_DIR / "datasets" / "classifier_v2" / "classifier_dataset_v2.jsonl"
AUG_DATASET      = BACKEND_DIR / "datasets" / "classifier_v2" / "classifier_dataset_depression_augmented.jsonl"
WEIGHTS_PATH     = BACKEND_DIR / "app" / "models" / "classifier_weights_depression_augmented.pt"
REPORT_PATH      = BACKEND_DIR / "app" / "models" / "training_report_depression_augmented.json"

# Must NOT be overwritten
PROTECTED = [
    BACKEND_DIR / "app" / "models" / "classifier_weights.pt",
    BACKEND_DIR / "app" / "models" / "classifier_weights_dedup_baseline.pt",
    BACKEND_DIR / "app" / "models" / "classifier_weights_expanded_baseline.pt",
    BACKEND_DIR / "app" / "models" / "training_report.json",
    BACKEND_DIR / "app" / "models" / "training_report_dedup_baseline.json",
    BACKEND_DIR / "app" / "models" / "training_report_expanded_baseline.json",
]

EMBEDDING_MODEL   = "all-MiniLM-L6-v2"
RANDOM_SEED       = 42
MAX_EPOCHS        = 100
PATIENCE          = 15
LEARNING_RATE     = 1e-3
BATCH_SIZE        = 32

# Expanded-baseline numbers (for comparison)
PREV_ACC    = 0.8071
PREV_MF1    = 0.8128
PREV_WF1    = 0.7994
PREV_DEP_F1 = 0.4167

ORIG_TOTAL  = 930
ORIG_TEST   = 140   # fixed test set size to verify

CAT2IDX = {c: i for i, c in enumerate(CATEGORIES)}


def guard_protected():
    for p in PROTECTED:
        assert WEIGHTS_PATH != p, f"ABORT: would overwrite {p}"
        assert REPORT_PATH  != p, f"ABORT: would overwrite {p}"
    log.info("Protection check passed.")


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def reproduce_original_test_indices(orig_records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """
    Reproduce the exact test split from train_classifier_expanded_baseline.py
    using the same seed and methodology. Returns (test_idx, trainval_idx)
    as indices into orig_records.
    """
    y_orig = np.array(
        [CAT2IDX[r["category"]] for r in orig_records if r.get("category") in CAT2IDX],
        dtype=np.int64,
    )
    all_idx = np.arange(len(y_orig))

    _, temp_idx = train_test_split(
        all_idx, test_size=0.30, stratify=y_orig, random_state=RANDOM_SEED
    )
    y_temp = y_orig[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=y_temp, random_state=RANDOM_SEED
    )

    # trainval = everything not in test
    test_set = set(test_idx.tolist())
    trainval_idx = np.array([i for i in all_idx if i not in test_set])

    log.info(f"Original split reproduced: trainval={len(trainval_idx)}, test={len(test_idx)}")

    if len(test_idx) != ORIG_TEST:
        raise RuntimeError(
            f"Test size mismatch: got {len(test_idx)}, expected {ORIG_TEST}. "
            "Cannot proceed -- test set must match original experiment."
        )
    log.info(f"Test set size confirmed: {len(test_idx)} (matches original experiment)")

    return test_idx, trainval_idx


def verify_no_leakage(
    trainval_contexts: set[str],
    test_contexts:     set[str],
    new_contexts:      set[str],
) -> None:
    tv_tt = trainval_contexts & test_contexts
    new_tt = new_contexts & test_contexts
    if tv_tt:
        raise RuntimeError(f"LEAKAGE: {len(tv_tt)} trainval contexts in test set")
    if new_tt:
        raise RuntimeError(f"LEAKAGE: {len(new_tt)} new depression contexts in test set")
    log.info("Leakage check: PASSED -- new examples do not appear in test set.")


def train():
    guard_protected()
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    log.info("=" * 65)
    log.info("Stage 3.6: Train Depression-Augmented Classifier")
    log.info("=" * 65)

    # 1. Load original 930-example dataset
    orig_records = load_jsonl(ORIG_DATASET)
    valid_orig   = [r for r in orig_records if r.get("category") in CAT2IDX]
    log.info(f"Original dataset: {len(valid_orig)} valid records")

    # 2. Reproduce the original test split
    test_idx, trainval_idx = reproduce_original_test_indices(valid_orig)

    test_records    = [valid_orig[i] for i in test_idx]
    trainval_orig   = [valid_orig[i] for i in trainval_idx]

    test_contexts = {r["context"] for r in test_records}

    # 3. Load augmented dataset -- extract ONLY the new depression examples
    aug_all = load_jsonl(AUG_DATASET)
    orig_context_set = {r["context"] for r in valid_orig}
    new_dep_records  = [
        r for r in aug_all
        if r.get("source") == "synthetic_targeted_depression"
           and r.get("context") not in orig_context_set
    ]
    log.info(f"New depression candidates to add to train/val pool: {len(new_dep_records)}")

    # 4. Leakage verification
    verify_no_leakage(
        {r["context"] for r in trainval_orig},
        test_contexts,
        {r["context"] for r in new_dep_records},
    )

    # 5. Build combined train/val pool
    combined_trainval = trainval_orig + new_dep_records
    log.info(f"Combined train/val pool: {len(combined_trainval)} records")

    y_tv   = np.array([CAT2IDX[r["category"]] for r in combined_trainval], dtype=np.int64)
    ctx_tv = [r["context"] for r in combined_trainval]

    dist_tv = Counter(CATEGORIES[lbl] for lbl in y_tv)
    log.info("Train/val pool category distribution:")
    for cat in CATEGORIES:
        log.info(f"  {cat:<15} {dist_tv[cat]}")

    # 6. Stratified 80/20 split on combined train/val pool
    # 80% train, 20% val  (on 830 -> ~664 train, ~166 val)
    all_tv_idx = np.arange(len(y_tv))
    new_train_idx, new_val_idx = train_test_split(
        all_tv_idx, test_size=0.20, stratify=y_tv, random_state=RANDOM_SEED
    )
    log.info(f"New split -> Train: {len(new_train_idx)}, Val: {len(new_val_idx)}, Test: {len(test_idx)} (fixed)")

    # 7. Embed all contexts
    log.info(f"Loading embedding model: {EMBEDDING_MODEL} ...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    all_contexts = [r["context"] for r in combined_trainval] + [r["context"] for r in test_records]
    log.info(f"Encoding {len(all_contexts)} contexts ...")
    all_emb = embedder.encode(all_contexts, normalize_embeddings=True, show_progress_bar=True)

    n_tv   = len(combined_trainval)
    emb_tv = all_emb[:n_tv]
    emb_test = all_emb[n_tv:]
    y_test = np.array([CAT2IDX[r["category"]] for r in test_records], dtype=np.int64)

    X_train = emb_tv[new_train_idx]
    y_train = y_tv[new_train_idx]
    X_val   = emb_tv[new_val_idx]
    y_val   = y_tv[new_val_idx]
    X_test  = np.array(emb_test, dtype=np.float32)

    log.info(f"Final sizes: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")

    # 8. Class weights (from train only)
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    cw_tensor = torch.tensor(weights, dtype=torch.float32)
    log.info(f"Class weights: { {CATEGORIES[i]: round(float(w),3) for i,w in enumerate(weights)} }")

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t   = torch.tensor(X_val,   dtype=torch.float32)
    X_test_t  = torch.tensor(X_test,  dtype=torch.float32)

    # 9. Model
    model     = MentalHealthClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(weight=cw_tensor)

    best_val_f1 = -1.0
    best_epoch  = 0
    best_state  = None
    no_improve  = 0

    log.info(f"Training: epochs={MAX_EPOCHS}, patience={PATIENCE}, lr={LEARNING_RATE}, batch={BATCH_SIZE}")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        idx_perm   = torch.randperm(len(X_train_t))
        epoch_loss = 0.0
        for start in range(0, len(X_train_t), BATCH_SIZE):
            bi = idx_perm[start:start+BATCH_SIZE]
            xb, yb = X_train_t[bi], y_train_t[bi]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        model.eval()
        with torch.no_grad():
            val_preds = torch.argmax(model(X_val_t), dim=1).numpy()
        val_acc = accuracy_score(y_val, val_preds)
        val_mf1 = f1_score(y_val, val_preds, average="macro", zero_division=0)
        log.info(f"Epoch {epoch:3d}/{MAX_EPOCHS} | loss={epoch_loss:.4f} | Val Acc={val_acc:.4f} | Val Macro-F1={val_mf1:.4f}")

        if val_mf1 > best_val_f1 + 1e-4:
            best_val_f1 = val_mf1
            best_epoch  = epoch
            best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve  = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                log.info(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch} (Val Macro-F1={best_val_f1:.4f})")
                break

    stopped_epoch = epoch
    if best_state:
        model.load_state_dict(best_state)
        log.info(f"Restored best checkpoint from epoch {best_epoch}.")

    # 10. Save weights
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    log.info(f"Saved weights -> {WEIGHTS_PATH}")

    # 11. Evaluate on ORIGINAL FIXED test set (once)
    model.eval()
    with torch.no_grad():
        test_preds = torch.argmax(model(X_test_t), dim=1).numpy()

    test_acc = accuracy_score(y_test, test_preds)
    test_mf1 = f1_score(y_test, test_preds, average="macro",    zero_division=0)
    test_wf1 = f1_score(y_test, test_preds, average="weighted", zero_division=0)

    rep_str  = classification_report(y_test, test_preds, target_names=CATEGORIES, digits=4, zero_division=0)
    rep_dict = classification_report(y_test, test_preds, target_names=CATEGORIES, output_dict=True, zero_division=0)

    dep_idx   = CATEGORIES.index("depression")
    dep_rep   = rep_dict.get("depression", {})
    dep_prec  = dep_rep.get("precision", 0.0)
    dep_rec   = dep_rep.get("recall",    0.0)
    dep_f1    = dep_rep.get("f1-score",  0.0)
    dep_sup   = dep_rep.get("support",   0.0)

    crisis_rep  = rep_dict.get("crisis", {})
    crisis_prec = crisis_rep.get("precision", 0.0)
    crisis_rec  = crisis_rep.get("recall",    0.0)
    crisis_f1   = crisis_rep.get("f1-score",  0.0)

    # Count correctly classified original depression test examples
    dep_test_mask    = (y_test == dep_idx)
    dep_correct_cnt  = int(((y_test == dep_idx) & (test_preds == dep_idx)).sum())
    dep_support_test = int(dep_test_mask.sum())

    # Deltas
    acc_delta  = (test_acc - PREV_ACC)  * 100
    mf1_delta  = (test_mf1 - PREV_MF1) * 100
    wf1_delta  = (test_wf1 - PREV_WF1) * 100
    dep_delta  = (dep_f1   - PREV_DEP_F1) * 100

    # Regression check for adjacent categories
    regression_cats = ["anxiety", "stress", "loneliness", "self_esteem", "sleep"]
    prev_f1s = {
        "anxiety":      0.7333,
        "stress":       0.7742,
        "loneliness":   0.8235,
        "self_esteem":  0.7742,
        "sleep":        0.9032,
    }
    regressions = {}
    for cat in regression_cats:
        new_f1  = rep_dict.get(cat, {}).get("f1-score", 0.0)
        old_f1  = prev_f1s[cat]
        delta   = (new_f1 - old_f1) * 100
        regressions[cat] = {
            "prev_f1":  round(old_f1,  4),
            "new_f1":   round(new_f1,  4),
            "delta_pp": round(delta,   2),
            "regressed": delta < -2.0,
        }

    # Console report
    SEP = "=" * 70
    print(f"\n{SEP}")
    print("DEPRESSION-AUGMENTED MODEL -- TEST RESULTS (original 140-example test set)")
    print(SEP)
    print(rep_str)
    print(f"Test Accuracy:     {test_acc:.4f}  ({test_acc:.2%})")
    print(f"Test Macro-F1:     {test_mf1:.4f}  ({test_mf1:.2%})")
    print(f"Test Weighted-F1:  {test_wf1:.4f}  ({test_wf1:.2%})")
    print(f"Val Best Macro-F1: {best_val_f1:.4f}  (epoch {best_epoch}, stopped {stopped_epoch})")

    print(f"\n{'─'*70}")
    print("DEPRESSION CATEGORY (primary target)")
    print(f"{'─'*70}")
    print(f"  Depression Precision: {dep_prec:.4f}")
    print(f"  Depression Recall:    {dep_rec:.4f}")
    print(f"  Depression F1:        {dep_f1:.4f}")
    print(f"  Depression Support:   {int(dep_sup)}")
    print(f"  Correctly classified: {dep_correct_cnt}/{dep_support_test} original test examples")

    print(f"\n{'─'*70}")
    print("CRISIS (safety-sensitive)")
    print(f"{'─'*70}")
    print(f"  Crisis Precision: {crisis_prec:.4f}")
    print(f"  Crisis Recall:    {crisis_rec:.4f}")
    print(f"  Crisis F1:        {crisis_f1:.4f}")

    print(f"\n{'─'*70}")
    print("COMPARISON vs EXPANDED BASELINE")
    print(f"{'─'*70}")
    print(f"{'':30s} {'Expanded Baseline':>20} {'Dep-Augmented':>15}")
    print(f"{'─'*70}")
    print(f"{'Accuracy':<30} {PREV_ACC:>19.2%} {test_acc:>14.2%}")
    print(f"{'Macro-F1':<30} {PREV_MF1:>19.2%} {test_mf1:>14.2%}")
    print(f"{'Weighted-F1':<30} {PREV_WF1:>19.2%} {test_wf1:>14.2%}")
    print(f"{'Depression F1':<30} {PREV_DEP_F1:>19.2%} {dep_f1:>14.2%}")
    print()
    print(f"  Accuracy delta:      {acc_delta:+.2f} pp")
    print(f"  Macro-F1 delta:      {mf1_delta:+.2f} pp")
    print(f"  Weighted-F1 delta:   {wf1_delta:+.2f} pp")
    print(f"  Depression F1 delta: {dep_delta:+.2f} pp")

    print(f"\n{'─'*70}")
    print("REGRESSION CHECK (categories adjacent to depression)")
    print(f"{'─'*70}")
    any_regressed = False
    for cat, info in regressions.items():
        reg_flag = " <-- REGRESSION" if info["regressed"] else ""
        print(f"  {cat:<15} prev={info['prev_f1']:.4f}  new={info['new_f1']:.4f}  delta={info['delta_pp']:+.2f} pp{reg_flag}")
        if info["regressed"]:
            any_regressed = True
    if not any_regressed:
        print("  No meaningful regressions detected (threshold: -2.0 pp).")

    # Decision
    print(f"\n{'─'*70}")
    print("DECISION")
    print(f"{'─'*70}")
    if dep_f1 >= 0.65:
        decision = "DATA_AUGMENTATION_EFFECTIVE"
        decision_text = (
            f"Depression F1 improved to {dep_f1:.2%} (>= 65% threshold). "
            "Targeted data augmentation was effective. "
            "Transformer fine-tuning is not required at this stage."
        )
    elif dep_delta > 0:
        decision = "PARTIAL_IMPROVEMENT_FINE_TUNING_RECOMMENDED"
        decision_text = (
            f"Depression F1 improved by {dep_delta:+.2f} pp to {dep_f1:.2%}, "
            "but remains below the 65% threshold. "
            "Targeted data augmentation helped partially. "
            "Recommend proceeding to controlled transformer fine-tuning."
        )
    else:
        decision = "NO_IMPROVEMENT_INVESTIGATE_LABELS_THEN_FINE_TUNE"
        decision_text = (
            f"Depression F1 did not improve ({dep_delta:+.2f} pp). "
            "Additional synthetic data did not solve the representation problem. "
            "Recommend auditing label quality and then fine-tuning the transformer."
        )
    print(f"\n  {decision}")
    print(f"  {decision_text}")
    print(f"\n{SEP}\n")

    # Save report
    report = {
        "description": "Depression-augmented classifier -- fixed original test set evaluation",
        "split_methodology": {
            "step_1": "Reproduced original 930-example split (seed=42) to identify the 140 fixed test examples",
            "step_2": "Pooled remaining 790 original examples + 40 new depression candidates = 830 train/val pool",
            "step_3": "Stratified 80/20 split on 830-example pool (seed=42) -> new train + val",
            "step_4": "Evaluated ONCE on original 140 fixed test examples",
        },
        "dataset": {
            "original":           930,
            "new_dep_candidates": len(new_dep_records),
            "trainval_pool":      len(combined_trainval),
            "train":              len(y_train),
            "val":                len(y_val),
            "test":               len(y_test),
            "test_is_fixed_original": True,
        },
        "model": {"embedding_model": EMBEDDING_MODEL, "architecture": "384-64-10 MLP", "frozen_embeddings": True},
        "hyperparameters": {
            "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
            "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE,
            "random_seed": RANDOM_SEED, "class_weighted_loss": True,
        },
        "best_epoch":        best_epoch,
        "stopped_epoch":     stopped_epoch,
        "val_best_macro_f1": round(float(best_val_f1), 4),
        "test_metrics_HELD_OUT": {
            "accuracy":    round(float(test_acc), 4),
            "macro_f1":    round(float(test_mf1), 4),
            "weighted_f1": round(float(test_wf1), 4),
            "classification_report": rep_dict,
        },
        "depression_metrics": {
            "precision": round(float(dep_prec), 4),
            "recall":    round(float(dep_rec),  4),
            "f1":        round(float(dep_f1),   4),
            "support":   int(dep_sup),
            "correct_original_test_examples": dep_correct_cnt,
        },
        "crisis_metrics": {
            "precision": round(float(crisis_prec), 4),
            "recall":    round(float(crisis_rec),  4),
            "f1":        round(float(crisis_f1),   4),
        },
        "comparison_vs_expanded_baseline": {
            "baseline_acc":    PREV_ACC,   "new_acc":    round(float(test_acc), 4),
            "baseline_mf1":    PREV_MF1,   "new_mf1":    round(float(test_mf1), 4),
            "baseline_wf1":    PREV_WF1,   "new_wf1":    round(float(test_wf1), 4),
            "baseline_dep_f1": PREV_DEP_F1,"new_dep_f1": round(float(dep_f1),   4),
            "acc_delta_pp":    round(acc_delta,  2),
            "mf1_delta_pp":    round(mf1_delta,  2),
            "wf1_delta_pp":    round(wf1_delta,  2),
            "dep_f1_delta_pp": round(dep_delta,  2),
        },
        "regression_check":      regressions,
        "any_regression":        any_regressed,
        "decision":              decision,
        "decision_explanation":  decision_text,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    log.info(f"Saved report -> {REPORT_PATH}")

    # Final integrity check
    import hashlib
    before_hashes = {
        "classifier_weights.pt":               "b1e9982a3220a2e45831e3cdef09c8f6",
        "classifier_weights_dedup_baseline.pt": "ebed66040b10dde0a27ff29b1d83e03c",
        "classifier_weights_expanded_baseline.pt": "1ba7ec17e7ea1292067eda06b6c92667",
    }
    models_dir = BACKEND_DIR / "app" / "models"
    for fname, exp_md5 in before_hashes.items():
        act_md5 = hashlib.md5((models_dir / fname).read_bytes()).hexdigest()
        if act_md5 != exp_md5:
            raise RuntimeError(f"INTEGRITY VIOLATION: {fname} was modified!")
    log.info("Integrity check: PASSED -- all protected checkpoint files unchanged.")


if __name__ == "__main__":
    train()
