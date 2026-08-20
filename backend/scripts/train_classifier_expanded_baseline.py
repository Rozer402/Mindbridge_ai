"""
train_classifier_expanded_baseline.py
======================================
Trains the MentalHealthClassifier on the EXPANDED classifier_dataset_v2.jsonl
(930 examples) using the SAME architecture and methodology as the clean
deduplicated baseline (265 examples, 80.00% acc, 71.24% macro-F1).

Purpose
-------
Experimental control: measure how much performance improvement comes from
better/more training data alone, with NO architectural changes.

Architecture (UNCHANGED from dedup baseline)
---------------------------------------------
  all-MiniLM-L6-v2
        down
  384-dim embedding (frozen, not fine-tuned)
        down
  MLP: 384 to 64 to 10

Output
------
  backend/app/models/classifier_weights_expanded_baseline.pt
  backend/app/models/training_report_expanded_baseline.json

Usage
-----
    cd backend
    python scripts/train_classifier_expanded_baseline.py

IMPORTANT: Does NOT overwrite classifier_weights.pt, classifier_weights_dedup_baseline.pt,
or any other existing file.
"""

from __future__ import annotations

import json
import logging
import sys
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# Paths
BACKEND_DIR   = Path(__file__).resolve().parent.parent
DATASET_PATH  = BACKEND_DIR / "datasets" / "classifier_v2" / "classifier_dataset_v2.jsonl"
WEIGHTS_PATH  = BACKEND_DIR / "app" / "models" / "classifier_weights_expanded_baseline.pt"
REPORT_PATH   = BACKEND_DIR / "app" / "models" / "training_report_expanded_baseline.json"

# Protected files that must NOT be overwritten
PROTECTED_PATHS = [
    BACKEND_DIR / "app" / "models" / "classifier_weights.pt",
    BACKEND_DIR / "app" / "models" / "classifier_weights_dedup_baseline.pt",
    BACKEND_DIR / "app" / "models" / "training_report.json",
    BACKEND_DIR / "app" / "models" / "training_report_dedup_baseline.json",
]

# Clean-baseline numbers (for comparison table)
CLEAN_ACCURACY    = 0.8000
CLEAN_MACRO_F1    = 0.7124
CLEAN_WEIGHTED_F1 = 0.7848
CLEAN_DATASET_SIZE = 265

# Hyperparameters (identical to dedup baseline)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MAX_EPOCHS      = 100
PATIENCE        = 15
LEARNING_RATE   = 1e-3
BATCH_SIZE      = 32
RANDOM_SEED     = 42


def assert_protected_files_safe() -> None:
    """Abort if output paths would collide with protected baselines."""
    for p in PROTECTED_PATHS:
        assert WEIGHTS_PATH != p, f"ABORT: Output would overwrite protected file: {p}"
        assert REPORT_PATH  != p, f"ABORT: Output would overwrite protected file: {p}"
    logger.info("Protection check passed -- no protected files will be overwritten.")


def load_dataset() -> tuple[list[str], list[int], list[str]]:
    """Load classifier_dataset_v2.jsonl -> (texts, labels, contexts)."""
    from collections import Counter
    cat_to_idx = {cat: i for i, cat in enumerate(CATEGORIES)}
    texts, labels, contexts = [], [], []
    skipped = 0

    with open(DATASET_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            cat  = item.get("category")
            ctx  = item.get("context", "")
            if cat not in cat_to_idx:
                skipped += 1
                logger.warning(f"Skipped unknown category: {cat!r}")
                continue
            texts.append(ctx)
            labels.append(cat_to_idx[cat])
            contexts.append(ctx)

    logger.info(f"Dataset path:   {DATASET_PATH}")
    logger.info(f"Total loaded:   {len(texts)} examples ({skipped} skipped)")

    cat_counts = Counter(CATEGORIES[lbl] for lbl in labels)
    for cat in CATEGORIES:
        logger.info(f"  {cat:<15} {cat_counts[cat]:>4}")

    return texts, labels, contexts


def verify_no_leakage(
    train_idx: np.ndarray,
    val_idx:   np.ndarray,
    test_idx:  np.ndarray,
    contexts:  list[str],
) -> None:
    """Assert zero context overlap between any pair of splits."""
    train_ctx = set(contexts[i] for i in train_idx)
    val_ctx   = set(contexts[i] for i in val_idx)
    test_ctx  = set(contexts[i] for i in test_idx)

    tv = train_ctx & val_ctx
    tt = train_ctx & test_ctx
    vt = val_ctx   & test_ctx

    if tv:
        raise RuntimeError(f"LEAKAGE: {len(tv)} contexts shared between train and val")
    if tt:
        raise RuntimeError(f"LEAKAGE: {len(tt)} contexts shared between train and test")
    if vt:
        raise RuntimeError(f"LEAKAGE: {len(vt)} contexts shared between val and test")

    logger.info("Leakage check: PASSED -- train cap val = empty, train cap test = empty, val cap test = empty")


def verify_category_coverage(
    y_train: np.ndarray,
    y_val:   np.ndarray,
    y_test:  np.ndarray,
) -> None:
    """Ensure every category appears in all three splits."""
    n_classes = len(CATEGORIES)
    for split_name, y_split in [("train", y_train), ("val", y_val), ("test", y_test)]:
        present = set(y_split.tolist())
        missing = [CATEGORIES[i] for i in range(n_classes) if i not in present]
        if missing:
            raise RuntimeError(f"Split '{split_name}' is missing categories: {missing}")
        logger.info(f"Category coverage [{split_name}]: all {n_classes} categories present")


def train() -> None:
    assert_protected_files_safe()

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    logger.info("=" * 60)
    logger.info("STAGE 3: Expanded-Data Classifier Baseline")
    logger.info("=" * 60)

    texts, labels, contexts = load_dataset()

    logger.info(f"Loading embedding model: {EMBEDDING_MODEL} ...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    logger.info("Computing embeddings (once) ...")
    embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    X       = np.array(embeddings, dtype=np.float32)
    y       = np.array(labels,     dtype=np.int64)
    ctx_arr = np.array(contexts)

    # Stratified 70 / 15 / 15
    all_idx = np.arange(len(X))
    train_idx, temp_idx = train_test_split(
        all_idx, test_size=0.30, stratify=y, random_state=RANDOM_SEED
    )
    y_temp = y[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=y_temp, random_state=RANDOM_SEED
    )

    X_train, y_train = X[train_idx], y[train_idx]
    X_val,   y_val   = X[val_idx],   y[val_idx]
    X_test,  y_test  = X[test_idx],  y[test_idx]

    logger.info(
        f"Split -> Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)} "
        f"(total: {len(y)})"
    )

    verify_no_leakage(train_idx, val_idx, test_idx, list(ctx_arr))
    verify_category_coverage(y_train, y_val, y_test)

    # Class weights from train split ONLY
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32)
    logger.info(
        f"Class weights: { {CATEGORIES[i]: round(float(w), 3) for i, w in enumerate(weights)} }"
    )

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t   = torch.tensor(X_val,   dtype=torch.float32)
    X_test_t  = torch.tensor(X_test,  dtype=torch.float32)

    model     = MentalHealthClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    best_val_f1 = -1.0
    best_epoch  = 0
    best_state  = None
    no_improve  = 0

    logger.info(
        f"Training: max_epochs={MAX_EPOCHS}, patience={PATIENCE}, "
        f"lr={LEARNING_RATE}, batch={BATCH_SIZE}, seed={RANDOM_SEED}"
    )

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        indices    = torch.randperm(len(X_train_t))
        epoch_loss = 0.0

        for start in range(0, len(X_train_t), BATCH_SIZE):
            batch_idx = indices[start : start + BATCH_SIZE]
            xb, yb = X_train_t[batch_idx], y_train_t[batch_idx]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        model.eval()
        with torch.no_grad():
            val_preds = torch.argmax(model(X_val_t), dim=1).numpy()

        val_acc      = accuracy_score(y_val, val_preds)
        val_macro_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)
        logger.info(
            f"Epoch {epoch:3d}/{MAX_EPOCHS} | loss={epoch_loss:.4f} | "
            f"Val Acc={val_acc:.4f} | Val Macro-F1={val_macro_f1:.4f}"
        )

        if val_macro_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_macro_f1
            best_epoch  = epoch
            best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve  = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                logger.info(
                    f"Early stopping at epoch {epoch}. "
                    f"Best epoch: {best_epoch} (Val Macro-F1={best_val_f1:.4f})"
                )
                break

    stopped_epoch = epoch

    if best_state:
        model.load_state_dict(best_state)
        logger.info(f"Restored best checkpoint from epoch {best_epoch}.")

    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    logger.info(f"Saved expanded-baseline weights -> {WEIGHTS_PATH}")

    # Evaluate on held-out test set (ONCE)
    model.eval()
    with torch.no_grad():
        test_preds = torch.argmax(model(X_test_t), dim=1).numpy()

    test_acc         = accuracy_score(y_test, test_preds)
    test_macro_f1    = f1_score(y_test, test_preds, average="macro",    zero_division=0)
    test_weighted_f1 = f1_score(y_test, test_preds, average="weighted", zero_division=0)

    report_str  = classification_report(
        y_test, test_preds, target_names=CATEGORIES, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_test, test_preds, target_names=CATEGORIES, output_dict=True, zero_division=0
    )

    crisis_report = report_dict.get("crisis", {})
    crisis_prec   = crisis_report.get("precision", 0.0)
    crisis_rec    = crisis_report.get("recall",    0.0)
    crisis_f1_val = crisis_report.get("f1-score",  0.0)
    crisis_sup    = crisis_report.get("support",   0.0)

    SEP = "=" * 70
    print(f"\n{SEP}")
    print(f"EXPANDED BASELINE -- TEST SET CLASSIFICATION REPORT (n={len(y_test)})")
    print(SEP)
    print(report_str)
    print(f"Test Accuracy:     {test_acc:.4f}  ({test_acc:.2%})")
    print(f"Test Macro-F1:     {test_macro_f1:.4f}  ({test_macro_f1:.2%})")
    print(f"Test Weighted-F1:  {test_weighted_f1:.4f}  ({test_weighted_f1:.2%})")
    print(f"Val Best Macro-F1: {best_val_f1:.4f}  (epoch {best_epoch})")
    print(f"Stopped at epoch:  {stopped_epoch}")

    print(f"\n{'-' * 70}")
    print("CRISIS CATEGORY (safety-sensitive) -- SEPARATE REPORT")
    print(f"{'-' * 70}")
    print(f"  Crisis Precision: {crisis_prec:.4f}")
    print(f"  Crisis Recall:    {crisis_rec:.4f}")
    print(f"  Crisis F1-score:  {crisis_f1_val:.4f}")
    print(f"  Crisis Support:   {int(crisis_sup)}")

    acc_delta  = (test_acc         - CLEAN_ACCURACY)    * 100
    f1_delta   = (test_macro_f1    - CLEAN_MACRO_F1)    * 100
    wf1_delta  = (test_weighted_f1 - CLEAN_WEIGHTED_F1) * 100

    print(f"\n{'-' * 70}")
    print("COMPARISON vs CLEAN DEDUP BASELINE (265 examples)")
    print(f"{'-' * 70}")
    print(f"{'':30s} {'Clean Baseline':>18} {'Expanded Baseline':>18}")
    print(f"{'-' * 70}")
    print(f"{'Dataset size':<30} {CLEAN_DATASET_SIZE:>18} {len(y):>18}")
    print(f"{'Accuracy':<30} {CLEAN_ACCURACY:>17.2%} {test_acc:>17.2%}")
    print(f"{'Macro-F1':<30} {CLEAN_MACRO_F1:>17.2%} {test_macro_f1:>17.2%}")
    print(f"{'Weighted-F1':<30} {CLEAN_WEIGHTED_F1:>17.2%} {test_weighted_f1:>17.2%}")
    print()
    print(f"  Accuracy delta:    {acc_delta:+.2f} percentage points")
    print(f"  Macro-F1 delta:    {f1_delta:+.2f} percentage points")
    print(f"  Weighted-F1 delta: {wf1_delta:+.2f} percentage points")

    per_cat_f1  = {cat: report_dict[cat]["f1-score"] for cat in CATEGORIES}
    sorted_cats = sorted(per_cat_f1.items(), key=lambda x: x[1], reverse=True)
    best_cats   = [c for c, _ in sorted_cats[:3]]
    worst_cats  = [c for c, _ in sorted_cats[-3:]]
    val_test_gap = abs(best_val_f1 - test_macro_f1)

    print(f"\n{'-' * 70}")
    print("ANALYSIS")
    print(f"{'-' * 70}")
    print(f"  Best-performing categories:  {', '.join(best_cats)}")
    print(f"  Weakest categories:          {', '.join(worst_cats)}")
    print(f"  Crisis recall:               {crisis_rec:.4f}")
    print(f"  Val/Test macro-F1 gap:       {val_test_gap:.4f} ({'large' if val_test_gap > 0.10 else 'acceptable'})")

    if f1_delta >= 5.0:
        print("\n  Dataset expansion appears SUBSTANTIALLY beneficial for macro-F1.")
    elif f1_delta >= 1.0:
        print("\n  Dataset expansion shows MODEST improvement in macro-F1.")
    elif f1_delta >= -1.0:
        print("\n  Dataset expansion shows NEGLIGIBLE change in macro-F1.")
    else:
        print("\n  Dataset expansion did NOT improve macro-F1 in this controlled experiment.")

    print(f"\n  Note: Controlled comparison -- identical architecture and methodology.")
    print(f"  Differences are attributable to data quantity/quality only.")
    print(f"{SEP}\n")

    # Save JSON report
    report_data = {
        "description": "Expanded-data classifier baseline -- same architecture as dedup baseline",
        "dataset": {
            "source": str(DATASET_PATH),
            "total":  len(y),
            "train":  len(y_train),
            "val":    len(y_val),
            "test":   len(y_test),
            "per_category": {CATEGORIES[i]: int((y == i).sum()) for i in range(len(CATEGORIES))},
        },
        "model": {
            "embedding_model": EMBEDDING_MODEL,
            "architecture":    "384-64-10 MLP",
            "frozen_embeddings": True,
        },
        "hyperparameters": {
            "max_epochs":          MAX_EPOCHS,
            "patience":            PATIENCE,
            "learning_rate":       LEARNING_RATE,
            "batch_size":          BATCH_SIZE,
            "random_seed":         RANDOM_SEED,
            "class_weighted_loss": True,
            "early_stop_metric":   "val_macro_f1",
        },
        "best_epoch":        best_epoch,
        "stopped_epoch":     stopped_epoch,
        "val_best_macro_f1": round(float(best_val_f1), 4),
        "test_metrics_HELD_OUT": {
            "accuracy":              round(float(test_acc),         4),
            "macro_f1":              round(float(test_macro_f1),    4),
            "weighted_f1":           round(float(test_weighted_f1), 4),
            "classification_report": report_dict,
        },
        "crisis_metrics": {
            "precision": round(float(crisis_prec),   4),
            "recall":    round(float(crisis_rec),    4),
            "f1":        round(float(crisis_f1_val), 4),
            "support":   int(crisis_sup),
        },
        "comparison_vs_clean_baseline": {
            "clean_dataset_size":     CLEAN_DATASET_SIZE,
            "expanded_dataset_size":  len(y),
            "clean_accuracy":         CLEAN_ACCURACY,
            "clean_macro_f1":         CLEAN_MACRO_F1,
            "clean_weighted_f1":      CLEAN_WEIGHTED_F1,
            "expanded_accuracy":      round(float(test_acc),         4),
            "expanded_macro_f1":      round(float(test_macro_f1),    4),
            "expanded_weighted_f1":   round(float(test_weighted_f1), 4),
            "accuracy_delta_pp":      round(acc_delta,  2),
            "macro_f1_delta_pp":      round(f1_delta,   2),
            "weighted_f1_delta_pp":   round(wf1_delta,  2),
        },
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    logger.info(f"Saved evaluation report -> {REPORT_PATH}")

    # Final integrity check of protected files
    import hashlib
    before_hashes = {
        "classifier_weights.pt":               "b1e9982a3220a2e45831e3cdef09c8f6",
        "classifier_weights_dedup_baseline.pt": "ebed66040b10dde0a27ff29b1d83e03c",
        "training_report.json":                "70e1348408c52957639bb03ea0408b2c",
        "training_report_dedup_baseline.json":  "94819aa6d7266b68aa296ca9411b8486",
    }
    models_dir = BACKEND_DIR / "app" / "models"
    all_ok = True
    for fname, expected_md5 in before_hashes.items():
        actual_md5 = hashlib.md5((models_dir / fname).read_bytes()).hexdigest()
        if actual_md5 != expected_md5:
            logger.error(f"INTEGRITY VIOLATION: {fname} was modified!")
            all_ok = False
    if all_ok:
        logger.info("Integrity check: PASSED -- all protected baseline files unchanged.")
    else:
        raise RuntimeError("ABORT: Protected baseline file(s) were modified!")


if __name__ == "__main__":
    train()
