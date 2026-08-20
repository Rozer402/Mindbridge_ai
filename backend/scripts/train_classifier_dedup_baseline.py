"""
train_classifier_dedup_baseline.py
====================================
Trains the MentalHealthClassifier on the DEDUPLICATED corpus using the same
v2 evaluation methodology (stratified 70/15/15, class-weighted loss,
early stopping on val macro-F1, held-out test report).

Purpose
-------
Establish a LEAKAGE-FREE baseline after removing 65 exact duplicate contexts
from the training corpus. Compare against the v2 baseline (84.0% acc, 79.78%
macro-F1) which was trained on 330 records with duplicate contamination.

Architecture (UNCHANGED)
------------------------
  all-MiniLM-L6-v2
        ↓
  384-dim embedding (frozen, not fine-tuned)
        ↓
  MLP: 384 → 64 → 10

Output
------
  backend/app/models/classifier_weights_dedup_baseline.pt
  backend/app/models/training_report_dedup_baseline.json

Usage
-----
    cd backend
    python scripts/train_classifier_dedup_baseline.py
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BACKEND_DIR     = Path(__file__).resolve().parent.parent
CORPUS_PATH     = BACKEND_DIR / "corpus" / "mental_health_corpus_deduped.json"  # deduped!
ORIG_CORPUS_PATH = BACKEND_DIR / "corpus" / "mental_health_corpus.json"          # for size reporting
WEIGHTS_PATH    = BACKEND_DIR / "app" / "models" / "classifier_weights_dedup_baseline.pt"
REPORT_PATH     = BACKEND_DIR / "app" / "models" / "training_report_dedup_baseline.json"

# Previous v2 baseline (for comparison)
PREV_ACCURACY   = 0.8400
PREV_MACRO_F1   = 0.7978

# ── Hyperparameters (identical to v2 baseline) ────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MAX_EPOCHS      = 100
PATIENCE        = 15
LEARNING_RATE   = 1e-3
BATCH_SIZE      = 32
RANDOM_SEED     = 42


def load_corpus() -> tuple[list[str], list[int]]:
    with open(CORPUS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    with open(ORIG_CORPUS_PATH, encoding="utf-8") as f:
        orig_data = json.load(f)

    cat_to_idx = {cat: i for i, cat in enumerate(CATEGORIES)}
    texts, labels = [], []

    skipped = 0
    for item in data:
        cat = item.get("category")
        if cat not in cat_to_idx:
            skipped += 1
            continue
        texts.append(item["context"])
        labels.append(cat_to_idx[cat])

    logger.info(f"Original corpus size:      {len(orig_data)}")
    logger.info(f"Deduplicated corpus size:  {len(data)}")
    logger.info(f"Loaded for training:       {len(texts)} examples ({skipped} skipped — unknown category)")
    return texts, labels, len(orig_data), len(data)


def train() -> None:
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    logger.info("Loading embedding model ...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    texts, labels, original_size, deduped_size = load_corpus()

    logger.info("Computing embeddings (once, cached) ...")
    embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    X = np.array(embeddings, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    # Stratified 70 / 15 / 15
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_SEED
    )

    logger.info(f"Split -> Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")

    # Class weights
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32)
    logger.info(f"Class weights: { {CATEGORIES[i]: round(float(w), 3) for i, w in enumerate(weights)} }")

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t   = torch.tensor(X_val,   dtype=torch.float32)
    y_val_t   = torch.tensor(y_val,   dtype=torch.long)
    X_test_t  = torch.tensor(X_test,  dtype=torch.float32)

    model     = MentalHealthClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    best_val_f1    = -1.0
    best_epoch     = 0
    best_state     = None
    no_improve     = 0

    logger.info(f"Training up to {MAX_EPOCHS} epochs, early stopping patience={PATIENCE} ...")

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

    # Restore best model
    if best_state:
        model.load_state_dict(best_state)

    # Save weights (separate file — does NOT touch classifier_weights.pt)
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    logger.info(f"Saved dedup-baseline weights -> {WEIGHTS_PATH}")

    # Evaluate on held-out test set
    model.eval()
    with torch.no_grad():
        test_preds = torch.argmax(model(X_test_t), dim=1).numpy()

    test_acc         = accuracy_score(y_test, test_preds)
    test_macro_f1    = f1_score(y_test, test_preds, average="macro", zero_division=0)
    test_weighted_f1 = f1_score(y_test, test_preds, average="weighted", zero_division=0)

    report_str  = classification_report(
        y_test, test_preds, target_names=CATEGORIES, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_test, test_preds, target_names=CATEGORIES, output_dict=True, zero_division=0
    )

    # ── Console report ────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"DEDUP BASELINE — TEST SET CLASSIFICATION REPORT (n={len(y_test)})")
    print("=" * 65)
    print(report_str)
    print(f"Test Accuracy:    {test_acc:.4f}")
    print(f"Test Macro-F1:    {test_macro_f1:.4f}")
    print(f"Test Weighted-F1: {test_weighted_f1:.4f}")

    print("\n" + "-" * 65)
    print("COMPARISON vs PREVIOUS v2 BASELINE (train on 330 w/ duplicates):")
    print("-" * 65)
    print(f"  Previous baseline Accuracy: {PREV_ACCURACY:.2%}")
    print(f"  Previous baseline Macro-F1: {PREV_MACRO_F1:.2%}")
    print()
    print(f"  Dedup baseline Accuracy:    {test_acc:.2%}")
    print(f"  Dedup baseline Macro-F1:    {test_macro_f1:.2%}")
    print()
    acc_delta = (test_acc - PREV_ACCURACY) * 100
    f1_delta  = (test_macro_f1 - PREV_MACRO_F1) * 100
    print(f"  Accuracy delta:  {acc_delta:+.2f} percentage points")
    print(f"  Macro-F1 delta:  {f1_delta:+.2f} percentage points")
    note = ("(expected — duplicate leakage removed)" if acc_delta < 0
            else "(comparable or improvement)")
    print(f"  Note: {note}")
    print("=" * 65 + "\n")

    # ── Save JSON report ──────────────────────────────────────────────────────
    report_data = {
        "description": "Deduplicated corpus baseline — leakage-free evaluation",
        "embedding_model": EMBEDDING_MODEL,
        "dataset": {
            "original_size": original_size,
            "deduplicated_size": deduped_size,
            "duplicates_removed": original_size - deduped_size,
            "corpus_used": str(CORPUS_PATH),
        },
        "hyperparameters": {
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "random_seed": RANDOM_SEED,
            "class_weighted_loss": True,
        },
        "split_sizes": {
            "train": len(y_train),
            "val":   len(y_val),
            "test":  len(y_test),
            "total": len(y),
        },
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "val_best_macro_f1": round(float(best_val_f1), 4),
        "test_metrics_HELD_OUT": {
            "accuracy":     round(float(test_acc), 4),
            "macro_f1":     round(float(test_macro_f1), 4),
            "weighted_f1":  round(float(test_weighted_f1), 4),
            "classification_report": report_dict,
        },
        "comparison_vs_v2_baseline": {
            "v2_accuracy":      PREV_ACCURACY,
            "v2_macro_f1":      PREV_MACRO_F1,
            "dedup_accuracy":   round(float(test_acc), 4),
            "dedup_macro_f1":   round(float(test_macro_f1), 4),
            "accuracy_delta_pp": round(acc_delta, 2),
            "f1_delta_pp":       round(f1_delta, 2),
        },
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    logger.info(f"Saved evaluation report -> {REPORT_PATH}")


if __name__ == "__main__":
    train()
