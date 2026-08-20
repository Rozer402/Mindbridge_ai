"""
train_classifier_v2.py
=======================
Trains MentalHealthClassifier on top of frozen all-MiniLM-L6-v2 embeddings using:
- Stratified 70/15/15 train/val/test split
- Class-weighted loss (CrossEntropyLoss with balanced class weights)
- Early stopping monitored on validation macro-F1
- Comprehensive evaluation report saved to backend/app/models/training_report.json

Usage
-----
    cd backend
    python scripts/train_classifier_v2.py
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

# ── Allow imports from app/ when run from backend/ directory ────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.classifier import MentalHealthClassifier, CATEGORIES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BACKEND_DIR    = Path(__file__).resolve().parent.parent
CORPUS_PATH    = BACKEND_DIR / "corpus" / "mental_health_corpus.json"
WEIGHTS_PATH   = BACKEND_DIR / "app" / "models" / "classifier_weights.pt"
LABEL_MAP_PATH = BACKEND_DIR / "app" / "models" / "label_map.json"
REPORT_PATH    = BACKEND_DIR / "app" / "models" / "training_report.json"

# ── Hyperparameters ───────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MAX_EPOCHS      = 100
PATIENCE        = 15
LEARNING_RATE   = 1e-3
BATCH_SIZE      = 32
RANDOM_SEED     = 42


def load_corpus() -> tuple[list[str], list[int]]:
    """Load corpus and return (texts, label_indices)."""
    with open(CORPUS_PATH, encoding="utf-8") as f:
        data = json.load(f)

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

    logger.info(f"Loaded {len(texts)} total corpus examples ({skipped} skipped — unknown category).")
    return texts, labels


def train() -> None:
    # Set seeds for reproducibility
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    logger.info("Loading embedding model …")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    texts, labels = load_corpus()

    logger.info("Computing embeddings (once, cached) …")
    embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    X = np.array(embeddings, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    # Stratified 70 / 15 / 15 Train / Val / Test split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_SEED
    )

    logger.info(f"Dataset splits -> Train: {len(y_train)} (70%), Val: {len(y_val)} (15%), Test: {len(y_test)} (15%)")

    # Compute class weights for balanced loss
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32)
    logger.info(f"Computed class weights: {dict(zip(CATEGORIES, weights.round(3)))}")

    # Convert to PyTorch Tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t   = torch.tensor(X_val, dtype=torch.float32)
    y_val_t   = torch.tensor(y_val, dtype=torch.long)
    X_test_t  = torch.tensor(X_test, dtype=torch.float32)
    y_test_t  = torch.tensor(y_test, dtype=torch.long)

    model = MentalHealthClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    best_val_f1 = -1.0
    best_epoch = 0
    best_model_state = None
    no_improve_epochs = 0

    logger.info(f"Training for max {MAX_EPOCHS} epochs with early stopping (patience={PATIENCE}) …")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        indices = torch.randperm(len(X_train_t))
        epoch_loss = 0.0

        for start in range(0, len(X_train_t), BATCH_SIZE):
            batch_idx = indices[start : start + BATCH_SIZE]
            xb, yb = X_train_t[batch_idx], y_train_t[batch_idx]

            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        # Validation evaluation
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_preds = torch.argmax(val_logits, dim=1).numpy()

        val_acc = accuracy_score(y_val, val_preds)
        val_macro_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)

        logger.info(f"Epoch {epoch:3d}/{MAX_EPOCHS} | loss={epoch_loss:.4f} | Val Acc={val_acc:.4f} | Val Macro-F1={val_macro_f1:.4f}")

        if val_macro_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= PATIENCE:
                logger.info(f"Early stopping triggered at epoch {epoch}. Best validation epoch was {best_epoch} (Val Macro-F1={best_val_f1:.4f}).")
                break

    stopped_epoch = epoch

    # Load best model for evaluation & saving
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # Save model weights & label map
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    logger.info(f"Saved best classifier weights → {WEIGHTS_PATH}")

    label_map = {"categories": CATEGORIES}
    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)
    logger.info(f"Saved label map → {LABEL_MAP_PATH}")

    # Evaluate on Held-Out Test Set
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_t)
        test_preds = torch.argmax(test_logits, dim=1).numpy()

    test_acc = accuracy_score(y_test, test_preds)
    test_macro_f1 = f1_score(y_test, test_preds, average="macro", zero_division=0)
    test_weighted_f1 = f1_score(y_test, test_preds, average="weighted", zero_division=0)

    report_str = classification_report(
        y_test, test_preds, target_names=CATEGORIES, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_test, test_preds, target_names=CATEGORIES, output_dict=True, zero_division=0
    )

    print("\n" + "=" * 60)
    print(f"FINAL TEST SET CLASSIFICATION REPORT (Held-Out n={len(y_test)}):")
    print("=" * 60)
    print(report_str)
    print(f"Test Accuracy:   {test_acc:.4f}")
    print(f"Test Macro-F1:  {test_macro_f1:.4f}")
    print(f"Test Weighted-F1: {test_weighted_f1:.4f}")
    print("=" * 60 + "\n")

    # Generate training report JSON
    report_data = {
        "embedding_model": EMBEDDING_MODEL,
        "hyperparameters": {
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "random_seed": RANDOM_SEED,
            "class_weighted_loss": True
        },
        "split_sizes": {
            "train": len(y_train),
            "val": len(y_val),
            "test": len(y_test),
            "total": len(y)
        },
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "val_best_macro_f1": round(float(best_val_f1), 4),
        "test_metrics_HELD_OUT": {
            "accuracy": round(float(test_acc), 4),
            "macro_f1": round(float(test_macro_f1), 4),
            "weighted_f1": round(float(test_weighted_f1), 4),
            "classification_report": report_dict
        }
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    logger.info(f"Saved full evaluation report → {REPORT_PATH}")


if __name__ == "__main__":
    train()
