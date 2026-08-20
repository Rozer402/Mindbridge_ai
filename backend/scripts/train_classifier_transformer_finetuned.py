"""
train_classifier_transformer_finetuned.py
==========================================
Stage 4 -- Controlled Transformer Fine-Tuning Experiment

Fine-tunes all-MiniLM-L6-v2 (encoder fully trainable) on the 970-example
depression-augmented dataset.

CRITICAL TEST-SET CONSTRAINT:
  The fixed 140-example held-out test set is reproduced from the ORIGINAL
  930-example dataset (seed=42, stratified 70/15/15). It must be identical
  to the test set used in Baseline B (expanded frozen model). None of the
  40 new depression examples may enter the test set.

Architecture:
  all-MiniLM-L6-v2 (trainable)
        |
  mean pooling
        |
  Dropout(0.1)
        |
  Linear(384, 10)

Training config:
  LR=2e-5, batch=16, max_epochs=10, patience=2,
  weight_decay=0.01, warmup_ratio=0.1, seed=42

Output:
  backend/app/models/classifier_weights_transformer_finetuned.pt
  backend/app/models/training_report_transformer_finetuned.json
  backend/datasets/classifier_v2/transformer_confusion_matrix.json

Usage:
    cd backend
    python scripts/train_classifier_transformer_finetuned.py

IMPORTANT: Does NOT modify any existing checkpoint or dataset.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score,
    precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModel, AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# Must come before local imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.services.classifier import CATEGORIES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BACKEND_DIR    = Path(__file__).resolve().parent.parent
ORIG_DATASET   = BACKEND_DIR / "datasets" / "classifier_v2" / "classifier_dataset_v2.jsonl"
AUG_DATASET    = BACKEND_DIR / "datasets" / "classifier_v2" / "classifier_dataset_depression_augmented.jsonl"
WEIGHTS_PATH   = BACKEND_DIR / "app" / "models" / "classifier_weights_transformer_finetuned.pt"
REPORT_PATH    = BACKEND_DIR / "app" / "models" / "training_report_transformer_finetuned.json"
CONFUSION_PATH = BACKEND_DIR / "datasets" / "classifier_v2" / "transformer_confusion_matrix.json"

PROTECTED = {
    "classifier_weights.pt":               "b1e9982a3220a2e45831e3cdef09c8f6",
    "classifier_weights_dedup_baseline.pt": "ebed66040b10dde0a27ff29b1d83e03c",
    "classifier_weights_expanded_baseline.pt": "1ba7ec17e7ea1292067eda06b6c92667",
    "classifier_weights_depression_augmented.pt": "d26f1fe4ed7714a12fc717c24ffe51e5",
}

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_NAME    = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LENGTH    = 256
BATCH_SIZE    = 16
LR            = 2e-5
MAX_EPOCHS    = 10
PATIENCE      = 2
WEIGHT_DECAY  = 0.01
WARMUP_RATIO  = 0.1
RANDOM_SEED   = 42
DROPOUT_P     = 0.1
NUM_CLASSES   = len(CATEGORIES)

# Expected split sizes
ORIG_TOTAL_SIZE = 930
EXPECTED_TEST   = 140
EXPECTED_TRAIN_ORIG = 651
EXPECTED_VAL_ORIG   = 139

CAT2IDX = {c: i for i, c in enumerate(CATEGORIES)}
IDX2CAT = {i: c for i, c in enumerate(CATEGORIES)}

# Baseline comparison numbers
BASELINE_B = {"acc": 0.8071, "mf1": 0.8128, "wf1": 0.7994, "dep_f1": 0.4167, "crisis_f1": 1.0000}
BASELINE_C = {"acc": 0.7929, "mf1": 0.7905, "wf1": 0.7875, "dep_f1": 0.5000, "crisis_f1": 0.8333}
BASELINE_B_CAT = {
    "anxiety": 0.7333, "depression": 0.4167, "stress": 0.7742, "sleep": 0.9032,
    "loneliness": 0.8235, "self_esteem": 0.7742, "grief": 1.0000, "anger": 0.7742,
    "relationships": 0.9286, "crisis": 1.0000,
}

# ---------------------------------------------------------------------------
# Safety guard
# ---------------------------------------------------------------------------
def guard_protected():
    import hashlib
    models_dir = BACKEND_DIR / "app" / "models"
    for fname, exp_md5 in PROTECTED.items():
        actual = hashlib.md5((models_dir / fname).read_bytes()).hexdigest()
        if actual != exp_md5:
            raise RuntimeError(f"INTEGRITY VIOLATION (pre-check): {fname}")
    for p in PROTECTED:
        if WEIGHTS_PATH.name == p:
            raise RuntimeError(f"ABORT: would overwrite {p}")
        if REPORT_PATH.name == p:
            raise RuntimeError(f"ABORT: would overwrite {p}")
    log.info("Pre-training protection check: PASSED")


def verify_protected_post():
    import hashlib
    models_dir = BACKEND_DIR / "app" / "models"
    all_ok = True
    for fname, exp_md5 in PROTECTED.items():
        actual = hashlib.md5((models_dir / fname).read_bytes()).hexdigest()
        if actual != exp_md5:
            log.error(f"INTEGRITY VIOLATION (post): {fname}")
            all_ok = False
    if all_ok:
        log.info("Post-training integrity check: PASSED -- all protected files unchanged.")
    else:
        raise RuntimeError("Protected file(s) modified during training!")

# ---------------------------------------------------------------------------
# Data utilities
# ---------------------------------------------------------------------------
def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return [r for r in records if r.get("category") in CAT2IDX]


def reproduce_original_test_set(orig_records: list[dict]) -> tuple[list[dict], set[str]]:
    """
    Reproduce the EXACT 140-example test set from the 930-example original
    dataset using seed=42, stratified 70/15/15.
    Returns (test_records, test_context_set).
    """
    y = np.array([CAT2IDX[r["category"]] for r in orig_records], dtype=np.int64)
    all_idx = np.arange(len(y))

    _, temp_idx = train_test_split(
        all_idx, test_size=0.30, stratify=y, random_state=RANDOM_SEED
    )
    y_temp = y[temp_idx]
    _, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=y_temp, random_state=RANDOM_SEED
    )

    test_records = [orig_records[i] for i in test_idx]

    # Verify size
    if len(test_records) != EXPECTED_TEST:
        raise RuntimeError(
            f"Test set size mismatch: got {len(test_records)}, expected {EXPECTED_TEST}. STOP."
        )

    # Verify category coverage
    cats_in_test = set(r["category"] for r in test_records)
    missing = set(CATEGORIES) - cats_in_test
    if missing:
        raise RuntimeError(f"Test set missing categories: {missing}. STOP.")

    log.info(f"Original 140-example test set reproduced. Category distribution:")
    dist = Counter(r["category"] for r in test_records)
    for cat in CATEGORIES:
        log.info(f"  {cat:<15} {dist.get(cat, 0)}")

    test_ctx_set = {r["context"] for r in test_records}
    return test_records, test_ctx_set


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------
class MentalHealthDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int):
        self.records    = records
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec   = self.records[idx]
        text  = rec["context"]
        label = CAT2IDX[rec["category"]]
        enc   = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(label, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class TransformerClassifier(nn.Module):
    """
    all-MiniLM-L6-v2 (fully trainable)
      -> mean pooling
      -> Dropout(0.1)
      -> Linear(384, 10)
    """
    def __init__(self, model_name: str, num_classes: int, dropout_p: float = 0.1):
        super().__init__()
        self.encoder    = AutoModel.from_pretrained(model_name)
        hidden_size     = self.encoder.config.hidden_size
        self.dropout    = nn.Dropout(dropout_p)
        self.classifier = nn.Linear(hidden_size, num_classes)

    @staticmethod
    def mean_pooling(token_emb: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        mask_exp = attn_mask.unsqueeze(-1).expand(token_emb.size()).float()
        return torch.sum(token_emb * mask_exp, 1) / torch.clamp(mask_exp.sum(1), min=1e-9)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out    = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.mean_pooling(out.last_hidden_state, attention_mask)
        pooled = self.dropout(pooled)
        return self.classifier(pooled)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return pooled embedding (no classification head)."""
        with torch.no_grad():
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.mean_pooling(out.last_hidden_state, attention_mask)


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------
def evaluate(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (y_true, y_pred, y_probs)."""
    model.eval()
    all_true, all_pred, all_probs = [], [], []
    with torch.no_grad():
        for batch in loader:
            ids   = batch["input_ids"].to(device)
            mask  = batch["attention_mask"].to(device)
            labs  = batch["label"].numpy()
            logits = model(ids, mask)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            preds  = probs.argmax(axis=1)
            all_true.extend(labs)
            all_pred.extend(preds)
            all_probs.extend(probs)
    return np.array(all_true), np.array(all_pred), np.array(all_probs)


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------
def train():
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    guard_protected()

    log.info("=" * 65)
    log.info("Stage 4: Transformer Fine-Tuning Experiment")
    log.info("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # ── 1. Load datasets ────────────────────────────────────────────────────
    orig_records = load_jsonl(ORIG_DATASET)
    aug_records  = load_jsonl(AUG_DATASET)
    log.info(f"Original dataset: {len(orig_records)} valid records")
    log.info(f"Augmented dataset: {len(aug_records)} valid records")

    if len(orig_records) != ORIG_TOTAL_SIZE:
        raise RuntimeError(f"Original dataset size wrong: got {len(orig_records)}, expected {ORIG_TOTAL_SIZE}")
    if len(aug_records) != 970:
        raise RuntimeError(f"Augmented dataset size wrong: got {len(aug_records)}, expected 970")

    # Verify augmented category distribution
    aug_dist = Counter(r["category"] for r in aug_records)
    log.info("Augmented dataset category distribution:")
    for cat in CATEGORIES:
        log.info(f"  {cat:<15} {aug_dist.get(cat, 0)}")
    if aug_dist["depression"] != 140:
        raise RuntimeError(f"Expected 140 depression examples, got {aug_dist['depression']}")

    # ── 2. Reproduce original 140-example test set ──────────────────────────
    log.info("Reproducing original 140-example test set from 930-example dataset ...")
    test_records, test_ctx_set = reproduce_original_test_set(orig_records)

    # ── 3. Verify all 140 test examples are in augmented dataset ────────────
    aug_ctx_set = {r["context"] for r in aug_records}
    missing_in_aug = test_ctx_set - aug_ctx_set
    if missing_in_aug:
        raise RuntimeError(
            f"STOP: {len(missing_in_aug)} test contexts not found in augmented dataset."
        )
    log.info("All 140 test examples present in augmented dataset: CONFIRMED")

    # ── 4. Build train/val pool from augmented dataset ──────────────────────
    new_dep_ctx = {
        r["context"] for r in aug_records
        if r.get("source") == "synthetic_targeted_depression"
    }
    log.info(f"New depression contexts (must NOT enter test): {len(new_dep_ctx)}")

    # Leakage check: new depression examples must not be in test set
    dep_in_test = new_dep_ctx & test_ctx_set
    if dep_in_test:
        raise RuntimeError(f"LEAKAGE: {len(dep_in_test)} new dep examples in test set!")
    log.info("Leakage check (new dep vs test): PASSED")

    trainval_records = [r for r in aug_records if r["context"] not in test_ctx_set]
    log.info(f"Train/val pool: {len(trainval_records)} records")
    if len(trainval_records) != 830:
        raise RuntimeError(f"Train/val pool size wrong: got {len(trainval_records)}, expected 830")

    # Double-check: no test context leaks into trainval
    tv_ctxs = {r["context"] for r in trainval_records}
    overlap = tv_ctxs & test_ctx_set
    if overlap:
        raise RuntimeError(f"LEAKAGE: {len(overlap)} train/val contexts also in test set!")
    log.info("Leakage check (trainval vs test): PASSED")

    print("\nTEST SET IDENTITY: PASS")

    # ── 5. Stratified 80/20 split on 830-example pool ────────────────────────
    y_tv    = np.array([CAT2IDX[r["category"]] for r in trainval_records], dtype=np.int64)
    tv_idx  = np.arange(len(trainval_records))
    train_idx, val_idx = train_test_split(
        tv_idx, test_size=0.20, stratify=y_tv, random_state=RANDOM_SEED
    )
    train_records = [trainval_records[i] for i in train_idx]
    val_records   = [trainval_records[i] for i in val_idx]

    log.info(f"Final split -> Train: {len(train_records)}, Val: {len(val_records)}, Test: {len(test_records)}")

    y_train = np.array([CAT2IDX[r["category"]] for r in train_records], dtype=np.int64)
    y_val   = np.array([CAT2IDX[r["category"]] for r in val_records],   dtype=np.int64)
    y_test  = np.array([CAT2IDX[r["category"]] for r in test_records],  dtype=np.int64)

    # ── 6. Tokenizer ─────────────────────────────────────────────────────────
    log.info(f"Loading tokenizer: {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_ds = MentalHealthDataset(train_records, tokenizer, MAX_LENGTH)
    val_ds   = MentalHealthDataset(val_records,   tokenizer, MAX_LENGTH)
    test_ds  = MentalHealthDataset(test_records,  tokenizer, MAX_LENGTH)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── 7. Class weights from train set only ─────────────────────────────────
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    cw_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
    log.info(f"Class weights: { {CATEGORIES[i]: round(float(w), 3) for i, w in enumerate(weights)} }")

    # ── 8. Model ─────────────────────────────────────────────────────────────
    log.info(f"Loading model: {MODEL_NAME} (encoder trainable) ...")
    model     = TransformerClassifier(MODEL_NAME, NUM_CLASSES, DROPOUT_P).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw_tensor)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Total parameters:     {total_params:,}")
    log.info(f"Trainable parameters: {trainable_params:,}")

    # ── 9. Optimizer and scheduler ───────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(train_records) / BATCH_SIZE)
    total_steps     = MAX_EPOCHS * steps_per_epoch
    warmup_steps    = int(total_steps * WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    log.info(f"Total steps: {total_steps}, warmup: {warmup_steps}")

    # ── 10. Training loop ────────────────────────────────────────────────────
    log.info(f"Training: max_epochs={MAX_EPOCHS}, patience={PATIENCE}, lr={LR}, batch={BATCH_SIZE}")

    best_val_f1 = -1.0
    best_epoch  = 0
    best_state  = None
    no_improve  = 0

    epoch_log = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        n_batches  = 0

        for batch in train_loader:
            ids   = batch["input_ids"].to(device)
            mask  = batch["attention_mask"].to(device)
            labs  = batch["label"].to(device)
            optimizer.zero_grad()
            logits = model(ids, mask)
            loss   = criterion(logits, labs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()
            n_batches  += 1

        avg_loss = epoch_loss / max(n_batches, 1)

        y_true_v, y_pred_v, _ = evaluate(model, val_loader, device)
        val_acc = accuracy_score(y_true_v, y_pred_v)
        val_mf1 = f1_score(y_true_v, y_pred_v, average="macro", zero_division=0)

        log.info(
            f"Epoch {epoch:2d}/{MAX_EPOCHS} | loss={avg_loss:.4f} | "
            f"Val Acc={val_acc:.4f} | Val Macro-F1={val_mf1:.4f}"
        )
        epoch_log.append({
            "epoch": epoch, "loss": round(avg_loss, 4),
            "val_acc": round(float(val_acc), 4), "val_macro_f1": round(float(val_mf1), 4),
        })

        if val_mf1 > best_val_f1 + 1e-4:
            best_val_f1 = val_mf1
            best_epoch  = epoch
            best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve  = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                log.info(f"Early stopping at epoch {epoch}. Best: epoch {best_epoch} (Val F1={best_val_f1:.4f})")
                break

    stopped_epoch = epoch

    # Restore best
    if best_state:
        model.load_state_dict(best_state)
        log.info(f"Restored best checkpoint from epoch {best_epoch}.")

    # ── 11. Save checkpoint ──────────────────────────────────────────────────
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_name":       MODEL_NAME,
        "categories":       CATEGORIES,
        "num_classes":      NUM_CLASSES,
        "max_length":       MAX_LENGTH,
        "architecture":     "TransformerClassifier: MiniLM->mean_pool->dropout->linear",
    }
    torch.save(checkpoint, WEIGHTS_PATH)
    log.info(f"Saved checkpoint -> {WEIGHTS_PATH}")

    # ── 12. Evaluate on ORIGINAL FIXED 140-example test set (ONCE) ──────────
    y_true_t, y_pred_t, y_probs_t = evaluate(model, test_loader, device)

    test_acc = accuracy_score(y_true_t, y_pred_t)
    test_mf1 = f1_score(y_true_t, y_pred_t, average="macro",    zero_division=0)
    test_wf1 = f1_score(y_true_t, y_pred_t, average="weighted", zero_division=0)

    rep_str  = classification_report(y_true_t, y_pred_t, target_names=CATEGORIES, digits=4, zero_division=0)
    rep_dict = classification_report(y_true_t, y_pred_t, target_names=CATEGORIES, output_dict=True, zero_division=0)

    # Per-category metrics
    per_cat = {}
    for ci, cat in enumerate(CATEGORIES):
        per_cat[cat] = {
            "precision": round(float(rep_dict.get(cat, {}).get("precision", 0)), 4),
            "recall":    round(float(rep_dict.get(cat, {}).get("recall",    0)), 4),
            "f1":        round(float(rep_dict.get(cat, {}).get("f1-score",  0)), 4),
            "support":   int(rep_dict.get(cat, {}).get("support", 0)),
        }

    dep_f1     = per_cat["depression"]["f1"]
    crisis_rec = per_cat["crisis"]["recall"]
    crisis_f1  = per_cat["crisis"]["f1"]

    # ── 13. Confusion matrix ─────────────────────────────────────────────────
    n = len(CATEGORIES)
    cm = np.zeros((n, n), dtype=int)
    for yt, yp in zip(y_true_t, y_pred_t):
        cm[yt][yp] += 1

    cm_dict = {
        "categories": CATEGORIES,
        "rows_are":   "true_category",
        "cols_are":   "predicted_category",
        "matrix": {
            CATEGORIES[r]: {CATEGORIES[c]: int(cm[r][c]) for c in range(n)}
            for r in range(n)
        },
    }
    with open(CONFUSION_PATH, "w", encoding="utf-8") as fh:
        json.dump(cm_dict, fh, indent=2)
    log.info(f"Saved confusion matrix -> {CONFUSION_PATH}")

    # Top confusion pairs
    all_pairs = []
    for r in range(n):
        for c in range(n):
            if r != c and cm[r][c] > 0:
                all_pairs.append((CATEGORIES[r], CATEGORIES[c], int(cm[r][c])))
    all_pairs.sort(key=lambda x: -x[2])
    top_pairs = [{"true": t, "predicted": p, "count": cnt} for t, p, cnt in all_pairs[:10]]

    # ── 14. Decision ─────────────────────────────────────────────────────────
    # Check regressions vs Baseline B (frozen expanded)
    regression_cats = ["loneliness", "self_esteem", "stress", "anxiety", "sleep"]
    regressions = {}
    for cat in regression_cats:
        old = BASELINE_B_CAT.get(cat, 0.0)
        new = per_cat[cat]["f1"]
        regressions[cat] = {
            "baseline_b_f1": old,
            "finetuned_f1":  new,
            "delta_pp":      round((new - old) * 100, 2),
            "regressed":     (new - old) * 100 < -2.0,
        }

    safety_flag   = crisis_rec < 1.0
    dep_improved  = dep_f1 > BASELINE_B["dep_f1"] + 0.02
    mf1_improved  = test_mf1 > BASELINE_B["mf1"] + 0.005
    any_regressed = any(v["regressed"] for v in regressions.values())

    if safety_flag:
        decision = "SAFETY_REGRESSION"
    elif mf1_improved and dep_improved and not any_regressed and crisis_rec >= 1.0:
        decision = "FINE_TUNING_SUCCESSFUL"
    elif dep_improved and (not mf1_improved or any_regressed):
        decision = "FINE_TUNING_PARTIAL"
    elif not dep_improved and not mf1_improved:
        decision = "FINE_TUNING_NOT_BENEFICIAL"
    else:
        decision = "FINE_TUNING_PARTIAL"

    # ── 15. Console report ───────────────────────────────────────────────────
    SEP = "=" * 70
    D   = "-" * 70

    print(f"\n{SEP}")
    print("Stage 4 -- TRANSFORMER FINE-TUNING RESULTS")
    print(f"Test set: ORIGINAL fixed 140 examples (same as Baseline B)")
    print(SEP)
    print(rep_str)
    print(f"Test Accuracy:     {test_acc:.4f}  ({test_acc:.2%})")
    print(f"Test Macro-F1:     {test_mf1:.4f}  ({test_mf1:.2%})")
    print(f"Test Weighted-F1:  {test_wf1:.4f}  ({test_wf1:.2%})")
    print(f"Val Best Macro-F1: {best_val_f1:.4f}  (epoch {best_epoch}, stopped {stopped_epoch})")

    print(f"\n{D}")
    print("DEPRESSION (primary target)")
    print(f"{D}")
    print(f"  Precision: {per_cat['depression']['precision']:.4f}")
    print(f"  Recall:    {per_cat['depression']['recall']:.4f}")
    print(f"  F1:        {per_cat['depression']['f1']:.4f}")
    print(f"  Support:   {per_cat['depression']['support']}")

    print(f"\n{D}")
    print("CRISIS (safety-sensitive)")
    print(f"{D}")
    print(f"  Precision: {per_cat['crisis']['precision']:.4f}")
    print(f"  Recall:    {per_cat['crisis']['recall']:.4f}")
    print(f"  F1:        {per_cat['crisis']['f1']:.4f}")
    print(f"  Support:   {per_cat['crisis']['support']}")
    crisis_fn = int(per_cat['crisis']['support']) - int(
        round(per_cat['crisis']['recall'] * per_cat['crisis']['support'])
    )
    print(f"  False negatives (missed crises): {crisis_fn}")
    if safety_flag:
        print("  *** SAFETY REGRESSION: crisis recall < 1.0 ***")

    print(f"\n{D}")
    print("TOP 10 CONFUSION PAIRS")
    print(f"{D}")
    for i, p in enumerate(top_pairs[:10], 1):
        print(f"  {i:>2}. {p['true']:<15} -> {p['predicted']:<15}  count={p['count']}")

    print(f"\n{D}")
    print("THREE-WAY COMPARISON (same 140 test examples)")
    print(f"{D}")
    print(f"{'':20s} {'Frozen 930':>14} {'Frozen 970':>14} {'Fine-tuned':>12}")
    print(f"{'Dataset':20s} {'930':>14} {'970':>14} {'970':>12}")
    print(f"{'Accuracy':20s} {BASELINE_B['acc']:>13.2%} {BASELINE_C['acc']:>13.2%} {test_acc:>11.2%}")
    print(f"{'Macro-F1':20s} {BASELINE_B['mf1']:>13.2%} {BASELINE_C['mf1']:>13.2%} {test_mf1:>11.2%}")
    print(f"{'Weighted-F1':20s} {BASELINE_B['wf1']:>13.2%} {BASELINE_C['wf1']:>13.2%} {test_wf1:>11.2%}")
    print(f"{'Depression F1':20s} {BASELINE_B['dep_f1']:>13.2%} {BASELINE_C['dep_f1']:>13.2%} {dep_f1:>11.2%}")
    print(f"{'Crisis F1':20s} {BASELINE_B['crisis_f1']:>13.2%} {BASELINE_C['crisis_f1']:>13.2%} {crisis_f1:>11.2%}")
    for cat in ["anxiety", "stress", "sleep", "loneliness", "self_esteem", "grief", "anger", "relationships"]:
        bB  = BASELINE_B_CAT.get(cat, 0.0)
        new = per_cat[cat]["f1"]
        print(f"  {cat:<18s} {bB:>13.2%} {'?':>14} {new:>11.2%}")

    print(f"\n{D}")
    print("REGRESSION CHECK vs Baseline B (Frozen 930)")
    print(f"{D}")
    for cat, info in regressions.items():
        flag = " <-- REGRESSION" if info["regressed"] else ""
        print(f"  {cat:<15} B={info['baseline_b_f1']:.4f}  FT={info['finetuned_f1']:.4f}  delta={info['delta_pp']:+.2f} pp{flag}")

    print(f"\n{D}")
    print(f"DECISION: {decision}")
    print(f"{D}\n")

    # ── 16. Save JSON report ─────────────────────────────────────────────────
    report = {
        "stage":        "4 -- Transformer Fine-Tuning Experiment",
        "model_name":   MODEL_NAME,
        "architecture": "TransformerClassifier: MiniLM(trainable)->mean_pool->Dropout(0.1)->Linear(384,10)",
        "compatibility_note": (
            "The checkpoint is a full TransformerClassifier state dict (includes encoder + head). "
            "It is NOT directly loadable by the production MentalHealthClassifier (MLP-only). "
            "Do not swap into production without updating classifier_service.py."
        ),
        "dataset": {
            "source":          str(AUG_DATASET),
            "total":           970,
            "train":           len(train_records),
            "val":             len(val_records),
            "test":            len(test_records),
            "test_is_fixed_original": True,
            "test_seed":       RANDOM_SEED,
            "test_source":     "Original 930-example dataset, stratified 70/15/15 seed=42",
        },
        "hyperparameters": {
            "learning_rate":  LR,
            "batch_size":     BATCH_SIZE,
            "max_epochs":     MAX_EPOCHS,
            "patience":       PATIENCE,
            "weight_decay":   WEIGHT_DECAY,
            "warmup_ratio":   WARMUP_RATIO,
            "max_length":     MAX_LENGTH,
            "dropout":        DROPOUT_P,
            "random_seed":    RANDOM_SEED,
            "class_weighted_loss": True,
        },
        "training": {
            "best_epoch":        best_epoch,
            "stopped_epoch":     stopped_epoch,
            "val_best_macro_f1": round(float(best_val_f1), 4),
            "epoch_log":         epoch_log,
        },
        "test_metrics_HELD_OUT": {
            "accuracy":    round(float(test_acc), 4),
            "macro_f1":    round(float(test_mf1), 4),
            "weighted_f1": round(float(test_wf1), 4),
            "classification_report": rep_dict,
        },
        "per_category":   per_cat,
        "crisis_metrics": {
            "precision":      per_cat["crisis"]["precision"],
            "recall":         per_cat["crisis"]["recall"],
            "f1":             per_cat["crisis"]["f1"],
            "support":        per_cat["crisis"]["support"],
            "false_negatives": crisis_fn,
            "safety_flag":    safety_flag,
        },
        "confusion_matrix": cm_dict["matrix"],
        "top_10_confusion_pairs": top_pairs,
        "regression_check":  regressions,
        "any_regression":    any_regressed,
        "three_way_comparison": {
            "baseline_B_frozen_930": BASELINE_B,
            "baseline_C_frozen_970": BASELINE_C,
            "finetuned_970": {
                "acc": round(float(test_acc), 4),
                "mf1": round(float(test_mf1), 4),
                "wf1": round(float(test_wf1), 4),
                "dep_f1": round(float(dep_f1), 4),
                "crisis_f1": round(float(crisis_f1), 4),
            },
        },
        "decision":        decision,
        "leakage_verified": True,
        "test_set_identity": "PASS",
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    log.info(f"Saved report -> {REPORT_PATH}")

    verify_protected_post()

    log.info(f"Stage 4 complete. Decision: {decision}")


if __name__ == "__main__":
    train()
