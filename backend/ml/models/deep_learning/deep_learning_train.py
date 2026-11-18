#!/usr/bin/env python3
"""
Deep Learning Models for Multi-Output Link Prediction

Trains neural network models on the flat CSV dataset:
- MLP (Multi-Layer Perceptron) — primary model, largest capacity
- CNN (1D Convolutional Neural Network) — comparison model
- LSTM (Bidirectional LSTM) — comparison model

Multi-output: predicts BOTH type_pair and relation_type simultaneously
using two classification heads with a shared encoder backbone.

Uses the same features as the Baseline models (~26 features) for fair
comparison. The architectural difference (not feature difference) is
what we evaluate.

Usage:
    cd backend
    python -m ml.models.deep_learning.deep_learning_train
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Shared metrics function — single source of truth across all pipelines
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ml.models.helpers import (
    evaluate_multi_output,
    print_multi_output_results,
)

# ─── CPU Parallelism ──────────────────────────────────────────────────────
_NUM_CPUS = os.cpu_count() or 4
torch.set_num_threads(_NUM_CPUS)
torch.set_num_interop_threads(max(1, _NUM_CPUS // 2))


def _get_best_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ─── Paths ────────────────────────────────────────────────────────────────
_SCRIPT_DIR = Path(__file__).resolve().parent
_ML_DIR = _SCRIPT_DIR.parent.parent
_BACKEND_DIR = _ML_DIR.parent
_DATA_DIR = _BACKEND_DIR / "data"

# ─── Config ───────────────────────────────────────────────────────────────
CONFIG = {
    "data_path": str(_DATA_DIR / "ml" / "multiclass_link_prediction.csv"),
    "results_dir": str(_DATA_DIR / "experiments"),
    "seed": 42,
    "test_size": 0.1,
    "val_size": 0.1,
    "batch_size": 4096,      # large batch — good GPU utilisation on RTX 3080
    "epochs": 300,           # full budget with early stopping, same as GNN
    "learning_rate": 3e-3,   # DL-optimal: tabular networks converge faster than GNNs
    "weight_decay": 1e-4,    # DL-optimal: lower regularisation suits flat features
    "patience": 50,          # was 30
    "loss_weight_tp": 1.0,
    "loss_weight_rel": 3.0,
    # hidden_dims reduced from [1024,512,512,256] — that was oversized for 39 input features.
    # 256 matches the representational capacity of the GNN predictor for a fair narrative,
    # but the lr/weight_decay are intentionally DL-specific (not forced to match GNN).
    "models": {
        "mlp":  {"enabled": True, "hidden_dims": [256, 256], "dropout": 0.3},
        "cnn":  {"enabled": True, "num_filters": 64, "kernel_sizes": [3, 5], "dropout": 0.3},
        "lstm": {"enabled": True, "hidden_dim": 128, "num_layers": 1, "dropout": 0.3},
    },
}



# ═══════════════════════════════════════════════════════════════════════════
# 1. Load data
# ═══════════════════════════════════════════════════════════════════════════

def load_data(config: dict) -> dict:
    """Load multi-output dataset with two label columns."""
    print("[1/4] Loading data...")

    data_path = Path(config["data_path"])
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Run: python cti_pipeline/run_pipeline.py --dataset"
        )

    df = pd.read_csv(data_path)
    num_pos = (df["type_pair"] != "no_edge").sum()
    num_neg = (df["type_pair"] == "no_edge").sum()
    print(f"  Loaded {len(df):,} samples ({num_pos:,} pos + {num_neg:,} neg) with {len(df.columns)} columns")

    # ── Filter ultra-rare relations and type_pairs (matches GNN MIN=20) ──
    MIN_SAMPLES = 100
    pos_mask = df["relation_type"] != "no_edge"
    rel_counts = df.loc[pos_mask, "relation_type"].value_counts()
    micro_rels = rel_counts[rel_counts < MIN_SAMPLES].index.tolist()
    if micro_rels:
        drop_mask = df["relation_type"].isin(micro_rels)
        print(f"  Filtered {drop_mask.sum():,} samples from {len(micro_rels)} "
              f"micro relations (< {MIN_SAMPLES}): {micro_rels}")
        df = df[~drop_mask].reset_index(drop=True)

    tp_counts = df.loc[df["type_pair"] != "no_edge", "type_pair"].value_counts()
    micro_tps = tp_counts[tp_counts < MIN_SAMPLES].index.tolist()
    if micro_tps:
        drop_mask = df["type_pair"].isin(micro_tps)
        print(f"  Filtered {drop_mask.sum():,} samples from {len(micro_tps)} "
              f"micro type-pairs (< {MIN_SAMPLES}): {micro_tps}")
        df = df[~drop_mask].reset_index(drop=True)

    # ── Verify multi-output columns ───────────────────────────────────────
    label_cols = ["type_pair", "relation_type"]
    for col in label_cols:
        if col not in df.columns:
            raise ValueError(
                f"Missing label column '{col}' in dataset.\n"
                f"Found columns: {list(df.columns)}\n"
                "Regenerate dataset with create_multiclass_link_dataset.py"
            )

    # ── Identify columns ──────────────────────────────────────────────────
    ui_cols = ["src_id", "src_value", "dst_id", "dst_value"]
    cat_cols = ["src_type", "dst_type"]

    numeric_cols = [
        c for c in df.columns
        if c not in ui_cols + cat_cols + label_cols
        and df[c].dtype in ["int64", "float64", "int32", "float32"]
    ]

    # ── Build features (same as Baseline for fair comparison) ─────────────
    type_dummies = pd.get_dummies(df[cat_cols], prefix=cat_cols, dtype=np.float32)
    X_df = pd.concat([df[numeric_cols], type_dummies], axis=1)
    print(f"  Numeric features: {len(numeric_cols)}")
    print(f"  One-hot features: {len(type_dummies.columns)} (from {cat_cols})")
    print(f"  Total features: {len(X_df.columns)}")

    feature_cols = list(X_df.columns)
    X = X_df.values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0)

    # ── Encode labels ─────────────────────────────────────────────────────
    le_type_pair = LabelEncoder()
    le_relation = LabelEncoder()

    y_type_pair = le_type_pair.fit_transform(df["type_pair"])
    y_relation = le_relation.fit_transform(df["relation_type"])
    y = np.column_stack([y_type_pair, y_relation])

    print(f"  type_pair classes: {len(le_type_pair.classes_)}")
    for i, cls in enumerate(le_type_pair.classes_):
        count = (y_type_pair == i).sum()
        pct = 100 * count / len(y_type_pair)
        print(f"    {i:>2}: {cls:<30} {count:>7,} ({pct:5.1f}%)")

    print(f"  relation_type classes: {len(le_relation.classes_)}")
    for i, cls in enumerate(le_relation.classes_):
        count = (y_relation == i).sum()
        pct = 100 * count / len(y_relation)
        print(f"    {i:>2}: {cls:<25} {count:>7,} ({pct:5.1f}%)")

    # ── Split (stratify on type_pair) ─────────────────────────────────────
    seed = config["seed"]
    val_frac = config["val_size"] / (1.0 - config["test_size"])
    is_positive = (df["type_pair"] != "no_edge").values

    # ── Unified-splits fast-path: use pre-assigned split column ───────────
    # When the CSV was created with --from-gnn-splits, the 'split' column
    # contains "train"/"val"/"test" that match the GNN's exact edge splits.
    if "split" in df.columns and df["split"].isin(["train", "val", "test"]).all():
        print("  Using pre-assigned GNN-unified splits from 'split' column.")
        train_mask_idx = (df["split"] == "train").values
        val_mask_idx   = (df["split"] == "val").values
        test_mask_idx  = (df["split"] == "test").values

        neg_mask     = (df["type_pair"] == "no_edge").values
        pos_mask_all = ~neg_mask
        n_neg = neg_mask.sum()

        n_val_pos  = val_mask_idx[pos_mask_all].sum()
        n_test_pos = test_mask_idx[pos_mask_all].sum()
        n_train_pos = train_mask_idx[pos_mask_all].sum()
        total_pos = n_train_pos + n_val_pos + n_test_pos

        rng_split = np.random.RandomState(seed)
        neg_idx = np.where(neg_mask)[0]
        rng_split.shuffle(neg_idx)

        n_val_neg  = int(round(n_neg * n_val_pos  / total_pos)) if total_pos else 0
        n_test_neg = int(round(n_neg * n_test_pos / total_pos)) if total_pos else 0

        val_neg_idx   = neg_idx[:n_val_neg]
        test_neg_idx  = neg_idx[n_val_neg:n_val_neg + n_test_neg]
        train_neg_idx = neg_idx[n_val_neg + n_test_neg:]

        train_idx_all = np.concatenate([np.where(train_mask_idx & pos_mask_all)[0], train_neg_idx])
        val_idx_all   = np.concatenate([np.where(val_mask_idx   & pos_mask_all)[0], val_neg_idx])
        test_idx_all  = np.concatenate([np.where(test_mask_idx  & pos_mask_all)[0], test_neg_idx])

        X_train = X[train_idx_all];  y_train = y[train_idx_all];  pos_train = is_positive[train_idx_all]
        X_val   = X[val_idx_all];    y_val   = y[val_idx_all];    pos_val   = is_positive[val_idx_all]
        X_test  = X[test_idx_all];   y_test  = y[test_idx_all];   pos_test  = is_positive[test_idx_all]

        print(f"  Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")
        print(f"  Test positives: {pos_test.sum():,} / {len(pos_test):,}")

    else:
        # ── Fallback: independent stratified split ────────────────────────
        class_counts = np.bincount(y_type_pair)
        rare_mask = np.array([class_counts[yi] < 2 for yi in y_type_pair])

        if rare_mask.any():
            print(f"  ⚠️  {rare_mask.sum()} samples in singleton classes → forced to train")
            X_rare, y_rare, pos_rare = X[rare_mask], y[rare_mask], is_positive[rare_mask]
            X_rest, y_rest, pos_rest = X[~rare_mask], y[~rare_mask], is_positive[~rare_mask]
            y_tp_rest = y_type_pair[~rare_mask]

            X_temp, X_test, y_temp, y_test, pos_temp, pos_test = train_test_split(
                X_rest, y_rest, pos_rest, test_size=config["test_size"],
                random_state=seed, stratify=y_tp_rest,
            )
            X_train, X_val, y_train, y_val, pos_train, pos_val = train_test_split(
                X_temp, y_temp, pos_temp, test_size=val_frac,
                random_state=seed, stratify=y_temp[:, 0],
            )
            X_train = np.vstack([X_train, X_rare])
            y_train = np.vstack([y_train, y_rare])
            pos_train = np.concatenate([pos_train, pos_rare])
        else:
            X_temp, X_test, y_temp, y_test, pos_temp, pos_test = train_test_split(
                X, y, is_positive, test_size=config["test_size"],
                random_state=seed, stratify=y_type_pair,
            )
            X_train, X_val, y_train, y_val, pos_train, pos_val = train_test_split(
                X_temp, y_temp, pos_temp, test_size=val_frac,
                random_state=seed, stratify=y_temp[:, 0],
            )

        print(f"  Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,}")
        print(f"  Test positives: {pos_test.sum():,} / {len(pos_test):,}")

    # ── Scale ─────────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # ── Class weights (mirrors GNN compute_class_weights — training labels only) ──
    def _inv_freq_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
        counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
        counts = np.clip(counts, 1, None)
        w = 1.0 / counts
        w = w / w.sum() * n_classes   # normalise so mean weight ≈ 1
        w = np.clip(w, None, 3.0)     # cap at 3.0 — prevents extreme upweighting of tiny classes
        return torch.tensor(w, dtype=torch.float32)

    cw_tp  = _inv_freq_weights(y_train[:, 0], len(le_type_pair.classes_))
    cw_rel = _inv_freq_weights(y_train[:, 1], len(le_relation.classes_))
    print(f"  Class weights: tp min={cw_tp.min():.2f} max={cw_tp.max():.2f} | "
          f"rel min={cw_rel.min():.2f} max={cw_rel.max():.2f}")

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "le_type_pair": le_type_pair,
        "le_relation": le_relation,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "pos_train": pos_train, "pos_val": pos_val, "pos_test": pos_test,
        "cw_type_pair": cw_tp,
        "cw_relation":  cw_rel,
    }


def make_dataloaders(data: dict, batch_size: int) -> tuple:
    """Create PyTorch DataLoaders from numpy arrays."""
    def _to_dataset(X, y):
        return TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )

    train_ds = _to_dataset(data["X_train"], data["y_train"])
    val_ds = _to_dataset(data["X_val"], data["y_val"])
    test_ds = _to_dataset(data["X_test"], data["y_test"])

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, pin_memory=pin)

    return train_loader, val_loader, test_loader


# ═══════════════════════════════════════════════════════════════════════════
# 2. Model architectures
# ═══════════════════════════════════════════════════════════════════════════

class MultiOutputMLP(nn.Module):
    """High-capacity MLP with pre-norm residual blocks and hierarchical heads."""

    def __init__(self, input_dim, num_type_pairs, num_relations,
                 hidden_dims=None, dropout=0.1):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [1024, 512, 512, 256]

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.GELU(),
            nn.BatchNorm1d(hidden_dims[0]),
        )

        self.blocks = nn.ModuleList()
        self.skip_projs = nn.ModuleList()
        prev_dim = hidden_dims[0]
        for hidden_dim in hidden_dims[1:]:
            self.blocks.append(nn.Sequential(
                nn.BatchNorm1d(prev_dim),
                nn.Linear(prev_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            ))
            self.skip_projs.append(
                nn.Linear(prev_dim, hidden_dim) if prev_dim != hidden_dim else nn.Identity()
            )
            prev_dim = hidden_dim

        encoder_dim = hidden_dims[-1]

        self.head_type_pair = nn.Sequential(
            nn.BatchNorm1d(encoder_dim),
            nn.Linear(encoder_dim, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, num_type_pairs),
        )

        self.head_relation = nn.Sequential(
            nn.Linear(encoder_dim + num_type_pairs, 256),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, num_relations),
        )

    def forward(self, x):
        x = self.input_proj(x)
        for block, skip in zip(self.blocks, self.skip_projs):
            x = block(x) + skip(x)

        tp_logits = self.head_type_pair(x)
        tp_soft = F.softmax(tp_logits.detach(), dim=1)
        rel_logits = self.head_relation(torch.cat([x, tp_soft], dim=1))
        return tp_logits, rel_logits


class MultiOutputCNN(nn.Module):
    """1D CNN with multi-scale kernels and hierarchical heads."""

    def __init__(self, input_dim, num_type_pairs, num_relations,
                 num_filters=128, kernel_sizes=None, dropout=0.1):
        super().__init__()
        if kernel_sizes is None:
            kernel_sizes = [3, 5]

        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, num_filters, kernel_size=k, padding=k // 2),
                nn.GELU(), nn.BatchNorm1d(num_filters), nn.AdaptiveMaxPool1d(1),
            )
            for k in kernel_sizes
        ])

        conv_out = num_filters * len(kernel_sizes)

        self.shared = nn.Sequential(
            nn.Linear(conv_out, 256), nn.GELU(), nn.BatchNorm1d(256), nn.Dropout(dropout),
            nn.Linear(256, 256), nn.GELU(), nn.BatchNorm1d(256), nn.Dropout(dropout),
        )

        self.head_type_pair = nn.Sequential(
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, num_type_pairs),
        )

        self.head_relation = nn.Sequential(
            nn.Linear(256 + num_type_pairs, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, num_relations),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        conv_outs = [conv(x).squeeze(-1) for conv in self.convs]
        x = torch.cat(conv_outs, dim=1)
        shared = self.shared(x)

        tp_logits = self.head_type_pair(shared)
        tp_soft = F.softmax(tp_logits.detach(), dim=1)
        rel_logits = self.head_relation(torch.cat([shared, tp_soft], dim=1))
        return tp_logits, rel_logits


class MultiOutputLSTM(nn.Module):
    """Bidirectional LSTM with feature chunking and hierarchical heads."""

    def __init__(self, input_dim, num_type_pairs, num_relations,
                 hidden_dim=128, num_layers=1, dropout=0.1):
        super().__init__()
        self.chunk_size = 8
        self.input_dim = input_dim
        seq_len = (input_dim + self.chunk_size - 1) // self.chunk_size
        self.padded_dim = seq_len * self.chunk_size

        self.lstm = nn.LSTM(
            input_size=self.chunk_size, hidden_size=hidden_dim,
            num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0, bidirectional=True,
        )

        lstm_out = hidden_dim * 2  # bidirectional

        self.shared = nn.Sequential(
            nn.Linear(lstm_out, 256), nn.GELU(), nn.BatchNorm1d(256), nn.Dropout(dropout),
            nn.Linear(256, 256), nn.GELU(), nn.BatchNorm1d(256), nn.Dropout(dropout),
        )

        self.head_type_pair = nn.Sequential(
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, num_type_pairs),
        )

        self.head_relation = nn.Sequential(
            nn.Linear(256 + num_type_pairs, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, num_relations),
        )

    def forward(self, x):
        batch_size = x.size(0)
        if x.size(1) < self.padded_dim:
            x = F.pad(x, (0, self.padded_dim - x.size(1)))
        x = x.view(batch_size, -1, self.chunk_size)

        lstm_out, _ = self.lstm(x)
        x = lstm_out[:, -1, :]
        shared = self.shared(x)

        tp_logits = self.head_type_pair(shared)
        tp_soft = F.softmax(tp_logits.detach(), dim=1)
        rel_logits = self.head_relation(torch.cat([shared, tp_soft], dim=1))
        return tp_logits, rel_logits


# ═══════════════════════════════════════════════════════════════════════════
# 4. Training loop
# ═══════════════════════════════════════════════════════════════════════════

def train_model(model, train_loader, val_loader, config, device,
                class_weights_tp=None, class_weights_rel=None):
    """Train with OneCycleLR, early stopping on val_joint_accuracy."""

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config.get("weight_decay", 1e-4),
    )

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config["learning_rate"],
        epochs=config["epochs"],
        steps_per_epoch=len(train_loader),
        pct_start=0.1, anneal_strategy='cos',
        div_factor=10, final_div_factor=100,
    )

    w_tp  = class_weights_tp.to(device)  if class_weights_tp  is not None else None
    w_rel = class_weights_rel.to(device) if class_weights_rel is not None else None
    criterion_tp  = nn.CrossEntropyLoss(weight=w_tp,  label_smoothing=0.1)
    criterion_rel = nn.CrossEntropyLoss(weight=w_rel, label_smoothing=0.1)
    print(f"    Using weighted CrossEntropyLoss (class weights: {'on' if w_tp is not None else 'off'})")

    loss_w_tp = config.get("loss_weight_tp", 1.0)
    loss_w_rel = config.get("loss_weight_rel", 1.0)

    best_val_joint_acc = 0.0
    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    patience = config.get("patience", 25)

    num_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    best_epoch = 0
    training_history = []
    t_start = time.perf_counter()

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        train_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_tp = y_batch[:, 0].to(device)
            y_rel = y_batch[:, 1].to(device)

            optimizer.zero_grad()
            logits_tp, logits_rel = model(X_batch)
            loss = loss_w_tp * criterion_tp(logits_tp, y_tp) + loss_w_rel * criterion_rel(logits_rel, y_rel)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ── Validate ──────────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        val_correct_tp = 0
        val_correct_rel = 0
        val_correct_both = 0
        val_total = 0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_tp = y_batch[:, 0].to(device)
                y_rel = y_batch[:, 1].to(device)

                logits_tp, logits_rel = model(X_batch)
                loss_tp = criterion_tp(logits_tp, y_tp)
                loss_rel = criterion_rel(logits_rel, y_rel)
                val_loss += (loss_w_tp * loss_tp + loss_w_rel * loss_rel).item()

                pred_tp = logits_tp.argmax(dim=1)
                pred_rel = logits_rel.argmax(dim=1)

                val_correct_tp += (pred_tp == y_tp).sum().item()
                val_correct_rel += (pred_rel == y_rel).sum().item()
                val_correct_both += ((pred_tp == y_tp) & (pred_rel == y_rel)).sum().item()
                val_total += y_tp.size(0)

        val_loss /= len(val_loader)
        val_joint_acc = val_correct_both / val_total if val_total > 0 else 0.0

        training_history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_joint_accuracy": val_joint_acc,
            "val_relation_accuracy": val_correct_rel / val_total if val_total > 0 else 0.0,
            "val_type_pair_accuracy": val_correct_tp / val_total if val_total > 0 else 0.0,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })

        if val_joint_acc > best_val_joint_acc:
            best_val_joint_acc = val_joint_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"  Epoch {epoch}: train_loss={train_loss:.4f}, "
                  f"val_loss={val_loss:.4f}, val_joint={val_joint_acc:.4f}, "
                  f"best={best_val_joint_acc:.4f}, lr={lr_now:.2e}")

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch} (best val_joint={best_val_joint_acc:.4f})")
            break

    training_time = time.perf_counter() - t_start

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        print("  [WARN] No improvement recorded, using final model state")

    val_info = {
        "val_best_loss": best_val_loss,
        "val_best_joint_accuracy": best_val_joint_acc,
        "val_type_pair_accuracy": val_correct_tp / val_total if val_total > 0 else 0.0,
        "val_relation_accuracy": val_correct_rel / val_total if val_total > 0 else 0.0,
        "training_diagnostics": {
            "training_time_seconds": round(training_time, 2),
            "total_epochs": epoch,
            "best_epoch": best_epoch,
            "num_parameters": num_parameters,
            "trainable_parameters": trainable_parameters,
        },
        "training_history": training_history,
    }
    return model, val_info


# ═══════════════════════════════════════════════════════════════════════════
# 5. Test evaluation
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_dl_model(model, test_loader, device, le_type_pair, le_relation,
                      pos_mask=None):
    """Evaluate a multi-output PyTorch model on the test set."""
    model.eval()
    all_logits_tp, all_logits_rel, all_labels = [], [], []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            logits_tp, logits_rel = model(X_batch)
            all_logits_tp.append(logits_tp.cpu())
            all_logits_rel.append(logits_rel.cpu())
            all_labels.append(y_batch)

    logits_tp = torch.cat(all_logits_tp, dim=0)
    logits_rel = torch.cat(all_logits_rel, dim=0)
    y_true = torch.cat(all_labels, dim=0).numpy()

    y_prob_tp = F.softmax(logits_tp, dim=1).numpy()
    y_pred_tp = logits_tp.argmax(dim=1).numpy()
    y_prob_rel = F.softmax(logits_rel, dim=1).numpy()
    y_pred_rel = logits_rel.argmax(dim=1).numpy()

    y_pred = np.column_stack([y_pred_tp, y_pred_rel])
    return evaluate_multi_output(y_true, y_pred, y_prob_tp, y_prob_rel, le_type_pair, le_relation,
                                 pos_mask=pos_mask)


# ═══════════════════════════════════════════════════════════════════════════
# 6. Main pipeline
# ═══════════════════════════════════════════════════════════════════════════

def _train_and_evaluate(model, model_name, train_loader, val_loader, test_loader,
                        config, device, data):
    """Train one model, evaluate, and return metrics dict."""
    print(f"\n  Training {model_name} (MultiOutput, Hierarchical)...")
    model = model.to(device)
    model, val_info = train_model(
        model, train_loader, val_loader, config, device,
        class_weights_tp=data.get("cw_type_pair"),
        class_weights_rel=data.get("cw_relation"),
    )

    t_infer = time.perf_counter()
    metrics = evaluate_dl_model(model, test_loader, device,
                                data["le_type_pair"], data["le_relation"],
                                pos_mask=data.get("pos_test"))
    inference_time = time.perf_counter() - t_infer

    metrics["model"] = model_name
    metrics["trained_model"] = model
    metrics["val_joint_accuracy"] = val_info["val_best_joint_accuracy"]
    metrics["val_type_pair_accuracy"] = val_info["val_type_pair_accuracy"]
    metrics["val_relation_accuracy"] = val_info["val_relation_accuracy"]
    diag = val_info.get("training_diagnostics", {})
    diag["inference_time_seconds"] = round(inference_time, 4)
    metrics["training_diagnostics"] = diag
    metrics["training_history"] = val_info.get("training_history", [])
    return metrics


def train_all_models(config=None):
    if config is None:
        config = CONFIG

    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])

    device = _get_best_device()
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    print("=" * 70)
    print("DEEP LEARNING MODELS — Multi-Output Link Prediction")
    print("(type_pair + relation_type)")
    print("=" * 70)
    print()

    data = load_data(config)
    train_loader, val_loader, test_loader = make_dataloaders(data, config["batch_size"])

    num_features = data["X_train"].shape[1]
    num_type_pairs = len(data["le_type_pair"].classes_)
    num_relations = len(data["le_relation"].classes_)
    models_cfg = config["models"]
    all_results = []

    # Disable class weights if requested
    if config.get("no_class_weights"):
        data["cw_type_pair"] = None
        data["cw_relation"] = None

    print(f"\n[2/4] Training models (input_dim={num_features}, "
          f"type_pairs={num_type_pairs}, relations={num_relations})...")

    # ── MLP ───────────────────────────────────────────────────────────────
    if models_cfg["mlp"]["enabled"]:
        cfg = models_cfg["mlp"]
        model = MultiOutputMLP(
            input_dim=num_features, num_type_pairs=num_type_pairs,
            num_relations=num_relations,
            hidden_dims=cfg.get("hidden_dims", [512, 512, 256]),
            dropout=cfg.get("dropout", 0.1),
        )
        metrics = _train_and_evaluate(model, "MLP", train_loader, val_loader,
                                      test_loader, config, device, data)
        all_results.append(metrics)
        print_multi_output_results("MLP", metrics)

    # ── CNN ───────────────────────────────────────────────────────────────
    if models_cfg["cnn"]["enabled"]:
        cfg = models_cfg["cnn"]
        model = MultiOutputCNN(
            input_dim=num_features, num_type_pairs=num_type_pairs,
            num_relations=num_relations,
            num_filters=cfg.get("num_filters", 64),
            kernel_sizes=cfg.get("kernel_sizes", [3, 5]),
            dropout=cfg.get("dropout", 0.1),
        )
        metrics = _train_and_evaluate(model, "CNN", train_loader, val_loader,
                                      test_loader, config, device, data)
        all_results.append(metrics)
        print_multi_output_results("CNN", metrics)

    # ── LSTM ──────────────────────────────────────────────────────────────
    if models_cfg["lstm"]["enabled"]:
        cfg = models_cfg["lstm"]
        model = MultiOutputLSTM(
            input_dim=num_features, num_type_pairs=num_type_pairs,
            num_relations=num_relations,
            hidden_dim=cfg.get("hidden_dim", 64),
            num_layers=cfg.get("num_layers", 1),
            dropout=cfg.get("dropout", 0.1),
        )
        metrics = _train_and_evaluate(model, "LSTM", train_loader, val_loader,
                                      test_loader, config, device, data)
        all_results.append(metrics)
        print_multi_output_results("LSTM", metrics)

    # ── Save results ──────────────────────────────────────────────────────
    print("\n[3/4] Saving results...")
    base_results_dir = Path(config["results_dir"])
    date_str = datetime.now().strftime("%Y%m%d")
    summary_results = []

    for r in all_results:
        model_slug = r["model"].lower().replace(" ", "_")
        save_dir = base_results_dir / f"dl_{model_slug}_{date_str}"
        save_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Build summary (exclude heavy keys for console)
        summary = {"model": r["model"]}
        _heavy_keys = ("classification_report", "confusion_matrix",
                       "per_class_f1", "per_class_precision", "per_class_recall")
        for task in ["type_pair", "relation_type"]:
            summary[task] = {k: v for k, v in r[task].items() if k not in _heavy_keys}
            for pc_key in ("per_class_f1", "per_class_precision", "per_class_recall"):
                summary[task][pc_key] = r[task].get(pc_key, {})
        summary["joint_accuracy"] = r["joint_accuracy"]
        summary["threshold_metrics"] = r["threshold_metrics"]
        summary["val_joint_accuracy"] = r.get("val_joint_accuracy", 0.0)
        for key in ("positive_only", "negative_only", "link_detection", "sample_counts"):
            if key in r:
                summary[key] = r[key]
        summary["training_diagnostics"] = r.get("training_diagnostics", {})
        summary_results.append(summary)

        # Save detailed results JSON
        results_file = save_dir / f"results_{timestamp}.json"
        with open(results_file, "w") as f:
            json.dump({
                "task": "multi_output_link_prediction",
                "model": f"dl_{model_slug}",
                "timestamp": timestamp,
                "metrics": {
                    "type_pair": summary["type_pair"],
                    "relation_type": summary["relation_type"],
                    "joint_accuracy": summary["joint_accuracy"],
                    "threshold_metrics": summary["threshold_metrics"],
                    "val_joint_accuracy": summary["val_joint_accuracy"],
                    "positive_only": summary.get("positive_only", {}),
                    "negative_only": summary.get("negative_only", {}),
                    "link_detection": summary.get("link_detection", {}),
                    "sample_counts": summary.get("sample_counts", {}),
                },
                "training_diagnostics": r.get("training_diagnostics", {}),
                "training_history": r.get("training_history", []),
                "config": {
                    "model_params": config["models"].get(model_slug, {}),
                    "seed": config["seed"],
                    "batch_size": config["batch_size"],
                    "epochs": config["epochs"],
                    "learning_rate": config["learning_rate"],
                    "patience": config["patience"],
                },
                "data": {
                    "dataset": str(config["data_path"]),
                    "device": str(device),
                    "train_samples": len(data["X_train"]),
                    "val_samples": len(data["X_val"]),
                    "test_samples": len(data["X_test"]),
                    "num_features": num_features,
                    "classes": {
                        "type_pair": list(data["le_type_pair"].classes_),
                        "relation_type": list(data["le_relation"].classes_),
                    },
                },
            }, f, indent=2, default=str)

        # Save model weights
        if "trained_model" in r:
            model_file = save_dir / f"model_{timestamp}.pt"
            torch.save({
                "model_state_dict": r["trained_model"].state_dict(),
                "model_type": model_slug,
                "config": config["models"].get(model_slug, {}),
            }, model_file)
            print(f"  Model saved: {model_file}")

        # Save per-task reports and confusion matrices
        for task in ["type_pair", "relation_type"]:
            report_path = save_dir / f"{model_slug}_{task}_report.json"
            with open(report_path, "w") as f:
                json.dump(r[task]["classification_report"], f, indent=2, default=str)

            cm_classes = (data["le_type_pair"].classes_ if task == "type_pair"
                          else data["le_relation"].classes_)
            cm_path = save_dir / f"{model_slug}_{task}_confusion_matrix.json"
            with open(cm_path, "w") as f:
                json.dump({"classes": list(cm_classes), "matrix": r[task]["confusion_matrix"]}, f, indent=2)

        print(f"  Saved to: {save_dir}/")

    # ── Summary table ─────────────────────────────────────────────────────
    print("\n[4/4] Summary")
    print("=" * 120)
    print(f"{'Model':<12} {'Task':<16} {'Accuracy':<10} {'Macro F1':<10} "
          f"{'W-F1':<10} {'Kappa':<10} {'MCC':<10} {'Joint Acc':<10} {'Val Joint':<10}")
    print("-" * 120)

    for r in sorted(summary_results, key=lambda x: x.get("joint_accuracy", 0), reverse=True):
        tp = r["type_pair"]
        print(f"{r['model']:<12} {'type_pair':<16} {tp['accuracy']:<10.4f} "
              f"{tp['macro_f1']:<10.4f} {tp['weighted_f1']:<10.4f} "
              f"{tp['cohen_kappa']:<10.4f} {tp['mcc']:<10.4f} "
              f"{r['joint_accuracy']:<10.4f} {r.get('val_joint_accuracy', 0.0):<10.4f}")
        rel = r["relation_type"]
        print(f"{'':<12} {'relation_type':<16} {rel['accuracy']:<10.4f} "
              f"{rel['macro_f1']:<10.4f} {rel['weighted_f1']:<10.4f} "
              f"{rel['cohen_kappa']:<10.4f} {rel['mcc']:<10.4f}")
        print("-" * 120)

    print("=" * 120)
    return all_results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Deep learning multi-output link prediction")
    parser.add_argument("--data-path", type=str, default=None,
                        help="Path to CSV dataset (default: data/ml/multiclass_link_prediction.csv)")
    parser.add_argument("--model", choices=["mlp", "cnn", "lstm"], default=None,
                        help="Train a single model instead of all three")
    parser.add_argument("--epochs", type=int, default=None,
                        help=f"Override epochs (default: {CONFIG['epochs']})")
    parser.add_argument("--patience", type=int, default=None,
                        help=f"Override early stopping patience (default: {CONFIG['patience']})")
    parser.add_argument("--batch-size", type=int, default=None,
                        help=f"Override batch size (default: {CONFIG['batch_size']})")
    parser.add_argument("--no-class-weights", action="store_true",
                        help="Disable class weights in loss function")
    args = parser.parse_args()

    config = dict(CONFIG)
    config["models"] = {k: dict(v) for k, v in CONFIG["models"].items()}

    if args.data_path:
        config["data_path"] = args.data_path
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.patience is not None:
        config["patience"] = args.patience
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.no_class_weights:
        config["no_class_weights"] = True

    # If a single model is requested, disable the others
    if args.model:
        for name in config["models"]:
            config["models"][name]["enabled"] = (name == args.model)

    train_all_models(config)


if __name__ == "__main__":
    main()