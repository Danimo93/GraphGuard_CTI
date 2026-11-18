#!/usr/bin/env python3
"""
Baseline Models for Multi-Output Link Prediction

Trains traditional ML models on the multi-output CSV:
- Random Forest (via MultiOutputClassifier)
- XGBoost (via MultiOutputClassifier, if available)
- Logistic Regression (via MultiOutputClassifier)

Multi-output: predicts BOTH type_pair and relation_type simultaneously.

Standalone — no external config dependency.

Usage:
    cd backend/ml/models/baseline
    python baseline_train.py

    # Or from backend/:
    python -m ml.models.baseline.baseline_train
"""

from logging import config
import sys
import json
import time
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

import os
os.environ["OMP_NUM_THREADS"] = "1"  # Disable OpenMP for XGBoost to prevent M1 segfaults (if XGBoost is installed)

import warnings
warnings.filterwarnings("ignore", message="resource_tracker:")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# Shared metrics and evaluation — single source of truth across all pipelines
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ml.models.helpers import (
    evaluate_multi_output,
    print_multi_output_results,
    CONFIDENCE_THRESHOLD,
)

# Try to import XGBoost
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("[WARN] XGBoost not installed. Run: pip install xgboost")

# ─── Paths relative to script location ────────────────────────────────────
_SCRIPT_DIR = Path(__file__).resolve().parent                  # baseline/
_ML_DIR = _SCRIPT_DIR.parent.parent                            # ml/
_BACKEND_DIR = _ML_DIR.parent                                  # backend/
_DATA_DIR = _BACKEND_DIR / "data"                              # backend/data/

# ─── Config ───────────────────────────────────────────────────────────────
CONFIG = {
    "data_path": str(_DATA_DIR / "ml" / "multiclass_link_prediction.csv"),
    "results_dir": str(_DATA_DIR / "experiments"),
    "seed": 42,
    "test_size": 0.1,
    "val_size": 0.1,
    "models": {
        "random_forest": {
            "enabled": True,
            "n_estimators": 200,
            "max_depth": 15,
            "min_samples_split": 5,
            "n_jobs": -1,
        },
        "xgboost": {
            "enabled": True,
            "n_estimators": 200,
            "max_depth": 8,
            "learning_rate": 0.1,
            "n_jobs": -1,
        },
        "logistic_regression": {
            "enabled": True,
            "max_iter": 1000,
            "C": 1.0,
        },
    },
}



# ═══════════════════════════════════════════════════════════════════════════
# 1. Load data (multi-output)
# ═══════════════════════════════════════════════════════════════════════════

def load_data(config: dict) -> dict:
    """Load multi-output dataset with two label columns."""
    print("[1/4] Loading data...")

    data_path = Path(config["data_path"])
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Run: python create_multiclass_link_dataset.py"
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
    # UI-only columns (not for training)
    ui_cols = ["src_id", "src_value", "dst_id", "dst_value"]

    # Categorical string columns → one-hot encode
    cat_cols = ["src_type", "dst_type"]

    # Numeric feature columns
    numeric_cols = [
        c for c in df.columns
        if c not in ui_cols + cat_cols + label_cols
        and df[c].dtype in ["int64", "float64", "int32", "float32"]
    ]

    # One-hot encode src_type and dst_type
    type_dummies = pd.get_dummies(df[cat_cols], prefix=cat_cols, dtype=np.float32)
    print(f"  Numeric features: {len(numeric_cols)}")
    print(f"  One-hot features: {len(type_dummies.columns)} (from {cat_cols})")

    X = pd.concat([df[numeric_cols], type_dummies], axis=1)
    feature_cols = list(X.columns)
    X = X.values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0)

    # ── Encode labels (two separate encoders) ─────────────────────────────
    le_type_pair = LabelEncoder()
    le_relation = LabelEncoder()

    y_type_pair = le_type_pair.fit_transform(df["type_pair"])
    y_relation = le_relation.fit_transform(df["relation_type"])

    # Stack for multi-output: (n_samples, 2)
    y = np.column_stack([y_type_pair, y_relation])

    # Track positive vs negative samples (for positive-only metrics)
    is_positive = (df["type_pair"] != "no_edge").values

    print(f"  Total features: {len(feature_cols)}")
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

    # ── Split (stratify on type_pair) ───────────────────────────────────────
    seed = config["seed"]
    val_frac = config["val_size"] / (1.0 - config["test_size"])

    # ── Unified-splits fast-path: use pre-assigned split column ───────────
    # When the CSV was created with --from-gnn-splits the 'split' column
    # contains "train" / "val" / "test" matching the GNN's exact splits.
    # Using it here guarantees all model families evaluate on the *same*
    # test edges, satisfying the fair-comparison requirement.
    if "split" in df.columns and df["split"].isin(["train", "val", "test"]).all():
        print("  Using pre-assigned GNN-unified splits from 'split' column.")
        train_mask_idx = (df["split"] == "train").values
        val_mask_idx   = (df["split"] == "val").values
        test_mask_idx  = (df["split"] == "test").values

        # Distribute negatives across splits proportionally
        # (negatives were all tagged "train" by create_dataset —
        #  we redistribute val/test negatives proportionally here so
        #  the neg:pos ratio stays constant across all three splits).
        neg_mask = (df["type_pair"] == "no_edge").values
        n_neg = neg_mask.sum()
        pos_mask_all = ~neg_mask

        # Counts from the positive split assignments
        n_val_pos  = val_mask_idx[pos_mask_all].sum()
        n_test_pos = test_mask_idx[pos_mask_all].sum()
        n_train_pos = train_mask_idx[pos_mask_all].sum()
        total_pos = n_train_pos + n_val_pos + n_test_pos

        rng_split = np.random.RandomState(seed)
        neg_idx = np.where(neg_mask)[0]
        rng_split.shuffle(neg_idx)

        # Proportional split of negatives matching positive split sizes
        n_val_neg  = int(round(n_neg * n_val_pos  / total_pos)) if total_pos else 0
        n_test_neg = int(round(n_neg * n_test_pos / total_pos)) if total_pos else 0
        n_train_neg = n_neg - n_val_neg - n_test_neg

        val_neg_idx   = neg_idx[:n_val_neg]
        test_neg_idx  = neg_idx[n_val_neg:n_val_neg + n_test_neg]
        train_neg_idx = neg_idx[n_val_neg + n_test_neg:]

        # Merge positive and negative indices per split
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
        # Classes with <2 samples can't be stratified — force them into train
        class_counts = np.bincount(y_type_pair)
        rare_mask = np.array([class_counts[yi] < 2 for yi in y_type_pair])
        rare_classes = [le_type_pair.classes_[i] for i, c in enumerate(class_counts) if c < 2]

        if rare_mask.any():
            print(f"  ⚠️  {rare_mask.sum()} samples in singleton classes → forced to train")
            print(f"      Classes: {rare_classes}")

            X_rare, y_rare, pos_rare = X[rare_mask], y[rare_mask], is_positive[rare_mask]
            X_rest, y_rest, pos_rest = X[~rare_mask], y[~rare_mask], is_positive[~rare_mask]
            y_tp_rest = y_type_pair[~rare_mask]

            X_temp, X_test, y_temp, y_test, pos_temp, pos_test = train_test_split(
                X_rest, y_rest, pos_rest, test_size=config["test_size"],
                random_state=seed, stratify=y_tp_rest,
            )
            y_tp_temp = y_temp[:, 0]
            X_train, X_val, y_train, y_val, pos_train, pos_val = train_test_split(
                X_temp, y_temp, pos_temp, test_size=val_frac,
                random_state=seed, stratify=y_tp_temp,
            )
            # Add rare samples to training set
            X_train = np.vstack([X_train, X_rare])
            y_train = np.vstack([y_train, y_rare])
            pos_train = np.concatenate([pos_train, pos_rare])
        else:
            X_temp, X_test, y_temp, y_test, pos_temp, pos_test = train_test_split(
                X, y, is_positive, test_size=config["test_size"],
                random_state=seed, stratify=y_type_pair,
            )
            y_tp_temp = y_temp[:, 0]
            X_train, X_val, y_train, y_val, pos_train, pos_val = train_test_split(
                X_temp, y_temp, pos_temp, test_size=val_frac,
                random_state=seed, stratify=y_tp_temp,
            )

        print(f"  Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,}")
        print(f"  Test positives: {pos_test.sum():,} / {len(pos_test):,}")

    # ── Scale ─────────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "le_type_pair": le_type_pair,
        "le_relation": le_relation,
        "scaler": scaler,
        "feature_cols": feature_cols,
        # Positive masks — True for real edges, False for synthetic negatives
        "pos_train": pos_train, "pos_val": pos_val, "pos_test": pos_test,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 2. Model training (multi-output)
# ═══════════════════════════════════════════════════════════════════════════

def train_random_forest(data: dict, config: dict) -> tuple:
    """Train Random Forest for multi-output classification."""
    print("\n  Training Random Forest (MultiOutput)...")
    rf_cfg = config["models"]["random_forest"]

    base_rf = RandomForestClassifier(
        n_estimators=rf_cfg.get("n_estimators", 200),
        max_depth=rf_cfg.get("max_depth", 15),
        min_samples_split=rf_cfg.get("min_samples_split", 5),
        n_jobs=rf_cfg.get("n_jobs", -1),
        random_state=config["seed"],
    )

    model = MultiOutputClassifier(base_rf, n_jobs=-1)
    t_start = time.perf_counter()
    model.fit(data["X_train"], data["y_train"])
    training_time_seconds = time.perf_counter() - t_start

    # Validation metrics
    y_val_pred = model.predict(data["X_val"])
    y_val_prob_tp = model.estimators_[0].predict_proba(data["X_val"])
    y_val_prob_rel = model.estimators_[1].predict_proba(data["X_val"])
    val_metrics = evaluate_multi_output(
        data["y_val"], y_val_pred,
        y_val_prob_tp, y_val_prob_rel,
        data["le_type_pair"], data["le_relation"],
        pos_mask=data.get("pos_val"),
    )

    # Test metrics (final reported numbers)
    t_infer = time.perf_counter()
    y_pred = model.predict(data["X_test"])
    y_prob_tp = model.estimators_[0].predict_proba(data["X_test"])
    y_prob_rel = model.estimators_[1].predict_proba(data["X_test"])
    inference_time_seconds = time.perf_counter() - t_infer
    test_metrics = evaluate_multi_output(
        data["y_test"], y_pred,
        y_prob_tp, y_prob_rel,
        data["le_type_pair"], data["le_relation"],
        pos_mask=data.get("pos_test"),
    )

    # Feature importance (Random Forest provides this natively)
    feature_names = data.get("feature_cols", [])
    feature_importance_tp = dict(zip(
        feature_names,
        model.estimators_[0].feature_importances_.tolist(),
    )) if feature_names else {}
    feature_importance_rel = dict(zip(
        feature_names,
        model.estimators_[1].feature_importances_.tolist(),
    )) if feature_names else {}

    # Merge: val metrics stored under "val_*" keys
    metrics = test_metrics
    metrics["val_joint_accuracy"] = val_metrics["joint_accuracy"]
    metrics["val_type_pair_accuracy"] = val_metrics["type_pair"]["accuracy"]
    metrics["val_relation_accuracy"] = val_metrics["relation_type"]["accuracy"]

    # Training diagnostics
    n_estimators = rf_cfg.get("n_estimators", 200)
    metrics["training_diagnostics"] = {
        "training_time_seconds": round(training_time_seconds, 2),
        "inference_time_seconds": round(inference_time_seconds, 4),
        "n_estimators": n_estimators,
        "max_depth": rf_cfg.get("max_depth", 15),
        "num_features": data["X_train"].shape[1],
        "num_train_samples": data["X_train"].shape[0],
        "feature_importance_type_pair": feature_importance_tp,
        "feature_importance_relation_type": feature_importance_rel,
    }

    return model, metrics


def train_xgboost(data: dict, config: dict) -> tuple:
    """Train XGBoost for multi-output classification."""
    if not HAS_XGBOOST:
        print("  XGBoost not available, skipping")
        return None, None

    print("\n  Training XGBoost (MultiOutput)...")
    xgb_cfg = config["models"]["xgboost"]

    # base_xgb = xgb.XGBClassifier(
    #     n_estimators=xgb_cfg.get("n_estimators", 200),
    #     max_depth=xgb_cfg.get("max_depth", 8),
    #     learning_rate=xgb_cfg.get("learning_rate", 0.1),
    #     n_jobs=xgb_cfg.get("n_jobs", -1),
    #     random_state=config["seed"],
    #     eval_metric="mlogloss",
    # )


    base_xgb = xgb.XGBClassifier(
        n_estimators=xgb_cfg.get("n_estimators", 200),
        max_depth=xgb_cfg.get("max_depth", 8),
        learning_rate=xgb_cfg.get("learning_rate", 0.1),
        n_jobs=1,  # disable OpenMP — fixes M1 segfault
        random_state=config["seed"],
        eval_metric="mlogloss",
        tree_method="hist",
    )

    model = MultiOutputClassifier(base_xgb, n_jobs=1)
    t_start = time.perf_counter()
    model.fit(data["X_train"], data["y_train"])
    training_time_seconds = time.perf_counter() - t_start

    # CHANGED: evaluate on BOTH val and test
    # Validation metrics
    y_val_pred = model.predict(data["X_val"])
    y_val_prob_tp = model.estimators_[0].predict_proba(data["X_val"])
    y_val_prob_rel = model.estimators_[1].predict_proba(data["X_val"])
    val_metrics = evaluate_multi_output(
        data["y_val"], y_val_pred,
        y_val_prob_tp, y_val_prob_rel,
        data["le_type_pair"], data["le_relation"],
        pos_mask=data.get("pos_val"),
    )

    # Test metrics
    t_infer = time.perf_counter()
    y_pred = model.predict(data["X_test"])
    y_prob_tp = model.estimators_[0].predict_proba(data["X_test"])
    y_prob_rel = model.estimators_[1].predict_proba(data["X_test"])
    inference_time_seconds = time.perf_counter() - t_infer
    test_metrics = evaluate_multi_output(
        data["y_test"], y_pred,
        y_prob_tp, y_prob_rel,
        data["le_type_pair"], data["le_relation"],
        pos_mask=data.get("pos_test"),
    )

    # Feature importance (XGBoost provides this natively)
    feature_names = data.get("feature_cols", [])
    feature_importance_tp = dict(zip(
        feature_names,
        model.estimators_[0].feature_importances_.tolist(),
    )) if feature_names else {}
    feature_importance_rel = dict(zip(
        feature_names,
        model.estimators_[1].feature_importances_.tolist(),
    )) if feature_names else {}

    metrics = test_metrics
    metrics["val_joint_accuracy"] = val_metrics["joint_accuracy"]
    metrics["val_type_pair_accuracy"] = val_metrics["type_pair"]["accuracy"]
    metrics["val_relation_accuracy"] = val_metrics["relation_type"]["accuracy"]

    # Training diagnostics
    metrics["training_diagnostics"] = {
        "training_time_seconds": round(training_time_seconds, 2),
        "inference_time_seconds": round(inference_time_seconds, 4),
        "n_estimators": xgb_cfg.get("n_estimators", 200),
        "max_depth": xgb_cfg.get("max_depth", 8),
        "learning_rate": xgb_cfg.get("learning_rate", 0.1),
        "num_features": data["X_train"].shape[1],
        "num_train_samples": data["X_train"].shape[0],
        "feature_importance_type_pair": feature_importance_tp,
        "feature_importance_relation_type": feature_importance_rel,
    }

    return model, metrics


def train_logistic_regression(data: dict, config: dict) -> tuple:
    """Train Logistic Regression for multi-output classification."""
    print("\n  Training Logistic Regression (MultiOutput)...")
    lr_cfg = config["models"]["logistic_regression"]

    base_lr = LogisticRegression(
        max_iter=lr_cfg.get("max_iter", 1000),
        C=lr_cfg.get("C", 1.0),
        solver="lbfgs",
        random_state=config["seed"],
    )

    model = MultiOutputClassifier(base_lr, n_jobs=-1)
    t_start = time.perf_counter()
    model.fit(data["X_train"], data["y_train"])
    training_time_seconds = time.perf_counter() - t_start

    # CHANGED: evaluate on BOTH val and test
    # Validation metrics
    y_val_pred = model.predict(data["X_val"])
    y_val_prob_tp = model.estimators_[0].predict_proba(data["X_val"])
    y_val_prob_rel = model.estimators_[1].predict_proba(data["X_val"])
    val_metrics = evaluate_multi_output(
        data["y_val"], y_val_pred,
        y_val_prob_tp, y_val_prob_rel,
        data["le_type_pair"], data["le_relation"],
        pos_mask=data.get("pos_val"),
    )

    # Test metrics
    t_infer = time.perf_counter()
    y_pred = model.predict(data["X_test"])
    y_prob_tp = model.estimators_[0].predict_proba(data["X_test"])
    y_prob_rel = model.estimators_[1].predict_proba(data["X_test"])
    inference_time_seconds = time.perf_counter() - t_infer
    test_metrics = evaluate_multi_output(
        data["y_test"], y_pred,
        y_prob_tp, y_prob_rel,
        data["le_type_pair"], data["le_relation"],
        pos_mask=data.get("pos_test"),
    )

    metrics = test_metrics
    metrics["val_joint_accuracy"] = val_metrics["joint_accuracy"]
    metrics["val_type_pair_accuracy"] = val_metrics["type_pair"]["accuracy"]
    metrics["val_relation_accuracy"] = val_metrics["relation_type"]["accuracy"]

    # Training diagnostics
    # LR has no feature_importances_ but has coefficients
    num_coefficients = sum(e.coef_.size for e in model.estimators_)
    metrics["training_diagnostics"] = {
        "training_time_seconds": round(training_time_seconds, 2),
        "inference_time_seconds": round(inference_time_seconds, 4),
        "C": lr_cfg.get("C", 1.0),
        "max_iter": lr_cfg.get("max_iter", 1000),
        "num_features": data["X_train"].shape[1],
        "num_train_samples": data["X_train"].shape[0],
        "num_coefficients": num_coefficients,
    }

    return model, metrics


# ═══════════════════════════════════════════════════════════════════════════
# 4. Main pipeline
# ═══════════════════════════════════════════════════════════════════════════

def train_all_models(config: dict = None):
    if config is None:
        config = CONFIG

    print("=" * 70)
    print("BASELINE MODELS — Multi-Output Link Prediction")
    print("(type_pair + relation_type)")
    print("=" * 70)
    print()

    data = load_data(config)
    models_cfg = config["models"]
    all_results = []

    print("\n[2/4] Training models...")

    # ── Random Forest ─────────────────────────────────────────────────────
    if models_cfg["random_forest"]["enabled"]:
        rf_model, rf_metrics = train_random_forest(data, config)
        rf_metrics["model"] = "Random Forest"
        all_results.append(rf_metrics)
        print_multi_output_results("Random Forest", rf_metrics)

        # Feature importance (from type_pair estimator)
        importances = sorted(
            zip(data["feature_cols"], rf_model.estimators_[0].feature_importances_),
            key=lambda x: -x[1],
        )
        print("\n    Top 10 features (type_pair head):")
        for fname, imp in importances[:10]:
            print(f"      {fname:<35} {imp:.4f}")

    # ── XGBoost ───────────────────────────────────────────────────────────
    if models_cfg["xgboost"]["enabled"] and HAS_XGBOOST:
        xgb_model, xgb_metrics = train_xgboost(data, config)
        if xgb_metrics:
            xgb_metrics["model"] = "XGBoost"
            all_results.append(xgb_metrics)
            print_multi_output_results("XGBoost", xgb_metrics)

    # ── Logistic Regression ───────────────────────────────────────────────
    if models_cfg["logistic_regression"]["enabled"]:
        lr_model, lr_metrics = train_logistic_regression(data, config)
        lr_metrics["model"] = "Logistic Regression"
        all_results.append(lr_metrics)
        print_multi_output_results("Logistic Regression", lr_metrics)

    # ── Save results (per-model experiment folders) ────────────────────────
    print("\n[3/4] Saving results...")
    base_results_dir = Path(config["results_dir"])
    date_str = datetime.now().strftime("%Y%m%d")

    summary_results = []
    for r in all_results:
        model_slug = r["model"].lower().replace(" ", "_")
        experiment_name = f"baseline_{model_slug}_{date_str}"
        save_dir = base_results_dir / experiment_name
        save_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Build summary (strip heavy objects)
        summary = {"model": r["model"]}
        _heavy_keys = ("classification_report", "confusion_matrix",
                       "per_class_f1", "per_class_precision", "per_class_recall")
        for task in ["type_pair", "relation_type"]:
            summary[task] = {
                k: v for k, v in r[task].items()
                if k not in _heavy_keys
            }
            # Include per-class dicts separately for readability
            for pc_key in ("per_class_f1", "per_class_precision", "per_class_recall"):
                summary[task][pc_key] = r[task].get(pc_key, {})
        summary["joint_accuracy"] = r["joint_accuracy"]
        summary["threshold_metrics"] = r["threshold_metrics"]
        # CHANGED: include validation metrics
        summary["val_joint_accuracy"] = r.get("val_joint_accuracy", 0.0)
        summary["val_type_pair_accuracy"] = r.get("val_type_pair_accuracy", 0.0)
        summary["val_relation_accuracy"] = r.get("val_relation_accuracy", 0.0)
        # Balanced evaluation views
        for key in ("positive_only", "negative_only", "link_detection", "sample_counts"):
            if key in r:
                summary[key] = r[key]
        summary_results.append(summary)

        # Save results JSON (matches GNN format)
        results_file = save_dir / f"results_{timestamp}.json"
        with open(results_file, "w") as f:
            json.dump({
                "task": "multi_output_link_prediction",
                "model": f"baseline_{model_slug}",
                "timestamp": timestamp,
                "threshold": CONFIDENCE_THRESHOLD,
                "metrics": {
                    "type_pair": summary["type_pair"],
                    "relation_type": summary["relation_type"],
                    "joint_accuracy": summary["joint_accuracy"],
                    "threshold_metrics": summary["threshold_metrics"],
                    # CHANGED: validation metrics for cross-pipeline comparison
                    "val_joint_accuracy": summary["val_joint_accuracy"],
                    "val_type_pair_accuracy": summary["val_type_pair_accuracy"],
                    "val_relation_accuracy": summary["val_relation_accuracy"],
                    # Positive-only metrics — comparable across all pipelines
                    "positive_only": summary.get("positive_only", {}),
                    # Negative-only metrics — link detection capability
                    "negative_only": summary.get("negative_only", {}),
                    # Binary link detection: real vs fake
                    "link_detection": summary.get("link_detection", {}),
                    # Sample counts
                    "sample_counts": summary.get("sample_counts", {}),
                },
                "training_diagnostics": r.get("training_diagnostics", {}),
                "config": {
                    "model_params": config["models"].get(model_slug, {}),
                    "seed": config["seed"],
                    "test_size": config["test_size"],
                    "val_size": config["val_size"],
                },
                "data": {
                    "dataset": str(config["data_path"]),
                    "train_samples": len(data["X_train"]),
                    "val_samples": len(data["X_val"]),
                    "test_samples": len(data["X_test"]),
                    "num_features": len(data["feature_cols"]),
                    "classes": {
                        "type_pair": list(data["le_type_pair"].classes_),
                        "relation_type": list(data["le_relation"].classes_),
                    },
                },
            }, f, indent=2, default=str)

        # Per-task classification reports and confusion matrices
        for task in ["type_pair", "relation_type"]:
            report_path = save_dir / f"{model_slug}_{task}_report.json"
            with open(report_path, "w") as f:
                json.dump(r[task]["classification_report"], f, indent=2, default=str)

            cm_classes = (data["le_type_pair"].classes_ if task == "type_pair"
                          else data["le_relation"].classes_)
            cm_path = save_dir / f"{model_slug}_{task}_confusion_matrix.json"
            with open(cm_path, "w") as f:
                json.dump({
                    "classes": list(cm_classes),
                    "matrix": r[task]["confusion_matrix"],
                }, f, indent=2)

        print(f"  Saved to: {save_dir}/")

    # ── Summary table ─────────────────────────────────────────────────────
    print("\n[4/4] Summary")
    # CHANGED: added Val Joint column for cross-pipeline comparison
    print("=" * 120)
    print(f"{'Model':<20} {'Task':<16} {'Accuracy':<10} {'Macro F1':<10} "
          f"{'W-F1':<10} {'Kappa':<10} {'MCC':<10} {'Joint Acc':<10} {'Val Joint':<10}")
    print("-" * 120)

    for r in sorted(summary_results, key=lambda x: x.get("joint_accuracy", 0), reverse=True):
        model_name = r["model"]
        # type_pair row
        tp = r["type_pair"]
        print(f"{model_name:<20} {'type_pair':<16} {tp['accuracy']:<10.4f} "
              f"{tp['macro_f1']:<10.4f} {tp['weighted_f1']:<10.4f} "
              f"{tp['cohen_kappa']:<10.4f} {tp['mcc']:<10.4f} "
              f"{r['joint_accuracy']:<10.4f} {r.get('val_joint_accuracy', 0.0):<10.4f}")
        # relation_type row
        rel = r["relation_type"]
        print(f"{'':<20} {'relation_type':<16} {rel['accuracy']:<10.4f} "
              f"{rel['macro_f1']:<10.4f} {rel['weighted_f1']:<10.4f} "
              f"{rel['cohen_kappa']:<10.4f} {rel['mcc']:<10.4f}")
        print("-" * 120)

    print("=" * 120)
    return all_results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Baseline multi-output link prediction")
    parser.add_argument("--data-path", type=str, default=None,
                        help="Path to CSV dataset (default: data/ml/multiclass_link_prediction.csv)")
    args = parser.parse_args()

    config = dict(CONFIG)
    if args.data_path:
        config["data_path"] = args.data_path
    train_all_models(config)
    print("\nNext: python deep_learning_train.py")


if __name__ == "__main__":
    main()
