#!/usr/bin/env python3
"""
EDA Precompute — Generate eda_summary.json from local dataset

Reads the local multiclass_link_prediction*.csv and unified graph CSVs,
computes all statistics the EDA dashboard needs, and writes
data/eda/eda_summary.json.

Usage:
    python -m ml.eda.eda_precompute
    python -m ml.eda.eda_precompute --csv data/ml/multiclass_link_prediction_250k.csv
"""

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent   # backend/
_DATA_DIR = _BACKEND_DIR / "data"


def find_dataset_csv(data_dir: Path, explicit_path: str = None) -> Path:
    """Find the dataset CSV — explicit path, or newest multiclass_link_prediction*.csv."""
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"CSV not found: {p}")

    ml_dir = data_dir / "ml"

    # Prefer the full 250k dataset
    preferred = ml_dir / "multiclass_link_prediction.csv"
    if preferred.exists():
        return preferred

    # Fallback to any multiclass CSV (largest first by name)
    candidates = sorted(ml_dir.glob("multiclass_link_prediction*.csv"), reverse=True)
    if candidates:
        return candidates[0]

    # Last resort
    fallback = data_dir / "dataset" / "link_prediction_dataset.csv"
    if fallback.exists():
        return fallback

    raise FileNotFoundError(
        "No dataset CSV found. Run create_multiclass_link_dataset.py first."
    )


def compute_eda_summary(csv_path: Path, data_dir: Path) -> dict:
    """Compute the full EDA summary dict that the dashboard expects."""
    t0 = time.perf_counter()
    print(f"Reading {csv_path.name}...")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"  {len(df):,} rows, {len(df.columns)} columns in {time.perf_counter()-t0:.1f}s")

    # NOTE: EDA reports the dataset AS IT EXISTS ON DISK. No filtering of
    # rare relations or type_pairs is applied here — any training-time
    # exclusions are a property of individual models, not the dataset.

    # ── Identify column groups ───────────────────────────────────────────
    ui_cols = {"src_id", "src_type", "src_value", "dst_id", "dst_type", "dst_value"}
    label_cols = {"type_pair", "relation_type"}
    meta_cols = {"split"}
    feature_cols = sorted(
        c for c in df.columns if c not in ui_cols | label_cols | meta_cols
    )
    numeric_features = [c for c in feature_cols if df[c].dtype in ("float64", "int64", "float32", "int32")]
    categorical_features = [c for c in feature_cols if c not in numeric_features]

    no_edge = "no_edge"
    pos_df = df[df["type_pair"] != no_edge]
    neg_df = df[df["type_pair"] == no_edge]

    # Distinct node count derived from flat CSV endpoints — same canonical
    # graph that the GNN sees (graph dataset), expressed in flat-view terms.
    # Both views are projections of the same underlying knowledge graph.
    if "src_id" in df.columns and "dst_id" in df.columns:
        # Use positive edges only — negative samples are synthetic pairs
        # that do not introduce new nodes.
        flat_num_nodes = int(
            pd.concat([pos_df["src_id"], pos_df["dst_id"]]).nunique()
        )
    else:
        flat_num_nodes = None

    summary = {}

    # ── 1. Dataset overview ──────────────────────────────────────────────
    # EDA reports what's IN THE DATASET (the CSV / cached files), not what
    # models construct at training time.  Two distinct numbers:
    #
    #   num_csv_numeric        — numeric columns physically present in the
    #                             CSV.  This is the EDA-facing headline.
    #   num_runtime_input_dim  — what models construct at training time,
    #                             after near-zero-variance filtering and
    #                             one-hot expansion of src_type / dst_type.
    #                             Exposed for transparency but should not
    #                             be the primary EDA display.
    #
    # The legacy num_features field is kept as an alias for num_csv_numeric
    # for backwards compatibility with older frontends.
    # Detect near-zero-variance numeric columns dynamically so this stays
    # in sync with whatever baseline_train.py actually drops at runtime.
    # baseline_train.py uses VarianceThreshold(threshold=0.0), i.e. drops
    # only columns that are perfectly constant. Mirror that here.
    # NOTE: if you change the threshold in baseline_train.py, change it here too.
    NEAR_ZERO_VAR_THRESHOLD = 0.0
    near_zero_cols = [
        c for c in numeric_features
        if float(df[c].var(ddof=0)) <= NEAR_ZERO_VAR_THRESHOLD
    ]
    NEAR_ZERO_VAR_FILTERED = len(near_zero_cols)

    num_csv_numeric = len(numeric_features)
    num_src_types = int(df["src_type"].nunique()) if "src_type" in df.columns else 0
    num_dst_types = int(df["dst_type"].nunique()) if "dst_type" in df.columns else 0
    num_onehot_dims = num_src_types + num_dst_types
    num_runtime_input_dim = (
        max(num_csv_numeric - NEAR_ZERO_VAR_FILTERED, 0) + num_onehot_dims
    )

    summary["dataset"] = {
        "total_samples": len(df),
        "num_nodes": flat_num_nodes,            # NEW — canonical node count
        # On-disk feature counts (EDA-facing, primary).
        "num_features": num_csv_numeric,        # legacy alias of num_csv_numeric
        "num_csv_columns": len(feature_cols),
        "num_csv_numeric": num_csv_numeric,
        # Runtime input-dim accounting (supplementary disclosure).
        "num_onehot_dims": num_onehot_dims,
        "num_runtime_input_dim": num_runtime_input_dim,
        "near_zero_var_dropped": NEAR_ZERO_VAR_FILTERED,
        "num_edges": len(pos_df),
        "num_no_edges": len(neg_df),
        "num_type_pair_classes": df["type_pair"].nunique(),
        "num_relation_classes": df["relation_type"].nunique(),
        "columns": list(df.columns),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "source_csv": csv_path.name,
    }

    # ── 2. Class distributions ───────────────────────────────────────────
    summary["class_distribution"] = {
        "relation_type": df["relation_type"].value_counts().to_dict(),
        "type_pair": df["type_pair"].value_counts().to_dict(),
    }

    # ── 3. Feature statistics ────────────────────────────────────────────
    feat_stats = {}
    for col in numeric_features:
        s = df[col]
        feat_stats[col] = {
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "median": round(float(s.median()), 4),
            "skew": round(float(s.skew()), 2),
            "zero_pct": round(float((s == 0).mean() * 100), 1),
        }
    summary["feature_stats"] = feat_stats

    # ── 4. Feature importance (|correlation| with relation_type encoded) ─
    if numeric_features:
        rel_encoded = df["relation_type"].astype("category").cat.codes
        importances = {}
        for col in numeric_features:
            try:
                corr = abs(float(df[col].corr(rel_encoded)))
                importances[col] = round(corr, 4)
            except Exception:
                importances[col] = 0.0
        importances = dict(sorted(importances.items(), key=lambda x: -x[1]))
        summary["feature_importance"] = importances

    # ── 5. Feature correlation matrix ────────────────────────────────────
    if numeric_features:
        # Subsample for speed
        sample = df[numeric_features].sample(n=min(50000, len(df)), random_state=42)
        corr_df = sample.corr()
        # Shorten labels
        label_map = {
            "adamic_adar": "AA", "common_neighbours": "CN", "dst_degree": "dst_deg",
            "dst_from_alienvault": "d_AV", "dst_from_malwarebazaar": "d_MB",
            "dst_from_threatfox": "d_TF", "dst_from_urlhaus": "d_UH",
            "dst_has_colon": "d_colon", "dst_has_dot": "d_dot",
            "dst_has_slash": "d_slash", "dst_is_hash": "d_hash",
            "jaccard_index": "JI", "shared_sources": "shared",
            "src_degree": "src_deg", "src_from_alienvault": "s_AV",
            "src_from_malwarebazaar": "s_MB", "src_from_threatfox": "s_TF",
            "src_from_urlhaus": "s_UH", "src_has_colon": "s_colon",
            "src_has_dot": "s_dot", "src_has_slash": "s_slash",
            "src_is_hash": "s_hash", "type_pair_density": "TPD",
            "value_substring": "val_sub",
        }
        short_labels = [label_map.get(c, c) for c in corr_df.columns]
        summary["feature_correlation"] = {
            "features": list(corr_df.columns),
            "labels": short_labels,
            "matrix": [[round(float(v), 2) for v in row] for row in corr_df.values],
        }

    # ── 6. Feature histograms (top 6 by importance) ──────────────────────
    top_features = list((summary.get("feature_importance") or {}).keys())[:6]
    histograms = {}
    for col in top_features:
        try:
            series = df[col].dropna()
            n_unique = series.nunique()
            if n_unique <= 10:
                vc = series.value_counts().sort_index()
                histograms[col] = {
                    "type": "categorical",
                    "labels": [str(round(v, 4)) if isinstance(v, float) else str(v) for v in vc.index],
                    "counts": [int(c) for c in vc.values],
                }
            else:
                counts, bin_edges = np.histogram(series, bins=40)
                histograms[col] = {
                    "type": "continuous",
                    "bins": [round(float(b), 4) for b in bin_edges],
                    "counts": [int(c) for c in counts],
                }
        except Exception:
            pass
    summary["feature_histograms"] = histograms

    # ── 7. Node type distribution (from src_type + dst_type) ─────────────
    # Asymmetry matters: not every node type appears as both a source and
    # a destination.  In the canonical CTI graph we typically see ~14
    # distinct src_type values and ~7 distinct dst_type values.  The
    # baseline/DL models therefore one-hot expand src_type+dst_type to
    # (n_src + n_dst) columns at training time — currently 14 + 7 = 21,
    # not 14*2.  Exposing the breakdown keeps the dashboard consistent
    # with the methodology section of the thesis.
    src_types = df["src_type"].value_counts().to_dict()
    dst_types = df["dst_type"].value_counts().to_dict()
    all_types = set(src_types) | set(dst_types)
    src_only = set(src_types) - set(dst_types)
    dst_only = set(dst_types) - set(src_types)
    both = set(src_types) & set(dst_types)
    node_type_dist = {}
    for t in sorted(all_types):
        node_type_dist[t] = {
            "src": src_types.get(t, 0),
            "dst": dst_types.get(t, 0),
            "total": src_types.get(t, 0) + dst_types.get(t, 0),
        }
    summary["node_type_distribution"] = node_type_dist
    summary["node_type_asymmetry"] = {
        "num_src_types": len(src_types),
        "num_dst_types": len(dst_types),
        "num_total_types": len(all_types),
        "num_src_only": len(src_only),
        "num_dst_only": len(dst_only),
        "num_both": len(both),
        "src_only_types": sorted(src_only),
        "dst_only_types": sorted(dst_only),
        "both_types": sorted(both),
        "onehot_dims_at_training": len(src_types) + len(dst_types),
    }

    # ── 8. Source provenance ─────────────────────────────────────────────
    source_cols = [c for c in numeric_features if c.startswith("src_from_") or c.startswith("dst_from_")]
    if source_cols:
        prov = {}
        for col in source_cols:
            prov[col] = {
                "count": int((df[col] > 0).sum()),
                "pct": round(float((df[col] > 0).mean() * 100), 1),
            }
        summary["source_provenance"] = prov

    # ── 9. Src × Dst type crosstab ───────────────────────────────────────
    ct = pd.crosstab(df["src_type"], df["dst_type"])
    summary["src_dst_crosstab"] = {
        "src_types": list(ct.index),
        "dst_types": list(ct.columns),
        "matrix": ct.values.tolist(),
    }

    # ═══════════════════════════════════════════════════════════════════
    # NEW FIELDS for 3-tab EDA dashboard
    # ═══════════════════════════════════════════════════════════════════

    # ── 10. Splits ───────────────────────────────────────────────────────
    # The CSV tags ALL negatives as "train" (GNN resamples per-split).
    # Baseline/DL redistribute negatives proportionally at training time.
    # Show the effective splits here to match what models actually see.
    if "split" in df.columns and df["split"].isin(["train", "val", "test"]).all():
        neg_mask = df["type_pair"] == no_edge
        pos_df_split = df[~neg_mask]
        n_neg = int(neg_mask.sum())

        pos_split_counts = pos_df_split["split"].value_counts().to_dict()
        total_pos = sum(pos_split_counts.values())

        effective_splits = {}
        for split_name in ["train", "val", "test"]:
            n_pos = pos_split_counts.get(split_name, 0)
            n_neg_split = int(round(n_neg * n_pos / total_pos)) if total_pos else 0
            effective_splits[split_name] = n_pos + n_neg_split

        summary["splits"] = effective_splits
        summary["splits_positive_only"] = pos_split_counts
    elif "split" in df.columns:
        summary["splits"] = df["split"].value_counts().to_dict()

    # ── 11. Split × Class distribution ───────────────────────────────────
    if "split" in df.columns:
        split_class = {}
        for split_name, grp in df.groupby("split"):
            split_class[split_name] = grp["relation_type"].value_counts().to_dict()
        summary["split_class"] = split_class

    # ── 12. Src/Dst type distribution ────────────────────────────────────
    summary["src_types"] = src_types
    summary["dst_types"] = dst_types

    # ── 13. Type pair → relation heatmap ─────────────────────────────────
    # For each type_pair (excl no_edge), which relation(s) it maps to
    tp_rel = pos_df.groupby(["type_pair", "relation_type"]).size().reset_index(name="count")
    heatmap = []
    for tp, grp in tp_rel.groupby("type_pair"):
        row = {"type_pair": tp}
        for _, r in grp.iterrows():
            row[r["relation_type"]] = int(r["count"])
        heatmap.append(row)
    heatmap.sort(key=lambda x: sum(v for k, v in x.items() if k != "type_pair"), reverse=True)
    summary["type_pair_heatmap"] = heatmap

    # ── 14. Per-relation source flag averages ────────────────────────────
    source_flag_cols = [c for c in numeric_features if "from_" in c]
    if source_flag_cols:
        rel_source = []
        for rel, grp in df.groupby("relation_type"):
            row = {"relation": rel}
            for col in source_flag_cols:
                short = col.replace("src_from_", "s_").replace("dst_from_", "d_")
                row[short] = round(float(grp[col].mean()), 3)
            rel_source.append(row)
        rel_source.sort(key=lambda x: x["relation"])
        summary["rel_source_flags"] = rel_source

    # ── 15. Per-relation degree statistics ───────────────────────────────
    degree_stats = []
    for rel, grp in df.groupby("relation_type"):
        row = {
            "relation": rel,
            "count": len(grp),
            "src_median": round(float(grp["src_degree"].median()), 1),
            "src_mean": round(float(grp["src_degree"].mean()), 1),
            "dst_median": round(float(grp["dst_degree"].median()), 1),
            "dst_mean": round(float(grp["dst_degree"].mean()), 1),
        }
        degree_stats.append(row)
    degree_stats.sort(key=lambda x: x["relation"])
    summary["degree_stats"] = degree_stats

    # ── 16. Boolean fingerprints per relation ────────────────────────────
    bool_cols = [c for c in numeric_features if "has_" in c or "is_hash" in c]
    if bool_cols:
        bool_fp = []
        for rel, grp in df.groupby("relation_type"):
            row = {"relation": rel}
            for col in bool_cols:
                short = col.replace("src_has_", "s_").replace("dst_has_", "d_").replace("src_is_", "s_").replace("dst_is_", "d_")
                row[short] = round(float(grp[col].mean()), 3)
            bool_fp.append(row)
        bool_fp.sort(key=lambda x: x["relation"])
        summary["bool_fingerprints"] = bool_fp

    # ── 17. Source provenance grouped (for bar chart) ────────────────────
    # Per-feed counts in the flat CSV.  The frontend bar chart uses the
    # distinct-node counts; row counts are kept for back-compat and other views.
    feeds = ["alienvault", "malwarebazaar", "threatfox", "urlhaus"]
    src_prov_grouped = []
    is_pos = (df["relation_type"] != "no_edge") if "relation_type" in df.columns \
             else pd.Series(True, index=df.index)
    for feed in feeds:
        src_col = f"src_from_{feed}"
        dst_col = f"dst_from_{feed}"
        s = (df[src_col] > 0) if src_col in df.columns else pd.Series(False, index=df.index)
        d = (df[dst_col] > 0) if dst_col in df.columns else pd.Series(False, index=df.index)
        # Distinct endpoint nodes in the flat CSV tagged with this feed.
        # Restricted to positive edges — negative samples are synthetic pairs
        # that do not introduce new nodes.
        s_pos = s & is_pos
        d_pos = d & is_pos
        s_ids_pos = df.loc[s_pos, "src_id"] if "src_id" in df.columns else pd.Series(dtype=object)
        d_ids_pos = df.loc[d_pos, "dst_id"] if "dst_id" in df.columns else pd.Series(dtype=object)
        src_nodes_distinct = int(s_ids_pos.nunique())
        dst_nodes_distinct = int(d_ids_pos.nunique())
        flat_nodes = int(pd.concat([s_ids_pos, d_ids_pos]).nunique())
        src_prov_grouped.append({
            "source": feed,
            # Distinct src/dst NODES tagged with this feed (positive edges only).
            # These are the values the bar chart should display.
            "src_nodes_distinct": src_nodes_distinct,
            "dst_nodes_distinct": dst_nodes_distinct,
            # Raw per-endpoint ROW counts (includes negative samples; do NOT plot
            # as "nodes" — high-degree nodes get counted once per row).
            "src_node": int(s.sum()),
            "dst_node": int(d.sum()),
            # Row-level OR: rows where the feed appears at either endpoint.
            "rows_either":     int((s | d).sum()),
            # Same, restricted to positive edges (comparable to Graph Edges).
            "rows_either_pos": int(((s | d) & is_pos).sum()),
            # Rows where the feed appears at BOTH endpoints.
            "rows_both":       int((s & d).sum()),
            # Union of distinct src+dst nodes for this feed (positive edges).
            "flat_nodes":      flat_nodes,
        })
    summary["source_provenance_grouped"] = src_prov_grouped

    # ── 18. PCA projection (2D) ──────────────────────────────────────────
    try:
        from sklearn.decomposition import PCA as SkPCA
        has_sklearn = True
    except ImportError:
        has_sklearn = False

    topo_features = [c for c in numeric_features
                     if c not in {"src_degree", "dst_degree"}
                     and not c.startswith("src_from_") and not c.startswith("dst_from_")
                     and "has_" not in c and "is_hash" not in c]
    # Use all numeric features for PCA
    pca_features = numeric_features

    if pca_features:
        # Sample 50 per class
        samples = []
        for rel in df["relation_type"].unique():
            grp = df[df["relation_type"] == rel]
            n = min(50, len(grp))
            samples.append(grp.sample(n=n, random_state=42))
        pca_df = pd.concat(samples)
        X = pca_df[pca_features].fillna(0).values
        # Standardize
        mu = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1
        X_std = (X - mu) / std

        if has_sklearn:
            pca_model = SkPCA(n_components=2, random_state=42)
            coords = pca_model.fit_transform(X_std)
            pca_variance = [round(float(v) * 100, 1) for v in pca_model.explained_variance_ratio_]
        else:
            # Power iteration fallback
            np.random.seed(42)
            cov = np.cov(X_std, rowvar=False)
            components = []
            for _ in range(2):
                v = np.random.randn(cov.shape[0])
                for _ in range(100):
                    v = cov @ v
                    v = v / np.linalg.norm(v)
                components.append(v)
                cov = cov - np.outer(v, v) * (v @ cov @ v)
            W = np.column_stack(components)
            coords = X_std @ W
            pca_variance = None

        # Deduplicate
        seen = set()
        pca_points = []
        for i, (x, y) in enumerate(coords):
            rx, ry = round(float(x), 2), round(float(np.clip(y, -4.5, 4.5)), 2)
            key = (rx, ry, pca_df.iloc[i]["relation_type"])
            if key not in seen:
                seen.add(key)
                pca_points.append({"x": rx, "y": ry, "relation": pca_df.iloc[i]["relation_type"]})
        summary["pca"] = pca_points
        if pca_variance:
            summary["pca_variance"] = pca_variance

    # ── 19. Graph data from gnn_graph_n*.pt ───────────────────────────
    graph = _compute_graph_stats_from_pt(data_dir / "ml")
    if graph:
        summary["graph"] = graph

    # ── 19b. Data pipeline file structure ────────────────────────────────
    summary["data_pipeline"] = _build_data_pipeline_block(
        data_dir / "unified", csv_path, df, ml_dir=data_dir / "ml"
    )

    # ── 20. Model metrics (from experiments/) ────────────────────────────
    model_metrics = _collect_model_metrics(data_dir / "experiments")
    if model_metrics:
        summary["model_metrics"] = model_metrics

    elapsed = time.perf_counter() - t0
    summary["compute_seconds"] = round(elapsed, 2)
    print(f"  EDA computed in {elapsed:.1f}s")
    return summary


def _pt_manifest_from_data(data: dict, pt_path: Path) -> dict:
    """Build a tensor-manifest dict from already-loaded .pt data."""
    tensors = []
    if isinstance(data, dict):
        for key, val in data.items():
            entry = {"name": str(key)}
            if hasattr(val, "shape") and hasattr(val, "dtype"):
                entry["kind"] = "tensor"
                try:
                    entry["shape"] = [int(d) for d in val.shape]
                except Exception:
                    entry["shape"] = list(val.shape)
                entry["dtype"] = str(val.dtype)
            elif isinstance(val, dict):
                entry["kind"] = "dict"
                entry["length"] = len(val)
            elif isinstance(val, (list, tuple)):
                entry["kind"] = type(val).__name__
                entry["length"] = len(val)
            elif isinstance(val, (int, float, bool, str)):
                entry["kind"] = "scalar"
                entry["value"] = val
            else:
                entry["kind"] = type(val).__name__
            tensors.append(entry)

    manifest = {
        "name": pt_path.name,
        "size_bytes": pt_path.stat().st_size,
        "tensors": tensors,
    }
    if isinstance(data, dict):
        if "num_nodes" in data:
            try:
                manifest["num_nodes"] = int(data["num_nodes"])
            except Exception:
                pass
        edge_idx = data.get("edge_index")
        if edge_idx is not None and hasattr(edge_idx, "shape"):
            try:
                manifest["num_edges"] = int(edge_idx.shape[1])
            except Exception:
                pass
    return manifest


def _inspect_gnn_pt(ml_dir: Path) -> dict | None:
    """Convenience: load .pt and return its manifest. Used when subsample
    filtering of CSVs isn't needed (no longer the primary path)."""
    try:
        import torch
    except ImportError:
        print("  Warning: torch not available — skipping .pt manifest")
        return None
    pt_path = _find_gnn_graph_pt(ml_dir)
    if not pt_path:
        return None
    try:
        print(f"  Inspecting {pt_path.name} for tensor manifest...")
        data = torch.load(pt_path, weights_only=False)
        if isinstance(data, dict):
            data.pop("_meta", None)
    except Exception as e:
        print(f"  Warning: could not inspect {pt_path.name}: {e}")
        return None
    return _pt_manifest_from_data(data, pt_path)


def _build_data_pipeline_block(unified_dir: Path, csv_path: Path, df: pd.DataFrame, ml_dir: Path | None = None) -> dict:
    """
    Describe the on-disk data pipeline used by the dashboard's
    'Data Pipeline — File Structure' card.

    The unified CSVs on disk hold the FULL graph, but ML experiments use
    a subsample (the .pt cache).  To keep the dashboard self-consistent
    with everything else (which reports subsample numbers), each unified
    CSV is stream-filtered against the subsample's node_to_idx so the
    primary 'rows' count reflects only the subsample portion.  The full
    on-disk total is preserved as ``total_rows`` for context.

    Returns
    -------
    dict
        ``graph_files``  — list of {name, rows, total_rows, columns,
                                    exists, size_bytes, ...}
        ``flat_file``    — {name, rows, columns} for the loaded ML CSV
        ``gnn_pt_file``  — {name, size_bytes, tensors[], num_nodes,
                            num_edges, full_num_nodes, is_subsample,
                            subsample_pct}
        ``unified_dir``  — absolute path string (debug aid)
    """
    # ── 1. Load the .pt once (used both for the manifest and for CSV
    #      subsample filtering).
    pt_data = None
    pt_path = None
    if ml_dir is not None:
        try:
            import torch
            pt_path = _find_gnn_graph_pt(ml_dir)
            if pt_path:
                print(f"  Inspecting {pt_path.name} for tensor manifest...")
                pt_data = torch.load(pt_path, weights_only=False)
                if isinstance(pt_data, dict):
                    pt_data.pop("_meta", None)
        except Exception as e:
            print(f"  Warning: could not load .pt for pipeline block: {e}")
            pt_data = None

    subsample_ids: set = set()
    if isinstance(pt_data, dict):
        n2i = pt_data.get("node_to_idx") or {}
        if isinstance(n2i, dict):
            subsample_ids = set(n2i.keys())

    # ── 2. Scan unified CSVs, optionally filtering rows to the subsample.
    def _scan_csv(path: Path) -> dict:
        out = {"name": path.name, "rows": 0, "total_rows": 0, "columns": [],
               "exists": True, "size_bytes": 0,
               "subsample_filtered": bool(subsample_ids)}
        try:
            out["size_bytes"] = path.stat().st_size
            with path.open("r", encoding="utf-8", errors="replace") as f:
                header = f.readline().rstrip("\r\n")
                cols = [c.strip() for c in header.split(",") if c.strip()]
                out["columns"] = cols

                # Identify node-id columns to filter on:
                #   * single id col:  "id" / "node_id" / "src_id"-only
                #   * edge pair:      "src" + "dst"  or  "src_id" + "dst_id"
                id_idxs: list[int] = []
                lc = [c.lower() for c in cols]
                for cand in ("id", "node_id"):
                    if cand in lc:
                        id_idxs = [lc.index(cand)]
                        break
                if not id_idxs:
                    if "src" in lc and "dst" in lc:
                        id_idxs = [lc.index("src"), lc.index("dst")]
                    elif "src_id" in lc and "dst_id" in lc:
                        id_idxs = [lc.index("src_id"), lc.index("dst_id")]

                if subsample_ids and id_idxs:
                    import csv as _csv
                    reader = _csv.reader(f)
                    total = 0
                    sub = 0
                    for row in reader:
                        total += 1
                        if all(i < len(row) for i in id_idxs) and \
                           all(row[i] in subsample_ids for i in id_idxs):
                            sub += 1
                    out["total_rows"] = total
                    out["rows"] = sub
                else:
                    total = sum(1 for _ in f)
                    out["total_rows"] = total
                    out["rows"] = total
                    out["subsample_filtered"] = False
        except Exception as e:
            print(f"  Warning: could not scan {path.name}: {e}")
        return out

    print(f"  Scanning unified CSVs in {unified_dir}"
          + (" (filtering to subsample)..." if subsample_ids else "..."))
    graph_files = (
        [_scan_csv(p) for p in sorted(unified_dir.glob("*.csv"))]
        if unified_dir.exists() else []
    )

    flat_file = {
        "name": csv_path.name,
        "rows": int(len(df)),
        "columns": list(df.columns),
    }

    block = {
        "unified_dir": str(unified_dir),
        "graph_files": graph_files,
        "flat_file": flat_file,
    }

    # ── 3. Build the .pt manifest from the already-loaded data.
    if pt_data is not None and pt_path is not None:
        gnn_pt = _pt_manifest_from_data(pt_data, pt_path)

        def _csv_total(name: str) -> int:
            row = next((g for g in graph_files if g["name"] == name), None)
            return int(row["total_rows"]) if row else 0

        full_n = _csv_total("nodes.csv")
        full_e = _csv_total("edges.csv")
        sub_n  = int(gnn_pt.get("num_nodes") or 0)
        sub_e  = int(gnn_pt.get("num_edges") or 0)

        if full_n > 0 and sub_n > 0:
            gnn_pt["full_num_nodes"] = full_n
            gnn_pt["is_subsample"]   = sub_n < full_n
            gnn_pt["subsample_pct"]  = round(100.0 * sub_n / full_n, 2)
        if full_e > 0 and sub_e > 0:
            gnn_pt["full_num_edges"] = full_e

        block["gnn_pt_file"] = gnn_pt

    return block


def _find_gnn_graph_pt(ml_dir: Path) -> Path | None:
    """Find the gnn_graph_n*.pt with the largest node count."""
    import re
    candidates = list(ml_dir.glob("gnn_graph_n*.pt"))
    if not candidates:
        return None

    def _n(p: Path) -> int:
        m = re.search(r"_n(\d+)\.pt$", p.name)
        return int(m.group(1)) if m else 0

    candidates.sort(key=_n, reverse=True)
    return candidates[0]


def _compute_graph_stats_from_pt(ml_dir: Path) -> dict:
    """Compute graph statistics from gnn_graph_n*.pt + unified edges.csv.

    Picks the gnn_graph_n*.pt file with the largest node count if multiple exist.
    """
    pt_path = _find_gnn_graph_pt(ml_dir)
    if pt_path is None:
        print(f"  Warning: no gnn_graph_n*.pt found in {ml_dir} — skipping graph stats")
        return {}

    try:
        import torch
    except ImportError:
        print("  Warning: torch not available — skipping graph stats from .pt")
        return {}

    print(f"  Loading {pt_path.name} for graph stats...")
    data = torch.load(pt_path, weights_only=False)
    data.pop("_meta", None)

    num_nodes = int(data["num_nodes"])
    edge_index = data["edge_index"]           # [2, E]
    edge_type = data["edge_type"]             # [E]
    node_type_indices = data["node_type_indices"]  # [N]
    relations = data["relations"]             # list[str]
    node_types = data["node_types"]           # list[str]
    idx_to_rel = data.get("idx_to_rel", {i: r for i, r in enumerate(relations)})
    idx_to_node_type = data.get("idx_to_node_type", {i: t for i, t in enumerate(node_types)})

    num_edges = edge_index.shape[1]
    x = data.get("x")

    # ── Feature breakdown (data-driven) ────────────────────────────────
    # The stored x tensor is composed of [type_onehot | source_flags | value_pattern]
    # by data.py.  At training time, add_degree_features appends 2 log-degree
    # columns (log_in_degree, log_out_degree) from training edges only.
    # Compute each block size from the data so the dashboard stays accurate
    # if the pipeline ever changes.
    _NUM_DEGREE_FEATURES = 2
    _NUM_VALUE_PATTERN_FEATURES = 5  # from build_value_pattern_features: length, is_hash, has_dot, has_colon, has_slash

    num_type_dims = len(node_types)

    # Source dims: count distinct CTI sources present in the graph
    _node_sources = data.get("node_sources", {})
    _all_src_names = set()
    for _srcs in _node_sources.values():
        _all_src_names.update(_srcs)
    num_source_dims = len(_all_src_names) if _all_src_names else 0

    # Value-pattern dims: remainder of stored x after type + source blocks
    stored_dim = int(x.shape[1]) if x is not None and x.ndim == 2 else 0
    num_value_dims = max(0, stored_dim - num_type_dims - num_source_dims)

    # Sanity: if the remainder doesn't match expected 5, trust the tensor
    if num_value_dims != _NUM_VALUE_PATTERN_FEATURES and stored_dim > 0:
        print(f"  WARNING: value-pattern dims = {num_value_dims} "
              f"(expected {_NUM_VALUE_PATTERN_FEATURES}); using tensor remainder")

    # Node feature dimensionality.
    # EDA reports the ON-DISK / cached dim (what's actually in gnn_graph_n*.pt).
    # The runtime input_dim seen by the model is reported separately as
    # an additive disclosure, not as the headline number, since the
    # +2 log-degree features are computed at training time from the
    # training-edge subset only (leakage prevention).
    node_feat_dim_cached = stored_dim
    node_feat_dim_runtime = stored_dim + _NUM_DEGREE_FEATURES if stored_dim > 0 else 0

    feature_breakdown = []
    if stored_dim > 0:
        feature_breakdown = [
            {"name": "type one-hot", "dims": num_type_dims},
            {"name": "source flags", "dims": num_source_dims},
            {"name": "value-pattern", "dims": num_value_dims},
        ]

    g = {
        "is_sample": False,
        "source": pt_path.name,
        "counts": {
            "nodes": num_nodes,
            "edges": num_edges,
            # Both views describe the same underlying graph; expose the
            # cross-view metrics on the graph block so dashboards can
            # show consistent headline cards.  Negatives are sampled 1:1
            # by the GNN training loop, so total samples = 2 * edges.
            "negative_samples": num_edges,
            "total_samples": num_edges * 2,
            # EDA-facing: on-disk cached node feature dim (what's in the .pt).
            "node_features": node_feat_dim_cached,
            # Runtime-facing: additive disclosure for users who want the
            # full model input_dim including the +2 log-degree features
            # added during training.  Frontend should NOT display this as
            # the primary number, but may use it as a tooltip / footnote.
            "node_features_runtime": node_feat_dim_runtime,
            "runtime_degree_features": _NUM_DEGREE_FEATURES,
            "feature_breakdown": feature_breakdown,
        },
    }

    # Node type distribution
    nt_counts = node_type_indices.bincount(minlength=len(node_types))
    g["node_types"] = [
        {"name": idx_to_node_type[i], "count": int(nt_counts[i])}
        for i in range(len(node_types))
        if int(nt_counts[i]) > 0
    ]
    g["node_types"].sort(key=lambda x: -x["count"])

    # Edge relation distribution
    rel_counts = edge_type.bincount(minlength=len(relations))
    g["edge_relations"] = [
        {"name": idx_to_rel[i], "count": int(rel_counts[i])}
        for i in range(len(relations))
        if int(rel_counts[i]) > 0
    ]
    g["edge_relations"].sort(key=lambda x: -x["count"])

    # Node source distribution.
    # Preferred path: read node_sources.csv and filter to the .pt subsample.
    # This is the ground truth (per-node provenance).  The node_sources DICT
    # stored inside the .pt is derived from edge provenance at build time and
    # misses ~70% of nodes, so we only use it as a last-resort fallback.
    node_sources = data.get("node_sources")
    node_to_idx = data.get("node_to_idx") or {}
    unified_dir = ml_dir.parent / "unified"
    node_sources_csv = unified_dir / "node_sources.csv"

    src_counter = None
    multi_src = 0
    # Per-node → set of sources, for edge-level OR computation below.
    node_src_sets = None
    if node_sources_csv.exists() and node_to_idx:
        print(f"  Reading {node_sources_csv.name} for node source stats...")
        try:
            from collections import Counter, defaultdict
            ns_df = pd.read_csv(node_sources_csv, usecols=["node_id", "source"])
            ns_df = ns_df[ns_df["node_id"].isin(node_to_idx)]
            ns_df["source"] = ns_df["source"].astype(str).str.lower()
            # src_counter counts nodes per source (multi-source nodes counted once per source).
            src_counter = Counter(ns_df["source"].value_counts().to_dict())
            # Multi-source nodes: how many distinct feeds each node belongs to.
            per_node = ns_df.groupby("node_id")["source"].nunique()
            multi_src = int((per_node > 1).sum())
            tagged = int(per_node.index.nunique())
            print(f"    Tagged: {tagged:,}/{num_nodes:,} nodes "
                  f"({tagged / num_nodes * 100:.1f}%); {multi_src:,} multi-source")
            # Build idx → set-of-sources dict for edge OR lookups.
            node_src_sets = defaultdict(set)
            for nid, src in zip(ns_df["node_id"].values, ns_df["source"].values):
                idx = node_to_idx.get(nid)
                if idx is not None:
                    node_src_sets[idx].add(src)
        except Exception as e:
            print(f"    Warning: could not read node_sources.csv: {e}")
            src_counter = None

    # Fallback: use the (under-counted) dict from the .pt
    if src_counter is None and node_sources and isinstance(node_sources, dict):
        print(f"  [WARN] Falling back to node_sources dict from .pt "
              f"(under-counts — expect ~30% coverage)")
        from collections import Counter
        src_counter = Counter()
        for sources in node_sources.values():
            for s in sources:
                src_counter[s] += 1
        multi_src = sum(1 for s in node_sources.values() if len(s) > 1)
        node_src_sets = node_sources  # already idx → set

    if src_counter is not None:
        g["node_source_dist"] = [
            {"name": k, "count": v}
            for k, v in src_counter.most_common()
        ]
        g["multi_source_nodes"] = multi_src
        g["multi_source_pct"] = round(multi_src / num_nodes * 100, 1) if num_nodes > 0 else 0
        g["cti_sources"] = len(src_counter)

    # Edge source distribution by NODE provenance (OR semantic).
    # For each feed: count edges where src OR dst has that feed in its
    # node_sources set.  This is the quantity the flat CSV's
    # (src_from_feed | dst_from_feed) flags measure, so it lets the dashboard
    # compare graph edges against positive flat rows apples-to-apples.
    if node_src_sets is not None and src_counter is not None:
        from collections import Counter as _Counter
        or_counter = _Counter()
        src_arr = edge_index[0].tolist()
        dst_arr = edge_index[1].tolist()
        feeds_seen = list(src_counter.keys())
        for s, d in zip(src_arr, dst_arr):
            union = node_src_sets.get(s, set()) | node_src_sets.get(d, set())
            for feed in union:
                or_counter[feed] += 1
        g["edge_source_dist_by_node_prov"] = [
            {"name": k, "count": v}
            for k, v in or_counter.most_common()
        ]

    # Edge source distribution
    edge_source_labels = data.get("edge_source_labels")
    if edge_source_labels and len(edge_source_labels) > 0:
        # Ground truth per-edge source from the .pt
        from collections import Counter
        print(f"  Using edge_source_labels ({len(edge_source_labels):,} edges)")
        edge_src_counter = Counter(edge_source_labels)
        g["edge_source_dist"] = [
            {"name": k, "count": v}
            for k, v in edge_src_counter.most_common()
        ]
        # Edge relations by source
        et_arr = edge_type.tolist()
        edge_rel_src = defaultdict(Counter)
        for src_label, et in zip(edge_source_labels, et_arr):
            edge_rel_src[idx_to_rel[et]][src_label] += 1
        g["edge_rel_by_source"] = [
            {"relation": rel, **counts}
            for rel, counts in sorted(edge_rel_src.items())
        ]
    else:
        # Fallback: read unified edges.csv or derive from node_sources
        unified_dir = ml_dir.parent / "unified"
        edges_csv = unified_dir / "edges.csv"
        if edges_csv.exists():
            print(f"  Reading {edges_csv.name} for edge source stats...")
            try:
                edges_df = pd.read_csv(edges_csv, usecols=["source", "relation"], low_memory=False)
                if "source" in edges_df.columns:
                    g["edge_source_dist"] = [
                        {"name": k, "count": int(v)}
                        for k, v in edges_df["source"].value_counts().items()
                    ]
                    if "relation" in edges_df.columns:
                        ct = pd.crosstab(edges_df["relation"], edges_df["source"])
                        g["edge_rel_by_source"] = [
                            {"relation": rel, **{src: int(ct.loc[rel, src]) for src in ct.columns}}
                            for rel in ct.index
                        ]
            except Exception as e:
                print(f"  Warning: could not read edges.csv: {e}")
        elif node_sources and isinstance(node_sources, dict):
            print(f"  Deriving edge source stats from node_sources (fallback)...")
            from collections import Counter
            edge_src_counter = Counter()
            edge_rel_src = defaultdict(Counter)
            src_arr = edge_index[0].tolist()
            dst_arr = edge_index[1].tolist()
            et_arr = edge_type.tolist()
            for s, d, et in zip(src_arr, dst_arr, et_arr):
                s_srcs = node_sources.get(s, set())
                d_srcs = node_sources.get(d, set())
                shared = s_srcs & d_srcs
                feeds = shared if shared else (s_srcs | d_srcs)
                rel_name = idx_to_rel[et]
                for feed in feeds:
                    edge_src_counter[feed] += 1
                    edge_rel_src[rel_name][feed] += 1
            g["edge_source_dist"] = [
                {"name": k, "count": v}
                for k, v in edge_src_counter.most_common()
            ]
            g["edge_rel_by_source"] = [
                {"relation": rel, **counts}
                for rel, counts in sorted(edge_rel_src.items())
            ]
        else:
            print(f"  Warning: no edge source data available")

    # Degree distribution (undirected: in-degree + out-degree)
    src_nodes = edge_index[0]
    dst_nodes = edge_index[1]
    degree = torch.zeros(num_nodes, dtype=torch.long)
    degree.scatter_add_(0, src_nodes, torch.ones(num_edges, dtype=torch.long))
    degree.scatter_add_(0, dst_nodes, torch.ones(num_edges, dtype=torch.long))
    deg_counts = degree.bincount()
    nonzero = deg_counts.nonzero(as_tuple=True)[0]

    # Scalar degree stats — exposed so the frontend doesn't re-derive from a
    # truncated histogram. avg_degree equals 2E/N (matches the stat-card).
    g["counts"]["max_degree"] = int(degree.max()) if num_nodes > 0 else 0
    g["counts"]["avg_degree"] = round(float(degree.float().mean()), 4) if num_nodes > 0 else 0.0
    g["counts"]["isolated_nodes"] = int((degree == 0).sum())

    # Top-30 degree bins by count, across the FULL degree range.
    # (Previous [:50] sliced the 50 smallest degree *values* before sorting,
    # so max_degree in the histogram was capped around ~50.)
    all_pairs = [(int(d), int(deg_counts[d])) for d in nonzero.tolist()]
    all_pairs.sort(key=lambda x: -x[1])
    g["degree_dist"] = [{"degree": d, "count": c} for d, c in all_pairs[:30]]

    # Top edge paths (src_type → relation → dst_type)
    src_types = node_type_indices[edge_index[0]]
    dst_types = node_type_indices[edge_index[1]]
    # Build path tuples efficiently via hashing
    path_hash = src_types.long() * (len(relations) * len(node_types)) + \
                edge_type.long() * len(node_types) + dst_types.long()
    unique_hashes, counts = path_hash.unique(return_counts=True)
    top_idx = counts.argsort(descending=True)[:20]
    top_paths = []
    for idx in top_idx:
        h = int(unique_hashes[idx])
        st = h // (len(relations) * len(node_types))
        remainder = h % (len(relations) * len(node_types))
        rel = remainder // len(node_types)
        dt = remainder % len(node_types)
        top_paths.append({
            "src": idx_to_node_type[st], "rel": idx_to_rel[rel],
            "dst": idx_to_node_type[dt], "count": int(counts[idx]),
        })
    g["top_edge_paths"] = top_paths

    # GNN edge splits from gnn_splits.pt
    splits_path = ml_dir / "gnn_splits.pt"
    if splits_path.exists():
        try:
            splits_data = torch.load(splits_path, weights_only=False)
            gnn_splits = {}
            for split_name in ["train", "val", "test"]:
                ei_key = f"{split_name}_ei"
                neg_key = f"{split_name}_neg_ei"
                pos = int(splits_data[ei_key].shape[1]) if ei_key in splits_data else 0
                neg = int(splits_data[neg_key].shape[1]) if neg_key in splits_data else 0
                gnn_splits[split_name] = {"pos": pos, "neg": neg, "total": pos + neg}

            # Expose label-space sizes and the set of node types that actually
            # survive MIN_RELATION_SAMPLES + MIN_TYPE_PAIR_SAMPLES filters.
            # This is what the models are trained on and what the Flat tab
            # reports, so the Graph tab can match instead of showing the raw
            # .pt vocabulary (which includes isolated / filtered types).
            lm = splits_data.get("label_mappings", {}) or {}
            gnn_splits["num_type_pairs"] = int(lm.get("num_type_pairs", 0))
            gnn_splits["num_relations"] = int(lm.get("num_relations", 0))
            idx_to_tp = lm.get("idx_to_type_pair", {}) or {}
            tp_names = list(idx_to_tp.values()) if isinstance(idx_to_tp, dict) else []
            kept_types = set()
            for tp in tp_names:
                if not isinstance(tp, str) or tp == "no_edge":
                    continue
                if "\u2192" in tp:           # → separator
                    s, d = tp.split("\u2192", 1)
                    kept_types.add(s.strip())
                    kept_types.add(d.strip())
            gnn_splits["node_types_on_kept_edges"] = sorted(kept_types)

            # Edge feature dimensionality (7 link-prediction features)
            efn = splits_data.get("edge_feature_names")
            if efn:
                gnn_splits["num_edge_features"] = len(efn)
                gnn_splits["edge_feature_names"] = list(efn)

            g["splits"] = gnn_splits
            print(f"  GNN splits: train={gnn_splits['train']['pos']:,}+{gnn_splits['train']['neg']:,} "
                  f"val={gnn_splits['val']['pos']:,}+{gnn_splits['val']['neg']:,} "
                  f"test={gnn_splits['test']['pos']:,}+{gnn_splits['test']['neg']:,} "
                  f"| tp_classes={gnn_splits['num_type_pairs']} "
                  f"rel_classes={gnn_splits['num_relations']} "
                  f"types_on_kept_edges={len(gnn_splits['node_types_on_kept_edges'])}")
        except Exception as e:
            print(f"  Warning: could not read gnn_splits.pt: {e}")

    print(f"  Graph stats: {num_nodes:,} nodes, {num_edges:,} edges, "
          f"{len(node_types)} types, {len(relations)} relations")
    return g


def _collect_model_metrics(experiments_dir: Path) -> list:
    """Scan experiments/ and collect the latest results for each model."""
    if not experiments_dir.exists():
        return []

    best_per_model = {}

    for run_dir in sorted(experiments_dir.iterdir()):
        if not run_dir.is_dir():
            continue

        result_files = sorted(run_dir.glob("results_*.json"), reverse=True)
        for rf in result_files:
            try:
                with open(rf) as f:
                    data = json.load(f)
                break
            except Exception:
                continue
        else:
            continue

        dirname = run_dir.name.lower()
        raw_model = data.get("model", "")
        model_type = ""
        for mt in ["rgcn", "graphsage", "gat", "xgboost", "random_forest",
                    "logistic_regression", "mlp", "cnn", "lstm"]:
            if mt in (raw_model.lower() if raw_model else dirname):
                model_type = mt
                break

        is_fed = dirname.startswith("federated_")
        strategy = data.get("strategy", "")
        if is_fed:
            strat = {"fedavg": "FedAvg", "fedprox": "FedProx"}.get(
                strategy.lower(), strategy or "FedAvg")
            model_key = f"federated_{model_type}_{strat}"
            display = f"Fed {_model_display(model_type)} ({strat})"
        elif dirname.startswith("baseline_"):
            model_key = f"baseline_{model_type}"
            display = _model_display(model_type)
        elif dirname.startswith("dl_"):
            model_key = f"dl_{model_type}"
            display = _model_display(model_type)
        else:
            model_key = f"gnn_{model_type}"
            display = _model_display(model_type)

        test_m = data.get("test_metrics") or data.get("metrics") or {}
        rt = test_m.get("relation_type", {})
        tp = test_m.get("type_pair", {})

        entry = {
            "name": display,
            "key": model_key,
            "accuracy": _pct(rt.get("accuracy")),
            "macro_f1": _pct(rt.get("macro_f1")),
            "weighted_f1": _pct(rt.get("weighted_f1")),
            "cohen_kappa": _pct(rt.get("cohen_kappa")),
            "mcc": _pct(rt.get("mcc")),
            "precision": _pct(rt.get("weighted_precision") or rt.get("precision")),
            "recall": _pct(rt.get("weighted_recall") or rt.get("recall")),
            "auc": _pct(rt.get("roc_auc")),
            "tp_accuracy": _pct(tp.get("accuracy")),
            "joint_acc": _pct(test_m.get("joint_accuracy")),
            "val_joint_acc": _pct(test_m.get("val_joint_accuracy") or test_m.get("val_best_joint_accuracy")),
            "run": run_dir.name,
            "result_file": rf.name,
        }

        best_per_model[model_key] = entry

    return list(best_per_model.values())


def _model_display(mt: str) -> str:
    return {"rgcn": "R-GCN", "gat": "GAT", "graphsage": "GraphSAGE",
            "xgboost": "XGBoost", "random_forest": "Random Forest",
            "logistic_regression": "Logistic Regression",
            "mlp": "MLP", "cnn": "CNN", "lstm": "LSTM"}.get(mt, mt)


def _pct(v):
    if v is None:
        return None
    try:
        fv = float(v)
        if np.isnan(fv) or np.isinf(fv):
            return None
        return round(fv * 100, 1) if fv <= 1.0 else round(fv, 1)
    except (TypeError, ValueError):
        return None


def _sanitize(obj):
    """Recursively replace NaN/Inf with None so JSON is valid."""
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    return obj


def main():
    parser = argparse.ArgumentParser(description="Generate EDA summary JSON")
    parser.add_argument("--csv", default=None, help="Explicit path to dataset CSV")
    parser.add_argument("--data-dir", default=None, help="Data directory (default: backend/data)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    data_dir = Path(args.data_dir) if args.data_dir else _DATA_DIR
    csv_path = find_dataset_csv(data_dir, args.csv)

    print("=" * 60)
    print("EDA PRECOMPUTE")
    print("=" * 60)
    print(f"  CSV:      {csv_path}")
    print(f"  Data dir: {data_dir}")
    print()

    summary = _sanitize(compute_eda_summary(csv_path, data_dir))

    out_dir = data_dir / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "eda_summary.json"

    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str, allow_nan=False)

    size_kb = out_path.stat().st_size / 1024
    print(f"\n  Written: {out_path} ({size_kb:.0f} KB)")
    print(f"  Dataset: {summary['dataset']['total_samples']:,} samples, "
          f"{summary['dataset']['num_csv_numeric']} numeric features in CSV "
          f"(runtime input dim: {summary['dataset']['num_runtime_input_dim']} "
          f"after +{summary['dataset']['num_onehot_dims']} one-hot)")
    if summary.get("model_metrics"):
        print(f"  Models:  {len(summary['model_metrics'])} model results collected")
        for m in summary["model_metrics"]:
            acc = m.get('accuracy')
            acc_str = f"{acc:.1f}" if acc is not None else "—"
            print(f"    {m['name']:30s} acc={acc_str:>6}  ← {m.get('run', '?')}/{m.get('result_file', '?')}")
    if summary.get("graph"):
        gc = summary["graph"]["counts"]
        print(f"  Graph:   {gc['nodes']} nodes, {gc['edges']} edges"
              f" {'(sample)' if summary['graph'].get('is_sample') else '(full)'}")
    if summary.get("pca"):
        print(f"  PCA:     {len(summary['pca'])} projected points")
    print()


if __name__ == "__main__":
    main()
