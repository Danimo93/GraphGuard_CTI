"""
GNN Data Loading, Feature Building, and Preprocessing

Extracted from train.py for readability. Contains:
- load_data: Load unified graph CSVs (nodes, edges, kv, sources)
- build_features: Build node feature matrix + edge tensors
- build_label_mappings: Create type_pair/relation_type label vocabularies
- get_edge_labels / get_negative_labels: Assign labels to edge tensors
- split_edges: Train/val/test edge split
- add_degree_features: Append in/out degree to node features
- precompute_negatives / precompute_training_data: One-time preprocessing
- compute_class_weights: Log-inverse frequency weighting

V2 notes (May 2026):
- Primary code path: train.py calls precompute_training_data, which calls
  load_precomputed_splits, which loads gnn_splits.pt produced by
  create_gnn_dataset.py.  In this path, `max_nodes` is informational
  only — it refers to the connected node count the pipeline produced,
  not a target.  The strict equality check on `max_nodes` has therefore
  been softened to a compatibility warning.
- Fallback code path: when gnn_splits.pt is missing, build_features still
  runs the legacy stratified-by-type node subsampling.  This path is
  retained so ad-hoc runs don't crash, but it produces the OLD-style
  dataset (isolated nodes retained) and should not be used for thesis
  experiments.  build_features() now accepts skip_filters=True so
  callers that have already applied the min-relation / min-type-pair
  filters do not re-apply them.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import negative_sampling

from ml.models.shared import build_value_pattern_features, stratified_subsample_nodes
from cti_pipeline.unification.debiased_negative_sampling import (
    build_negative_sampling_structures,
    sample_negatives_debiased,
)

# Filter ultra-rare relations and type_pairs for training stability.
# Must match across flat CSV (baseline/DL) and GNN pipelines.
# At 100: drops MENTIONS (22), ATTRIBUTED_TO (52), plus GNN-only
# ASSOCIATED_WITH_URL (11), IN_ASN (4), LOCATED_IN (4).
# Keeps 8 well-represented relations (6K+ edges each).
MIN_RELATION_SAMPLES = 100
MIN_TYPE_PAIR_SAMPLES = 100


# =============================================================================
# Label Mappings
# =============================================================================

def build_label_mappings(edges_df: pd.DataFrame, nodes_df: pd.DataFrame) -> Dict:
    """
    Build mappings for type_pair and relation_type labels.
    Uses vectorized pandas ops (fast even with 2M+ edges).

    Also builds the deterministic tp_to_rel lookup used by
    apply_vocabulary_consistency: for each type_pair index, the unique
    relation index it maps to (CTI vocabulary property). Defaults to
    no_edge for type_pairs not seen in training.
    """
    node_type_map = dict(zip(nodes_df["node_id"], nodes_df["node_type"]))

    src_types = edges_df["src_id"].map(node_type_map).fillna("unknown")
    dst_types = edges_df["dst_id"].map(node_type_map).fillna("unknown")
    type_pair_series = src_types.astype(str) + "\u2192" + dst_types.astype(str)

    type_pairs = sorted(set(type_pair_series.unique().tolist()) | {"no_edge"})

    relation_types = sorted(edges_df["relation"].unique().tolist())
    if "no_edge" not in relation_types:
        relation_types.append("no_edge")
    relation_types = sorted(relation_types)

    type_pair_to_idx = {tp: i for i, tp in enumerate(type_pairs)}
    relation_to_idx = {r: i for i, r in enumerate(relation_types)}
    no_edge_rel_idx = relation_to_idx.get("no_edge", 0)

    # Deterministic tp → rel lookup (positives only; negatives have rel=no_edge)
    tp_to_rel = [no_edge_rel_idx] * len(type_pairs)
    rel_series = edges_df["relation"].astype(str)
    for tp, rel in zip(type_pair_series, rel_series):
        tp_idx = type_pair_to_idx.get(tp)
        rel_idx = relation_to_idx.get(rel)
        if tp_idx is not None and rel_idx is not None:
            tp_to_rel[tp_idx] = rel_idx  # deterministic: same value every time

    return {
        "type_pair_to_idx": type_pair_to_idx,
        "idx_to_type_pair": {i: tp for i, tp in enumerate(type_pairs)},
        "relation_to_idx": relation_to_idx,
        "idx_to_relation": {i: r for i, r in enumerate(relation_types)},
        "num_type_pairs": len(type_pairs),
        "num_relations": len(relation_types),
        "tp_to_rel": tp_to_rel,
    }


def get_edge_labels(
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    edge_types: torch.Tensor,
    node_type_indices: torch.Tensor,
    idx_to_node_type: Dict[int, str],
    idx_to_rel: Dict[int, str],
    label_mappings: Dict,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Get type_pair and relation_type labels for edges (vectorized)."""
    type_pair_to_idx = label_mappings["type_pair_to_idx"]
    relation_to_idx = label_mappings["relation_to_idx"]
    no_edge_tp_idx = type_pair_to_idx["no_edge"]

    src_type_ids = node_type_indices[src_indices].numpy()
    dst_type_ids = node_type_indices[dst_indices].numpy()
    rel_ids = edge_types.numpy()

    type_pair_labels = np.empty(len(src_indices), dtype=np.int64)
    relation_labels = np.empty(len(src_indices), dtype=np.int64)

    for i in range(len(src_indices)):
        src_type = idx_to_node_type[int(src_type_ids[i])]
        dst_type = idx_to_node_type[int(dst_type_ids[i])]
        tp = f"{src_type}\u2192{dst_type}"
        type_pair_labels[i] = type_pair_to_idx.get(tp, no_edge_tp_idx)
        relation_labels[i] = relation_to_idx.get(idx_to_rel[int(rel_ids[i])], 0)

    return torch.from_numpy(type_pair_labels), torch.from_numpy(relation_labels)


def get_negative_labels(
    num_negatives: int,
    neg_src_indices: torch.Tensor,
    neg_dst_indices: torch.Tensor,
    node_type_indices: torch.Tensor,
    idx_to_node_type: Dict[int, str],
    label_mappings: Dict,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Get type_pair and relation_type labels for negative samples (vectorized)."""
    type_pair_to_idx = label_mappings["type_pair_to_idx"]
    no_edge_rel_idx = label_mappings["relation_to_idx"]["no_edge"]
    no_edge_tp_idx = type_pair_to_idx["no_edge"]

    src_type_ids = node_type_indices[neg_src_indices].numpy()
    dst_type_ids = node_type_indices[neg_dst_indices].numpy()

    type_pair_labels = np.empty(num_negatives, dtype=np.int64)
    for i in range(num_negatives):
        src_type = idx_to_node_type[int(src_type_ids[i])]
        dst_type = idx_to_node_type[int(dst_type_ids[i])]
        tp = f"{src_type}\u2192{dst_type}"
        type_pair_labels[i] = type_pair_to_idx.get(tp, no_edge_tp_idx)

    return (
        torch.from_numpy(type_pair_labels),
        torch.full((num_negatives,), no_edge_rel_idx, dtype=torch.long),
    )


# =============================================================================
# Data Loading
# =============================================================================

def load_data(data_dir: Path, max_nodes: int = 0, seed: int = 42,
              use_kv: bool = False, use_sources: bool = True):
    """Load unified graph data (nodes, edges, kv, sources CSVs).

    Parameters
    ----------
    data_dir    : directory containing the unified CSVs
    max_nodes   : if > 0, subsample to this many nodes (local-dev mode)
    seed        : random seed for subsampling
    use_kv      : if False (default), skip reading node_kv.csv entirely —
                  saves reading the 666 MB file when KV features are disabled.
    use_sources : if False, skip reading node_sources.csv (939 MB) —
                  useful in local-dev mode when max_nodes > 0 and the 4
                  source-flag features are less important than startup speed.

    If max_nodes > 0, subsample nodes FIRST using only node_id+node_type
    (skipping the heavy 'value' column), then read other CSVs in chunks
    with .copy() to prevent pandas views from pinning parent DataFrames.

    Without this, loading 2.6M nodes + 7.6M edges + 6.6M KV pairs
    consumes 30-60 GB before subsampling even begins.
    """
    import gc
    print("[1/6] Loading data...")

    nodes_file  = data_dir / "nodes.csv"
    edges_file  = data_dir / "edges.csv"
    kv_file     = data_dir / "node_kv.csv"
    sources_file = data_dir / "node_sources.csv"

    if not nodes_file.exists():
        raise FileNotFoundError(f"nodes.csv not found in {data_dir}")

    if not use_kv:
        print("  node_kv.csv: skipped (use_kv=False)")
    if not use_sources:
        print("  node_sources.csv: skipped (use_sources=False) — source-flag features will be zeros")

    # ── Early subsample path (local dev) ─────────────────────────────
    if max_nodes > 0:
        # Phase 1: Read ONLY node_id + node_type (skip 'value' column
        #          which holds long hashes and doubles memory)
        light_df = pd.read_csv(nodes_file, usecols=["node_id", "node_type"])
        print(f"  Nodes (full): {len(light_df):,}")

        if len(light_df) > max_nodes:
            light_df = stratified_subsample_nodes(light_df, max_nodes, seed).copy()

        node_set = frozenset(light_df["node_id"])
        del light_df; gc.collect()
        print(f"  Kept {len(node_set):,} nodes — filtering CSVs in chunks...")

        # Phase 2: Re-read nodes.csv in chunks, only keeping selected rows
        n_chunks = []
        for chunk in pd.read_csv(nodes_file, chunksize=200_000):
            kept = chunk[chunk["node_id"].isin(node_set)].copy()
            if len(kept):
                n_chunks.append(kept)
            del chunk, kept; gc.collect()
        nodes_df = pd.concat(n_chunks, ignore_index=True)
        del n_chunks; gc.collect()

        # Phase 3: Read edges in chunks — .copy() prevents views from
        #          pinning the parent chunk DataFrame in memory
        edge_chunks = []
        for chunk in pd.read_csv(edges_file, chunksize=500_000, low_memory=False):
            mask = chunk["src_id"].isin(node_set) & chunk["dst_id"].isin(node_set)
            kept = chunk.loc[mask].copy()
            if len(kept):
                edge_chunks.append(kept)
            del chunk, mask, kept; gc.collect()
        edges_df = pd.concat(edge_chunks, ignore_index=True) if edge_chunks else pd.DataFrame()
        del edge_chunks; gc.collect()

        # Phase 4: Read KV in chunks (only if use_kv=True)
        kv_df = None
        if use_kv and kv_file.exists():
            kv_chunks = []
            for chunk in pd.read_csv(kv_file, chunksize=500_000):
                kept = chunk[chunk["node_id"].isin(node_set)].copy()
                if len(kept):
                    kv_chunks.append(kept)
                del chunk, kept; gc.collect()
            kv_df = pd.concat(kv_chunks, ignore_index=True) if kv_chunks else pd.DataFrame()
            del kv_chunks; gc.collect()

        # Phase 5: Read sources in chunks (only if use_sources=True)
        sources_df = None
        if use_sources and sources_file.exists():
            src_chunks = []
            for chunk in pd.read_csv(sources_file, chunksize=500_000):
                kept = chunk[chunk["node_id"].isin(node_set)].copy()
                if len(kept):
                    src_chunks.append(kept)
                del chunk, kept; gc.collect()
            sources_df = pd.concat(src_chunks, ignore_index=True) if src_chunks else pd.DataFrame()
            del src_chunks; gc.collect()

        del node_set; gc.collect()
    else:
        # Full load (HPC / production) — chunked to avoid peak spike
        print("  Full graph load (HPC mode)...")
        nodes_df = pd.read_csv(nodes_file)
        print(f"  Nodes (full): {len(nodes_df):,}")
        edges_df = pd.read_csv(edges_file, low_memory=False)
        kv_df = pd.read_csv(kv_file) if (use_kv and kv_file.exists()) else None
        sources_df = pd.read_csv(sources_file) if (use_sources and sources_file.exists()) else None

    print(f"  Nodes: {len(nodes_df):,}")
    print(f"  Edges: {len(edges_df):,}")
    if kv_df is not None:
        print(f"  KV pairs: {len(kv_df):,}")
    if sources_df is not None:
        print(f"  Node sources: {len(sources_df):,}")

    return nodes_df, edges_df, kv_df, sources_df


# =============================================================================
# Feature Building
# =============================================================================

def build_features(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    kv_df: Optional[pd.DataFrame],
    sources_df: Optional[pd.DataFrame],
    max_nodes: int = 0,
    seed: int = 42,
    use_kv_features: bool = False,
    use_value_features: bool = True,
    skip_filters: bool = False,
) -> Dict:
    """Build node features and edge tensors from unified graph CSVs.

    Parameters
    ----------
    max_nodes : int, default 0
        If > 0, apply legacy node-first stratified subsampling (the fallback
        path used when gnn_splits.pt is unavailable).  Set to 0 when the
        caller has already subsampled upstream (e.g. create_gnn_dataset.py V2
        edge-first subsampling).
    skip_filters : bool, default False
        When True, assume the caller has already filtered out edges from
        micro-relations and micro-type-pairs (min-sample thresholds).  The
        MIN_RELATION_SAMPLES / MIN_TYPE_PAIR_SAMPLES filters are then
        bypassed — useful when called from create_gnn_dataset.py V2, which
        applies the filters itself on the full pre-subsample graph.  The
        legacy fallback path keeps skip_filters=False so it still works
        standalone.
    """
    print("[2/6] Building features...")

    # Subsample nodes if needed
    if max_nodes > 0 and len(nodes_df) > max_nodes:
        print(f"  Subsampling to {max_nodes:,} nodes...")
        nodes_df = stratified_subsample_nodes(nodes_df, max_nodes, seed).copy()

    # Create node ID mapping
    node_ids = nodes_df["node_id"].tolist()
    node_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}
    num_nodes = len(node_ids)

    # Node types
    node_types = sorted(nodes_df["node_type"].unique().tolist())
    type_to_idx = {t: i for i, t in enumerate(node_types)}
    idx_to_node_type = {i: t for t, i in type_to_idx.items()}

    node_type_indices = torch.tensor(
        [type_to_idx[t] for t in nodes_df["node_type"]], dtype=torch.long
    )

    # KV-based features (optional)
    kv_features = None
    if use_kv_features and kv_df is not None:
        kv_df_filtered = kv_df[kv_df["node_id"].isin(node_to_idx)]
        kv_keys = sorted(kv_df_filtered["key"].unique().tolist())
        if kv_keys:
            kv_matrix = np.zeros((num_nodes, len(kv_keys)), dtype=np.float32)
            for _, row in kv_df_filtered.iterrows():
                node_idx = node_to_idx.get(row["node_id"])
                if node_idx is not None:
                    kv_matrix[node_idx, kv_keys.index(row["key"])] = 1.0
            kv_features = torch.tensor(kv_matrix)
            print(f"  KV features: {len(kv_keys)} keys")
    elif not use_kv_features:
        print(f"  KV features: disabled (use --kv-features to enable)")

    # Source flags (vectorized)
    source_features = None
    all_sources = ['malwarebazaar', 'threatfox', 'urlhaus', 'alienvault']
    if sources_df is not None:
        sources_df_filtered = sources_df[sources_df["node_id"].isin(node_to_idx)]
        source_matrix = np.zeros((num_nodes, len(all_sources)), dtype=np.float32)
        source_to_col = {s: i for i, s in enumerate(all_sources)}
        node_idx_arr = sources_df_filtered["node_id"].map(node_to_idx)
        source_col_arr = sources_df_filtered["source"].str.lower().map(source_to_col)
        valid_mask = node_idx_arr.notna() & source_col_arr.notna()
        source_matrix[
            node_idx_arr[valid_mask].astype(int).values,
            source_col_arr[valid_mask].astype(int).values,
        ] = 1.0
        source_features = torch.tensor(source_matrix)
        print(f"  Source features: {len(all_sources)} sources")

    # Value-pattern features (is_hash, has_dot, etc.)
    value_features = None
    if use_value_features:
        value_features = build_value_pattern_features(nodes_df, node_to_idx, num_nodes)
        print(f"  Value-pattern features: 5 dims")

    # Node-type one-hot features — gives the GNN the same type information
    # that Baseline/DL receives via src_type/dst_type one-hot encoding.
    # Without this, the GNN must infer node types purely from structure,
    # which is why type_pair accuracy was ~85% vs 91% for Baseline.
    num_node_types = len(node_types)
    type_onehot = torch.zeros(num_nodes, num_node_types, dtype=torch.float32)
    type_onehot[torch.arange(num_nodes), node_type_indices] = 1.0
    print(f"  Node-type one-hot features: {num_node_types} dims")

    # Combine features
    feature_list = [f for f in [type_onehot, kv_features, source_features, value_features] if f is not None]
    if not feature_list:
        print(f"  WARNING: No features, using constant features")
        feature_list.append(torch.ones(num_nodes, 1))
    x = torch.cat(feature_list, dim=1)
    print(f"  Node features: {x.shape}")

    # Filter edges to subsampled nodes
    valid_edges = edges_df[
        edges_df["src_id"].isin(node_to_idx) & edges_df["dst_id"].isin(node_to_idx)
    ].copy()

    # Filter ultra-rare relations and type-pairs (min-sample thresholds).
    # Skipped when the caller (e.g. create_gnn_dataset.py V2) has already
    # applied the filters upstream.
    if not skip_filters:
        # Filter ultra-rare relations (< MIN_RELATION_SAMPLES edges)
        _rel_counts = valid_edges["relation"].value_counts()
        _micro_rels = _rel_counts[_rel_counts < MIN_RELATION_SAMPLES].index.tolist()
        if _micro_rels:
            _before_rel = len(valid_edges)
            valid_edges = valid_edges[~valid_edges["relation"].isin(_micro_rels)]
            print(f"  Filtered {_before_rel - len(valid_edges):,} edges from "
                  f"{len(_micro_rels)} micro relations (< {MIN_RELATION_SAMPLES}): {_micro_rels}")

        # Filter ultra-rare type-pairs (< MIN_TYPE_PAIR_SAMPLES edges)
        _node_type_map = dict(zip(nodes_df["node_id"], nodes_df["node_type"]))
        _src_t = valid_edges["src_id"].map(_node_type_map).fillna("unknown")
        _dst_t = valid_edges["dst_id"].map(_node_type_map).fillna("unknown")
        _tp_series = _src_t + "\u2192" + _dst_t
        _tp_counts = _tp_series.value_counts()
        _micro_tps = _tp_counts[_tp_counts < MIN_TYPE_PAIR_SAMPLES].index.tolist()
        if _micro_tps:
            _before_tp = len(valid_edges)
            valid_edges = valid_edges[~_tp_series.isin(_micro_tps)]
            print(f"  Filtered {_before_tp - len(valid_edges):,} edges from "
                  f"{len(_micro_tps)} micro type-pairs (< {MIN_TYPE_PAIR_SAMPLES}): {_micro_tps}")
    else:
        print(f"  Skipping micro-relation / micro-type-pair filters "
              f"(skip_filters=True — caller applied filters upstream)")

    # Relation mapping
    relations = sorted(valid_edges["relation"].unique().tolist())
    rel_to_idx = {r: i for i, r in enumerate(relations)}
    idx_to_rel = {v: k for k, v in rel_to_idx.items()}
    print(f"  Relations: {len(relations)} ({', '.join(relations[:5])}{'...' if len(relations) > 5 else ''})")

    # Edge tensors
    src_indices = torch.tensor([node_to_idx[s] for s in valid_edges["src_id"]], dtype=torch.long)
    dst_indices = torch.tensor([node_to_idx[d] for d in valid_edges["dst_id"]], dtype=torch.long)
    edge_types = torch.tensor([rel_to_idx[r] for r in valid_edges["relation"]], dtype=torch.long)
    edge_index = torch.stack([src_indices, dst_indices], dim=0)
    print(f"  Total edges: {edge_index.shape[1]:,}")

    # Node sources for debiased negative sampling
    node_sources = {i: set() for i in range(num_nodes)}
    if "source" in valid_edges.columns:
        src_idx_arr = valid_edges["src_id"].map(node_to_idx)
        dst_idx_arr = valid_edges["dst_id"].map(node_to_idx)
        source_arr = valid_edges["source"].fillna("unknown")
        for idx, source in zip(src_idx_arr, source_arr):
            if idx is not None:
                node_sources[idx].add(source)
        for idx, source in zip(dst_idx_arr, source_arr):
            if idx is not None:
                node_sources[idx].add(source)
        print(f"  Node sources captured for debiased sampling")
    else:
        print(f"  [WARN] No 'source' column in edges, source constraint disabled")

    # Label mappings
    label_mappings = build_label_mappings(valid_edges, nodes_df)
    print(f"  Type pairs: {label_mappings['num_type_pairs']} classes")
    print(f"  Relation types: {label_mappings['num_relations']} classes")

    # Build a compact value-lookup dict for node search (replaces storing the
    # full nodes_df DataFrame in the cache).  Maps lowercased value string to a
    # list of (node_idx, node_type_lower) tuples so _find_node() can do fast
    # lookups without keeping the raw DataFrame in memory.
    value_lookup: Dict[str, list] = {}
    if "value" in nodes_df.columns:
        for nid, val, ntype in zip(
            nodes_df["node_id"], nodes_df["value"], nodes_df["node_type"]
        ):
            idx = node_to_idx.get(nid)
            if idx is None:
                continue
            key = str(val).lower() if val is not None else ""
            if key not in value_lookup:
                value_lookup[key] = []
            value_lookup[key].append((idx, ntype.lower()))
    print(f"  Value lookup: {len(value_lookup):,} unique values indexed")

    # Per-edge source labels (for EDA provenance stats)
    edge_source_labels = list(valid_edges["source"].fillna("unknown")) if "source" in valid_edges.columns else []

    # Free the DataFrames NOW — before returning — so they are not kept alive
    # inside the cached features dict.  All tensors and derived structures have
    # already been built above; the raw DataFrames are no longer needed.
    import gc as _gc
    del valid_edges, nodes_df
    _gc.collect()

    return {
        "x": x, "edge_index": edge_index, "edge_type": edge_types,
        "num_nodes": num_nodes, "num_relations": len(relations),
        "relations": relations, "rel_to_idx": rel_to_idx, "idx_to_rel": idx_to_rel,
        "node_types": node_types, "type_to_idx": type_to_idx,
        "idx_to_node_type": idx_to_node_type,
        "node_to_idx": node_to_idx, "idx_to_node": {v: k for k, v in node_to_idx.items()},
        "node_type_indices": node_type_indices, "node_sources": node_sources,
        "edge_source_labels": edge_source_labels,
        "value_lookup": value_lookup,
        "label_mappings": label_mappings,
    }


# =============================================================================
# Degree Features & Edge Splitting
# =============================================================================

def add_degree_features(x: torch.Tensor, train_edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Add log in/out degree features computed from TRAINING edges only."""
    num_edges = train_edge_index.shape[1]
    in_degree = torch.zeros(num_nodes)
    out_degree = torch.zeros(num_nodes)
    in_degree.scatter_add_(0, train_edge_index[1], torch.ones(num_edges))
    out_degree.scatter_add_(0, train_edge_index[0], torch.ones(num_edges))

    x_aug = torch.cat([x, torch.log1p(in_degree).unsqueeze(1), torch.log1p(out_degree).unsqueeze(1)], dim=1)
    print(f"  Added degree features: 2 (log_in_degree, log_out_degree)")
    print(f"  New feature dim: {x_aug.shape[1]}")
    return x_aug


def split_edges(edge_index, edge_type, val_ratio=0.1, test_ratio=0.1, seed=42) -> Dict:
    """Split edges into train/val/test sets (80/10/10 by default)."""
    print("[3/6] Splitting edges...")
    torch.manual_seed(seed)
    np.random.seed(seed)

    num_edges = edge_index.shape[1]
    perm = torch.randperm(num_edges)
    num_val = int(num_edges * val_ratio)
    num_test = int(num_edges * test_ratio)
    num_train = num_edges - num_val - num_test

    print(f"  Train: {num_train:,}  Val: {num_val:,}  Test: {num_test:,}")
    return {
        "train": {"edge_index": edge_index[:, perm[:num_train]], "edge_type": edge_type[perm[:num_train]]},
        "val":   {"edge_index": edge_index[:, perm[num_train:num_train+num_val]], "edge_type": edge_type[perm[num_train:num_train+num_val]]},
        "test":  {"edge_index": edge_index[:, perm[num_train+num_val:]], "edge_type": edge_type[perm[num_train+num_val:]]},
    }


# =============================================================================
# Negative Sampling & Precomputation (with disk caching)
# =============================================================================

_CACHE_DIR = Path(__file__).resolve().parent.parent.parent.parent / "data" / "ml"


def _graph_cache_path(max_nodes: int) -> Path:
    tag = f"n{max_nodes}" if max_nodes else "full"
    return _CACHE_DIR / f"gnn_graph_{tag}.pt"


def save_graph_cache(data: Dict, max_nodes: int, seed: int) -> None:
    """Save the full graph data dict (minus DataFrames) for fast reload."""
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = {k: v for k, v in data.items() if k not in ("nodes_df", "edges_df")}
    cache["_meta"] = {"max_nodes": max_nodes, "seed": seed}
    path = _graph_cache_path(max_nodes)
    torch.save(cache, path)
    print(f"  Saved graph cache → {path.name}")


def load_graph_cache(max_nodes: int, seed: int) -> Optional[Dict]:
    """Load cached graph data. Returns None if missing or stale."""
    path = _graph_cache_path(max_nodes)
    if not path.exists():
        return None

    print(f"  Loading cached graph data: {path.name}...")
    cached = torch.load(path, weights_only=False)
    meta = cached.pop("_meta", {})
    if meta.get("max_nodes") != max_nodes or meta.get("seed") != seed:
        print(f"  Cache mismatch (max_nodes or seed), will rebuild from CSVs.")
        return None

    print(f"  Graph cache loaded: {cached['num_nodes']:,} nodes, "
          f"{cached['edge_index'].shape[1]:,} edges")
    return cached


def load_precomputed_splits(data: Dict, config) -> Optional[Dict]:
    """
    Try to load pre-computed GNN dataset (from create_gnn_dataset.py).

    Returns a dict matching precompute_training_data output, or None if
    the pre-computed file doesn't exist or is stale.
    """
    cache_file = _CACHE_DIR / "gnn_splits.pt"
    if not cache_file.exists():
        return None

    print(f"  Loading pre-computed GNN dataset: {cache_file.name}...")
    cached = torch.load(cache_file, weights_only=False)

    # Validate: same seed and compatible node count
    if cached.get("seed") != config.seed:
        print(f"  Cache seed mismatch ({cached.get('seed')} vs {config.seed}), recomputing...")
        return None

    cached_max = cached.get("max_nodes", 0)
    config_max = getattr(config, "max_nodes", 0)
    if cached_max != config_max:
        # V2 semantics: `max_nodes` in gnn_splits.pt reflects the CONNECTED
        # node count produced by edge-first subsampling, not a target the
        # user specified.  So a mismatch against the training CLI's
        # --max-nodes is expected when using create_gnn_dataset.py V2.
        # We log a warning and trust the cache, rather than silently
        # rebuilding with different semantics.
        print(f"  [NOTE] max_nodes differs between cache and CLI config "
              f"({cached_max} cached vs {config_max} requested). "
              f"Trusting cache (V2 semantics: cached value = connected node "
              f"count after edge-first subsampling, not a user target).")

    # Validate neg_ratio: if the .pt file was built with a different neg_ratio
    # than what training expects, the negative counts won't match.
    cached_neg_ratio = cached.get("neg_ratio", 1)
    config_neg_ratio = getattr(config, "neg_ratio", 1)
    if cached_neg_ratio != config_neg_ratio:
        print(f"  Cache neg_ratio mismatch ({cached_neg_ratio} vs {config_neg_ratio}).")
        print(f"  Delete gnn_splits.pt and re-run: create_gnn_dataset.py --neg-ratio {config_neg_ratio}")
        return None

    # Sanity-check: edge indices must be within bounds of the current feature matrix.
    train_ei = cached["train_ei"]
    max_node_idx = int(train_ei.max().item())
    if max_node_idx >= data["num_nodes"]:
        print(f"  ERROR: gnn_splits.pt references node index {max_node_idx} but")
        print(f"  current graph only has {data['num_nodes']} nodes.")
        print(f"  Delete data/ml/gnn_splits.pt and re-run create_gnn_dataset.py.")
        return None

    # Build degree features from training edges
    x = add_degree_features(data["x"], train_ei, data["num_nodes"])

    result = {"x": x}
    for name in ["train", "val", "test"]:
        result[f"{name}_ei"] = cached[f"{name}_ei"]
        result[f"{name}_et"] = cached[f"{name}_et"]
        result[f"{name}_neg_ei"] = cached[f"{name}_neg_ei"]
        result[f"{name}_pos_tp"] = cached[f"{name}_pos_tp"]
        result[f"{name}_pos_rel"] = cached[f"{name}_pos_rel"]
        result[f"{name}_neg_tp"] = cached[f"{name}_neg_tp"]
        result[f"{name}_neg_rel"] = cached[f"{name}_neg_rel"]
        # Edge features: load when present.
        # create_gnn_dataset.py computes these from TRAIN EDGES ONLY (no leakage).
        # These give the predictor the same structural signals (Jaccard, Adamic-Adar,
        # shared_sources, log_degree_product) that flat CSV models use, without
        # the full-graph leakage that caused the session-8 regression.
        if f"{name}_pos_ef" in cached:
            result[f"{name}_pos_ef"] = cached[f"{name}_pos_ef"]
            result[f"{name}_neg_ef"] = cached[f"{name}_neg_ef"]

    # Update label mappings if the pre-computed file has them
    if "label_mappings" in cached:
        data["label_mappings"] = cached["label_mappings"]

    num_train = result["train_ei"].shape[1]
    num_val = result["val_ei"].shape[1]
    num_test = result["test_ei"].shape[1]
    print(f"  Loaded: {num_train:,} train + {num_val:,} val + {num_test:,} test edges")
    print(f"  Negatives pre-computed (no sampling during training)")
    has_ef = "train_pos_ef" in result
    if has_ef:
        ef_source = "train-only (no leakage)" if cached.get("edge_features_from_train_only") else "full-graph (leakage!)"
        n_ef = result["train_pos_ef"].shape[1]
        print(f"  Edge features: {n_ef} dims [{ef_source}]")
    else:
        print(f"  Edge features: none")

    return result


def _neg_cache_path(num_edges: int, seed: int, neg_ratio: int, debiased: bool) -> Path:
    """Build cache filename encoding the sampling parameters."""
    tag = "debiased" if debiased else "random"
    return _CACHE_DIR / f"neg_cache_{tag}_e{num_edges}_s{seed}_r{neg_ratio}.pt"


def precompute_negatives(train_ei, train_et, val_ei, val_et, test_ei, test_et,
                         num_nodes, sampling_structures, neg_ratio=1, seed=42, verbose=True):
    """Pre-compute negative samples ONCE for all splits (cached to disk)."""
    import time

    total_edges = train_ei.shape[1] + val_ei.shape[1] + test_ei.shape[1]
    debiased = sampling_structures is not None
    cache_file = _neg_cache_path(total_edges, seed, neg_ratio, debiased)

    # Try loading from cache
    if cache_file.exists():
        if verbose:
            print(f"  Loading cached negatives from {cache_file.name}...")
        cached = torch.load(cache_file, weights_only=True)
        # Validate cache matches current data
        if cached.get("total_edges") == total_edges and cached.get("seed") == seed:
            result = {}
            for name in ["train", "val", "test"]:
                result[name] = {
                    "neg_edge_index": cached[f"{name}_neg_ei"],
                    "neg_edge_type": cached[f"{name}_neg_et"],
                }
                if verbose:
                    print(f"    {name}: {result[name]['neg_edge_index'].shape[1]:,} negatives (cached)")
            return result
        if verbose:
            print(f"  Cache stale (edges changed), recomputing...")

    if verbose:
        print("  Pre-computing negative samples (this runs once, then cached)...")

    t0 = time.perf_counter()
    result = {}
    for name, pos_ei, pos_et in [("train", train_ei, train_et), ("val", val_ei, val_et), ("test", test_ei, test_et)]:
        if sampling_structures is not None:
            neg_ei, neg_et = sample_negatives_debiased(pos_ei, pos_et, sampling_structures, neg_ratio, seed)
        else:
            num_neg = pos_ei.shape[1] * neg_ratio
            neg_ei = negative_sampling(edge_index=pos_ei, num_nodes=num_nodes, num_neg_samples=num_neg)
            neg_et = torch.randint(0, pos_et.max().item() + 1, (neg_ei.shape[1],), dtype=torch.long)
        result[name] = {"neg_edge_index": neg_ei, "neg_edge_type": neg_et}
        if verbose:
            print(f"    {name}: {neg_ei.shape[1]:,} negatives")

    elapsed = time.perf_counter() - t0
    if verbose:
        print(f"  Negative sampling took {elapsed:.1f}s")

    # Save to disk cache
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_data = {"total_edges": total_edges, "seed": seed, "neg_ratio": neg_ratio}
    for name in ["train", "val", "test"]:
        cache_data[f"{name}_neg_ei"] = result[name]["neg_edge_index"]
        cache_data[f"{name}_neg_et"] = result[name]["neg_edge_type"]
    torch.save(cache_data, cache_file)
    if verbose:
        print(f"  Cached negatives to {cache_file.name}")

    return result


def precompute_training_data(data: Dict, config) -> Dict:
    """
    Precompute splits, negatives, and labels ONCE.
    Reused across grid search trials and training runs.

    Tries to load pre-computed gnn_splits.pt first (from create_gnn_dataset.py),
    falls back to computing from scratch if not available.
    """
    print("\n[PRECOMPUTE] Preparing training data...")

    # Try loading pre-computed dataset (from cti_pipeline Stage 5)
    precomputed = load_precomputed_splits(data, config)
    if precomputed is not None:
        print("[PRECOMPUTE] Loaded from pre-computed gnn_splits.pt!\n")
        return precomputed

    # Fall back to computing from scratch
    print("  No pre-computed dataset found, computing from scratch...")
    print("  (Run: python cti_pipeline/run_pipeline.py --gnn-dataset to pre-compute)")

    lm = data["label_mappings"]
    itn = data["idx_to_node_type"]
    itr = data["idx_to_rel"]

    splits = split_edges(data["edge_index"], data["edge_type"],
                         config.val_ratio, config.test_ratio, config.seed)

    x = add_degree_features(data["x"], splits["train"]["edge_index"], data["num_nodes"])

    # Debiased sampling structures
    sampling_structures = None
    if config.use_debiased:
        print("  Building debiased sampling structures...")
        sampling_structures = build_negative_sampling_structures(
            data["edge_index"], data["edge_type"], data["node_type_indices"], data["node_sources"])

    neg = precompute_negatives(
        splits["train"]["edge_index"], splits["train"]["edge_type"],
        splits["val"]["edge_index"], splits["val"]["edge_type"],
        splits["test"]["edge_index"], splits["test"]["edge_type"],
        data["num_nodes"], sampling_structures, config.neg_ratio, config.seed)

    # Labels for positive edges
    print("  Computing edge labels...")
    result = {"x": x}
    for split_name in ["train", "val", "test"]:
        ei = splits[split_name]["edge_index"]
        et = splits[split_name]["edge_type"]
        pos_tp, pos_rel = get_edge_labels(ei[0], ei[1], et, data["node_type_indices"], itn, itr, lm)
        neg_ei = neg[split_name]["neg_edge_index"]
        neg_tp, neg_rel = get_negative_labels(neg_ei.shape[1], neg_ei[0], neg_ei[1], data["node_type_indices"], itn, lm)

        result[f"{split_name}_ei"] = ei
        result[f"{split_name}_et"] = et
        result[f"{split_name}_neg_ei"] = neg_ei
        result[f"{split_name}_pos_tp"] = pos_tp
        result[f"{split_name}_pos_rel"] = pos_rel
        result[f"{split_name}_neg_tp"] = neg_tp
        result[f"{split_name}_neg_rel"] = neg_rel

    print("[PRECOMPUTE] Done!\n")
    return result


# =============================================================================
# Class Weighting
# =============================================================================

def compute_class_weights(
    labels: torch.Tensor,
    num_classes: int,
    weight_cap: float = 5.0,   # kept for API compatibility but log-inverse rarely needs it
    weight_floor: float = 0.0,
) -> torch.Tensor:
    """
    Log-inverse frequency class weights.

    Standard inverse-frequency gives ATTRIBUTED_TO (n=64) a weight of 9.09
    while no_edge (n=70K) gets 0.008 — a 1100:1 ratio.  Even with cap=5.0,
    ATTRIBUTED_TO still consumes 85% of the total gradient because there is
    no renormalisation after the clamp.

    Log-inverse (w = 1/log(1+count)) naturally compresses the range:
      ATTRIBUTED_TO : ~1.95  (19.5% of gradient)
      DELIVERS      : ~1.02  (10.2% of gradient)
      REPORTS       : ~1.02  (10.2% of gradient)
      HOSTED_ON     : ~1.04  (10.4% of gradient)
      no_edge       : ~0.73  ( 7.3% of gradient)
    Max:min ratio ≈ 2.7:1, vs 1100:1 for raw inverse-frequency.

    This directly addresses the observed failure: DELIVERS, REPORTS, and
    HOSTED_ON had 21-45% recall because they were starved of gradient signal.
    With log-inverse they each receive ~10% of gradient — proportional to
    their frequency but without extreme dominance by tiny or giant classes.
    """
    counts = torch.bincount(labels, minlength=num_classes).float().clamp(min=1)
    # Log-inverse: smooth compression of the frequency range
    weights = 1.0 / torch.log1p(counts)
    # Normalise so weights sum to num_classes (preserves total loss scale)
    weights = weights / weights.sum() * num_classes
    return weights