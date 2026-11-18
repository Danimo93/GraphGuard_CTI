#!/usr/bin/env python3
"""
Create Pre-computed GNN Dataset — Edge Splits + Negatives + Edge Features

Analogous to create_multiclass_link_dataset.py (for Baseline/DL), but
optimized for GNN architecture. Produces:

  data/ml/gnn_splits.pt  — train/val/test positive edges + pre-computed
                           debiased negatives + edge features, all as
                           PyTorch tensors ready to load.

This runs ONCE in the data pipeline (cti_pipeline/run_pipeline.py Stage 5)
so that:
  - Negative sampling is never done during training
  - Centralized and federated GNN use the same negatives
  - Edge features (Jaccard, Adamic-Adar, shared_sources) are pre-computed
  - Re-runs are instant (just loads the .pt file)

V2 changes (May 2026):
  - Edge-first subsampling: instead of sampling nodes first and keeping
    whatever edges happen to survive (which produces 70%+ isolated nodes),
    we sample a target number of edges stratified by type-pair, then keep
    only the nodes those edges touch.  Isolation drops to near-zero, so
    the transductive rescue pass is no longer needed.
  - Exact ratio split (70/15/15 by default) with no rescue pass.
  - Node-type vocabulary is computed AFTER the isolated-node drop, so the
    one-hot feature vector reflects only the node types that actually
    participate in surviving edges.

V3 changes (Apr 2026):
  - V2's edge-first subsampling solved isolation but produced very sparse
    subgraphs (avg degree ~2): a uniform random sample of edges scatters
    them across many distinct endpoints, so most nodes end up with degree
    1.  At a clean 70/15/15 split this leaves ~95% of test edges with at
    least one cold endpoint (zero training neighbours), which collapses
    GNN message passing to feature-only inference and crashes baselines.
  - Default subsampling switched back to NODE-FIRST: pick N nodes
    stratified by node-type, then keep ALL edges where both endpoints
    are in the sampled set.  This preserves per-node degree and
    naturally produces a dense subgraph (avg degree 5-10 typical).
    --subsample-strategy edge-first remains available for legacy runs.
  - Optional post-subsample k-core safety pass (--kcore-k; thesis uses 3):
    iteratively drop nodes with degree < k from the SUBSAMPLED graph
    so a clean stratified split has training-graph support for every
    test endpoint.  Operates only on the subsample (manageable size),
    not on the full 7.6M-edge graph.  This is graph preprocessing, not
    split modification — the train/val/test split itself remains an
    exact stratified ratio with no rescue or post-hoc edge movement.
    References: Seidman 1983; Batagelj & Zaveršnik 2003.

Usage (defaults = thesis settings in GNN_DATASET_CONFIG, cti_pipeline/config.py):
    python -m cti_pipeline.unification.create_gnn_dataset
    python -m cti_pipeline.unification.create_gnn_dataset --max-edges 120000
    python -m cti_pipeline.unification.create_gnn_dataset \
        --max-edges 120000 --neg-ratio 1 \
        --val-ratio 0.15 --test-ratio 0.15
"""

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Set

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from cti_pipeline.config import GNN_DATASET_CONFIG

# Defaults = the settings the thesis graph was built with (cti_pipeline/config.py)
_D = GNN_DATASET_CONFIG

from ml.models.GNN.data import (
    MIN_RELATION_SAMPLES,
    MIN_TYPE_PAIR_SAMPLES,
    build_label_mappings,
    get_edge_labels,
    get_negative_labels,
    build_features,
    save_graph_cache,
)
from cti_pipeline.unification.debiased_negative_sampling import (
    build_negative_sampling_structures,
    sample_negatives_debiased,
)
from ml.models.shared import (
    build_edge_feature_structures,
    compute_edge_features,
)

# Paths
_SCRIPT_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _SCRIPT_DIR.parent.parent
_DATA_DIR = _BACKEND_DIR / "data"


# =============================================================================
# Edge Feature Computation (delegates to shared.py)
# =============================================================================

def compute_edge_features_batch(
    edge_index: torch.Tensor,
    ef_structs: Dict,
    batch_name: str = "",
) -> torch.Tensor:
    """Compute edge features with progress reporting."""
    num_edges = edge_index.shape[1]
    print(f"    Computing edge features for {batch_name}: {num_edges:,} edges...", end=" ", flush=True)
    t0 = time.perf_counter()
    feats = compute_edge_features(edge_index, ef_structs)
    print(f"({time.perf_counter() - t0:.1f}s)")
    return feats


# =============================================================================
# Edge-first Subsampling (V2)
# =============================================================================

def stratified_subsample_edges(
    edges_df: pd.DataFrame,
    node_type_map: Dict[str, str],
    max_edges: int,
    seed: int,
) -> pd.DataFrame:
    """
    Sample `max_edges` edges stratified by type-pair.

    Unlike node-first subsampling, this keeps the graph dense: every sampled
    edge adds two endpoints to the keep-set, so the resulting node set has
    near-zero isolated nodes.  Type-pairs with fewer than their proportional
    share are kept whole (no edge is ever dropped from a rare type-pair).

    Args:
        edges_df: full edge dataframe with src_id, dst_id, relation columns.
        node_type_map: dict mapping node_id → node_type.
        max_edges: target total positive edge count.
        seed: RNG seed.

    Returns:
        Subsampled edge dataframe.  Total row count will be ≤ max_edges.
    """
    if max_edges <= 0 or len(edges_df) <= max_edges:
        return edges_df.copy()

    rng = np.random.RandomState(seed)

    # Compute type-pair for every edge
    src_types = edges_df["src_id"].map(node_type_map).fillna("unknown")
    dst_types = edges_df["dst_id"].map(node_type_map).fillna("unknown")
    tp_series = src_types + "\u2192" + dst_types

    total_edges = len(edges_df)
    tp_counts = tp_series.value_counts()

    # Allocate edge budget per type-pair proportional to its share
    # Small type-pairs keep 100% of their edges (capped at the proportional amount)
    sampled_indices = []
    for tp, count in tp_counts.items():
        tp_mask = (tp_series == tp).values
        tp_idx = np.where(tp_mask)[0]
        target = int(round(count / total_edges * max_edges))
        target = max(target, min(count, 1))  # never zero, never > available
        if target >= count:
            sampled_indices.append(tp_idx)
        else:
            sampled = rng.choice(tp_idx, size=target, replace=False)
            sampled_indices.append(sampled)

    all_idx = np.concatenate(sampled_indices)
    result = edges_df.iloc[all_idx].reset_index(drop=True)
    return result


# =============================================================================
# Main Dataset Creation
# =============================================================================

def create_gnn_dataset(
    unified_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    max_edges: int = _D["max_edges"],
    max_nodes: int = _D["max_nodes"],
    subsample_strategy: str = _D["subsample_strategy"],
    seed: int = _D["seed"],
    val_ratio: float = _D["val_ratio"],
    test_ratio: float = _D["test_ratio"],
    neg_ratio: int = _D["neg_ratio"],
    use_debiased: bool = _D["use_debiased"],
    kcore_k: int = _D["kcore_k"],
) -> Path:
    """
    Create pre-computed GNN dataset with splits, negatives, and edge features.

    Args:
        unified_dir: path to unified/ containing nodes.csv, edges.csv, etc.
        output_dir:  where to write gnn_splits.pt and gnn_graph_nXXXXX.pt.
        max_edges:   target positive edge count for edge-first subsampling
                     (only used when subsample_strategy='edge-first';
                     0 = keep all surviving edges).
        max_nodes:   target node count for node-first subsampling (only
                     used when subsample_strategy='node-first', which
                     is the default; 0 = keep all nodes).
        subsample_strategy: 'node-first' (default, recommended) picks
                     nodes first stratified by node-type then keeps all
                     edges among them — produces a dense subgraph
                     (avg degree 5-10).  'edge-first' (legacy) picks
                     edges stratified by type-pair then keeps the nodes
                     those edges touch — produces a sparse subgraph
                     (avg degree ~2) and is incompatible with a clean
                     70/15/15 split on this graph.
        seed:        RNG seed for reproducibility.
        val_ratio:   fraction of edges allocated to validation (exact).
        test_ratio:  fraction of edges allocated to test (exact).
        neg_ratio:   number of negatives per positive edge.
        use_debiased: whether to use the debiased negative sampler.
        kcore_k:     post-subsample k-core threshold.

    All defaults come from GNN_DATASET_CONFIG in cti_pipeline/config.py
    (the thesis settings: node-first, max_nodes 100000, kcore_k 3, seed 42).
                     Iteratively drops nodes with degree < k from the
                     SUBSAMPLED graph so every kept node has at least
                     k incident edges.  Operates on the subsample
                     (manageable size), not the full graph.  Set to 0
                     or 1 to disable.
    """
    unified_dir = Path(unified_dir or str(_DATA_DIR / "unified"))
    output_dir = Path(output_dir or str(_DATA_DIR / "ml"))
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("GNN DATASET CREATION — V2 (edge-first, no rescue pass)")
    print("=" * 70)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # ── 1. Load unified graph ─────────────────────────────────────────────
    print("\n[1/8] Loading unified graph...")
    nodes_df_full = pd.read_csv(unified_dir / "nodes.csv")
    edges_df_full = pd.read_csv(unified_dir / "edges.csv", low_memory=False)
    kv_file = unified_dir / "node_kv.csv"
    kv_df_full = pd.read_csv(kv_file) if kv_file.exists() else None
    sources_file = unified_dir / "node_sources.csv"
    sources_df_full = pd.read_csv(sources_file) if sources_file.exists() else None

    print(f"  Full graph: {len(nodes_df_full):,} nodes, {len(edges_df_full):,} edges")

    # ── 2. Filter micro-classes FIRST (before subsampling) ────────────────
    # Filtering happens on the full graph so that the per-type-pair edge budget
    # in step 3 is stable, regardless of how many edges happen to be sampled.
    print("\n[2/8] Filtering micro-relations and micro-type-pairs on full graph...")

    node_type_map = dict(zip(nodes_df_full["node_id"], nodes_df_full["node_type"]))

    rel_counts = edges_df_full["relation"].value_counts()
    micro_rels = rel_counts[rel_counts < MIN_RELATION_SAMPLES].index.tolist()
    if micro_rels:
        before = len(edges_df_full)
        edges_df_filt = edges_df_full[~edges_df_full["relation"].isin(micro_rels)].copy()
        print(f"  Filtered {before - len(edges_df_filt):,} edges from "
              f"{len(micro_rels)} micro-relations (< {MIN_RELATION_SAMPLES}): "
              f"{sorted(micro_rels)}")
    else:
        edges_df_filt = edges_df_full.copy()

    _src_t = edges_df_filt["src_id"].map(node_type_map).fillna("unknown")
    _dst_t = edges_df_filt["dst_id"].map(node_type_map).fillna("unknown")
    _tp_series = _src_t + "\u2192" + _dst_t
    _tp_counts = _tp_series.value_counts()
    _micro_tps = _tp_counts[_tp_counts < MIN_TYPE_PAIR_SAMPLES].index.tolist()
    if _micro_tps:
        before_tp = len(edges_df_filt)
        edges_df_filt = edges_df_filt[~_tp_series.isin(_micro_tps)].copy()
        print(f"  Filtered {before_tp - len(edges_df_filt):,} edges from "
              f"{len(_micro_tps)} micro-type-pairs (< {MIN_TYPE_PAIR_SAMPLES})")

    print(f"  After filtering: {len(edges_df_filt):,} edges")

    # ── 3. Subsample (node-first OR edge-first) ──────────────────────────
    print(f"\n[3/8] Subsampling (strategy={subsample_strategy})...")
    if subsample_strategy == "node-first":
        # Node-first: pick stratified nodes, keep ALL edges among them.
        # Produces a dense subgraph because per-node degree is preserved.
        # This is the path that gave 84% accuracy in earlier runs.
        from ml.models.shared import stratified_subsample_nodes
        if max_nodes > 0 and len(nodes_df_full) > max_nodes:
            nodes_keep = stratified_subsample_nodes(
                nodes_df_full, max_nodes=max_nodes, seed=seed,
                edges_df=edges_df_filt,    # V2: enables hub-aware sampling
            )
            kept_node_ids = set(nodes_keep["node_id"])
            print(f"  Sampled {len(kept_node_ids):,} nodes "
                  f"(stratified by type, hub-aware).")
        else:
            kept_node_ids = set(nodes_df_full["node_id"])
            print(f"  No node subsampling (max_nodes={max_nodes}, "
                  f"have {len(nodes_df_full):,} nodes).")

        # Keep only edges where BOTH endpoints are in the sampled node set
        before = len(edges_df_filt)
        edges_df = edges_df_filt[
            edges_df_filt["src_id"].isin(kept_node_ids)
            & edges_df_filt["dst_id"].isin(kept_node_ids)
        ].reset_index(drop=True)
        print(f"  Edges among sampled nodes: {len(edges_df):,} "
              f"(of {before:,} filtered; "
              f"{100 * len(edges_df) / max(before, 1):.1f}%)")

    elif subsample_strategy == "edge-first":
        # Edge-first (legacy V2): kept for back-compat.  Produces a sparse
        # subgraph that defeats density preservation.
        print(f"  WARNING: edge-first subsampling produces sparse subgraphs "
              f"(avg degree ~2). Consider --subsample-strategy node-first.")
        if max_edges > 0 and len(edges_df_filt) > max_edges:
            edges_df = stratified_subsample_edges(
                edges_df_filt, node_type_map, max_edges, seed
            )
            print(f"  Subsampled to {len(edges_df):,} edges")
        else:
            edges_df = edges_df_filt
            print(f"  Keeping all {len(edges_df):,} edges (no subsampling)")
    else:
        raise ValueError(
            f"subsample_strategy must be 'node-first' or 'edge-first', "
            f"got '{subsample_strategy}'"
        )

    # Keep only nodes that touch at least one surviving edge (drops any
    # isolated nodes that node-first sampling may have brought in)
    kept_node_ids = set(edges_df["src_id"]) | set(edges_df["dst_id"])
    nodes_df = nodes_df_full[nodes_df_full["node_id"].isin(kept_node_ids)].reset_index(drop=True)
    print(f"  Connected nodes (touch >=1 edge): {len(nodes_df):,}")

    # ── 3b. Post-subsample k-core safety pass ─────────────────────────────
    # Operates ONLY on the subsample, not the full 7.6M-edge graph.
    # For node-first subsamples, this typically drops <5% of edges (graph
    # was already dense).  For edge-first subsamples, this can drop much
    # more, indicating the source structure was the problem.
    if kcore_k >= 2:
        print(f"\n[3b/8] Post-subsample k-core (k={kcore_k}) — operates on "
              f"the {len(edges_df):,}-edge subsample, not full graph...")
        from cti_pipeline.unification.graph_filters import kcore_filter_edges
        before_kc = len(edges_df)
        edges_df = kcore_filter_edges(edges_df, k=kcore_k, verbose=True)
        kc_dropped = before_kc - len(edges_df)
        print(f"  After {kcore_k}-core: dropped {kc_dropped:,} edges; "
              f"{len(edges_df):,} remain "
              f"({100 * len(edges_df) / max(before_kc, 1):.1f}% retained)")

        # Re-check micro-classes after k-core; iterate once more if anything dropped
        _src_t2 = edges_df["src_id"].map(node_type_map).fillna("unknown")
        _dst_t2 = edges_df["dst_id"].map(node_type_map).fillna("unknown")
        _tp_series2 = _src_t2 + "\u2192" + _dst_t2
        _tp_counts2 = _tp_series2.value_counts()
        _shrunk_tps = _tp_counts2[_tp_counts2 < MIN_TYPE_PAIR_SAMPLES].index.tolist()
        _rel_counts2 = edges_df["relation"].value_counts()
        _shrunk_rels = _rel_counts2[_rel_counts2 < MIN_RELATION_SAMPLES].index.tolist()
        if _shrunk_tps:
            before_sh = len(edges_df)
            edges_df = edges_df[~_tp_series2.isin(_shrunk_tps)].copy()
            print(f"  Post-kcore: dropped {before_sh - len(edges_df):,} edges from "
                  f"{len(_shrunk_tps)} type-pairs below {MIN_TYPE_PAIR_SAMPLES}: "
                  f"{sorted(_shrunk_tps)}")
        if _shrunk_rels:
            before_sr = len(edges_df)
            edges_df = edges_df[~edges_df["relation"].isin(_shrunk_rels)].copy()
            print(f"  Post-kcore: dropped {before_sr - len(edges_df):,} edges from "
                  f"{len(_shrunk_rels)} relations below {MIN_RELATION_SAMPLES}: "
                  f"{sorted(_shrunk_rels)}")
        if _shrunk_tps or _shrunk_rels:
            before_kc2 = len(edges_df)
            edges_df = kcore_filter_edges(edges_df, k=kcore_k, verbose=False)
            if len(edges_df) < before_kc2:
                print(f"  Re-applied {kcore_k}-core: {before_kc2 - len(edges_df):,} "
                      f"more edges removed; {len(edges_df):,} final")

        # Refresh node set after k-core
        kept_node_ids = set(edges_df["src_id"]) | set(edges_df["dst_id"])
        nodes_df = nodes_df_full[nodes_df_full["node_id"].isin(kept_node_ids)].reset_index(drop=True)
        print(f"  Final connected nodes: {len(nodes_df):,}")
    else:
        print(f"  K-core safety pass disabled (kcore_k={kcore_k} < 2).")

    # Subset auxiliary tables to kept nodes
    if kv_df_full is not None:
        kv_df = kv_df_full[kv_df_full["node_id"].isin(kept_node_ids)].copy()
    else:
        kv_df = None
    if sources_df_full is not None:
        sources_df = sources_df_full[sources_df_full["node_id"].isin(kept_node_ids)].copy()
    else:
        sources_df = None

    # ── 4. Build node mappings ────────────────────────────────────────────
    print("\n[4/8] Building node mappings...")
    node_ids = nodes_df["node_id"].tolist()
    node_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}
    num_nodes = len(node_ids)

    # Node types (computed AFTER isolated-node drop — reflects connected vocab only)
    node_types_list = sorted(nodes_df["node_type"].unique().tolist())
    type_to_idx = {t: i for i, t in enumerate(node_types_list)}
    idx_to_node_type = {i: t for t, i in type_to_idx.items()}
    node_type_indices = torch.tensor(
        [type_to_idx[t] for t in nodes_df["node_type"]], dtype=torch.long
    )
    print(f"  Node types (connected vocab): {len(node_types_list)} "
          f"({', '.join(node_types_list)})")

    # Edge tensors
    valid_edges = edges_df.copy()
    src_indices = torch.tensor([node_to_idx[s] for s in valid_edges["src_id"]], dtype=torch.long)
    dst_indices = torch.tensor([node_to_idx[d] for d in valid_edges["dst_id"]], dtype=torch.long)

    # Relation mapping
    relations = sorted(valid_edges["relation"].unique().tolist())
    rel_to_idx = {r: i for i, r in enumerate(relations)}
    idx_to_rel = {v: k for k, v in rel_to_idx.items()}
    edge_types = torch.tensor([rel_to_idx[r] for r in valid_edges["relation"]], dtype=torch.long)
    edge_index = torch.stack([src_indices, dst_indices], dim=0)

    print(f"  Total edges: {edge_index.shape[1]:,}")
    print(f"  Relations: {len(relations)} ({', '.join(relations)})")

    # Node values dict (idx → string) for value_substring edge feature
    node_values_dict: Dict[int, str] = {}
    if "value" in nodes_df.columns:
        for nid, val in zip(nodes_df["node_id"], nodes_df["value"].fillna("").astype(str)):
            idx = node_to_idx.get(nid)
            if idx is not None:
                node_values_dict[idx] = val.strip()

    # Build neighbor lookups (for verification / structures only)
    neighbors: Dict[int, Set[int]] = defaultdict(set)
    for i in range(edge_index.shape[1]):
        s, d = edge_index[0, i].item(), edge_index[1, i].item()
        neighbors[s].add(d)
        neighbors[d].add(s)

    degree = torch.zeros(num_nodes, dtype=torch.long)
    degree.scatter_add_(0, edge_index[0], torch.ones(edge_index.shape[1], dtype=torch.long))
    degree.scatter_add_(0, edge_index[1], torch.ones(edge_index.shape[1], dtype=torch.long))

    # Sanity check: isolated-node rate should be ~0 after edge-first subsampling
    isolated_count = int((degree == 0).sum())
    print(f"  Isolated nodes: {isolated_count:,} ({100.0 * isolated_count / num_nodes:.2f}%)")
    if isolated_count > 0:
        print(f"  [WARNING] Unexpected isolated nodes after edge-first subsampling — "
              f"investigate before training.")

    # Node sources
    node_sources: Dict[int, Set[str]] = defaultdict(set)
    if sources_df is not None:
        for nid, src in zip(sources_df["node_id"], sources_df["source"]):
            idx = node_to_idx.get(nid)
            if idx is not None:
                node_sources[idx].add(str(src).lower())
    if "source" in valid_edges.columns:
        for sid, did, esrc in zip(
            valid_edges["src_id"], valid_edges["dst_id"], valid_edges["source"].fillna("unknown")
        ):
            si, di = node_to_idx.get(sid), node_to_idx.get(did)
            if si is not None:
                node_sources[si].add(str(esrc).lower())
            if di is not None:
                node_sources[di].add(str(esrc).lower())
    print(f"  Nodes with source info: {sum(1 for v in node_sources.values() if v):,}")

    # ── 5. Split edges (exact ratio, stratified by type_pair, NO rescue) ──
    print(f"\n[5/8] Splitting edges (train/{100 * (1 - val_ratio - test_ratio):.0f}/"
          f"val/{100 * val_ratio:.0f}/test/{100 * test_ratio:.0f}, stratified by type-pair)...")
    from sklearn.model_selection import train_test_split as _tts

    num_edges = edge_index.shape[1]

    _vef_src_t = valid_edges["src_id"].map(node_type_map).fillna("unknown")
    _vef_dst_t = valid_edges["dst_id"].map(node_type_map).fillna("unknown")
    _tp_strat = (_vef_src_t + "\u2192" + _vef_dst_t).values
    assert len(_tp_strat) == num_edges, (
        f"Stratification labels length mismatch: {len(_tp_strat)} vs {num_edges}")

    # Deduplicate (src, dst) pairs before splitting so parallel edges with
    # different relation types end up in the same split.  Without this,
    # two indices into edge_index can point to the same (src, dst) pair
    # and stratified split can drop one in train and the other in val/test,
    # producing a small per-pair leak.  We keep the first occurrence of
    # each pair — dropped duplicates are a small fraction of edges and
    # affect only relation-class diversity for those pairs, not the
    # majority signal.
    src_arr = edge_index[0].numpy()
    dst_arr = edge_index[1].numpy()
    pair_keys = src_arr.astype(np.int64) * num_nodes + dst_arr.astype(np.int64)
    _, unique_idx = np.unique(pair_keys, return_index=True)
    unique_idx = np.sort(unique_idx)
    n_dropped = num_edges - len(unique_idx)
    if n_dropped > 0:
        print(f"  Deduplicated {n_dropped:,} parallel (src, dst) pairs before split "
              f"(kept first relation per pair)")
        edge_index = edge_index[:, unique_idx]
        edge_types = edge_types[unique_idx]
        _tp_strat = _tp_strat[unique_idx]
        num_edges = edge_index.shape[1]

    all_idx = np.arange(num_edges)

    # Singletons can't be stratified — force into train. With min-type-pair 100
    # filter applied above, this should never trigger, but kept as defence.
    _tp_counts_s = pd.Series(_tp_strat).value_counts()
    _singleton_mask = np.array([_tp_counts_s[tp] < 2 for tp in _tp_strat])
    if _singleton_mask.any():
        print(f"  {_singleton_mask.sum()} singleton type-pair edges → forced to train")
        rare_idx = all_idx[_singleton_mask]
        rest_idx = all_idx[~_singleton_mask]
        rest_strat = _tp_strat[~_singleton_mask]
    else:
        rare_idx = np.array([], dtype=np.int64)
        rest_idx = all_idx
        rest_strat = _tp_strat

    # Two-stage stratified split: rest → (temp | test), temp → (train | val)
    val_frac = val_ratio / (1.0 - test_ratio)
    temp_idx, test_idx = _tts(
        rest_idx, test_size=test_ratio, random_state=seed, stratify=rest_strat
    )
    temp_strat = _tp_strat[temp_idx]
    train_idx, val_idx = _tts(
        temp_idx, test_size=val_frac, random_state=seed, stratify=temp_strat
    )
    train_idx = np.concatenate([train_idx, rare_idx])

    # NOTE: No rescue pass.  The edge-first subsample leaves ~0% isolated
    # nodes, so the stratified split delivers a clean ratio without hacks.
    # Any rare node whose sole edge happens to fall in val/test will be
    # evaluated on an under-connected endpoint — this is the honest failure
    # mode of transductive GNNs on sparse graphs.

    ti = torch.from_numpy(train_idx)
    vi = torch.from_numpy(val_idx)
    si = torch.from_numpy(test_idx)

    splits = {
        "train": {"ei": edge_index[:, ti], "et": edge_types[ti]},
        "val":   {"ei": edge_index[:, vi], "et": edge_types[vi]},
        "test":  {"ei": edge_index[:, si], "et": edge_types[si]},
    }

    total_split = len(train_idx) + len(val_idx) + len(test_idx)
    print(f"  Train: {len(train_idx):,} ({100 * len(train_idx) / total_split:.1f}%)  "
          f"Val: {len(val_idx):,} ({100 * len(val_idx) / total_split:.1f}%)  "
          f"Test: {len(test_idx):,} ({100 * len(test_idx) / total_split:.1f}%)")

    # ── 6. Pre-compute debiased negatives ─────────────────────────────────
    print("\n[6/8] Pre-computing debiased negative samples...")
    sampling_structures = None
    if use_debiased:
        print("  Building debiased sampling structures...")
        sampling_structures = build_negative_sampling_structures(
            edge_index, edge_types, node_type_indices, dict(node_sources)
        )

    t0 = time.perf_counter()
    negatives = {}
    for name in ["train", "val", "test"]:
        pos_ei = splits[name]["ei"]
        pos_et = splits[name]["et"]
        if sampling_structures is not None:
            neg_ei, neg_et = sample_negatives_debiased(
                pos_ei, pos_et, sampling_structures, neg_ratio, seed
            )
        else:
            from torch_geometric.utils import negative_sampling
            num_neg = pos_ei.shape[1] * neg_ratio
            neg_ei = negative_sampling(
                edge_index=pos_ei, num_nodes=num_nodes, num_neg_samples=num_neg
            )
            neg_et = torch.randint(
                0, pos_et.max().item() + 1, (neg_ei.shape[1],), dtype=torch.long
            )
        negatives[name] = {"neg_ei": neg_ei, "neg_et": neg_et}
        print(f"    {name}: {neg_ei.shape[1]:,} negatives")
    print(f"  Negative sampling took {time.perf_counter() - t0:.1f}s")

    # ── 7. Pre-compute edge features & labels ─────────────────────────────
    print("\n[7/8] Pre-computing edge features & labels...")
    label_mappings = build_label_mappings(valid_edges, nodes_df)
    print(f"  Type pairs: {label_mappings['num_type_pairs']} classes")
    print(f"  Relation types: {label_mappings['num_relations']} classes")

    # Edge features built from TRAIN edges only — prevents test-edge leakage
    train_ei_for_ef = splits["train"]["ei"]
    ef_structs = build_edge_feature_structures(
        train_ei_for_ef,
        dict(node_sources),
        num_nodes,
        node_types=node_type_indices.numpy(),
        node_values=node_values_dict,
    )
    print(f"  Edge feature adjacency: {train_ei_for_ef.shape[1]:,} training edges (no leakage)")
    edge_features = {}
    for name in ["train", "val", "test"]:
        pos_ei = splits[name]["ei"]
        neg_ei = negatives[name]["neg_ei"]
        all_ei = torch.cat([pos_ei, neg_ei], dim=1)
        ef = compute_edge_features_batch(all_ei, ef_structs, f"{name} (pos+neg)")
        edge_features[name] = {
            "pos_ef": ef[:pos_ei.shape[1]],
            "neg_ef": ef[pos_ei.shape[1]:],
        }

    # Labels
    labels = {}
    for name in ["train", "val", "test"]:
        pos_ei = splits[name]["ei"]
        pos_et = splits[name]["et"]
        neg_ei = negatives[name]["neg_ei"]

        pos_tp, pos_rel = get_edge_labels(
            pos_ei[0], pos_ei[1], pos_et,
            node_type_indices, idx_to_node_type, idx_to_rel, label_mappings
        )
        neg_tp, neg_rel = get_negative_labels(
            neg_ei.shape[1], neg_ei[0], neg_ei[1],
            node_type_indices, idx_to_node_type, label_mappings
        )
        labels[name] = {
            "pos_tp": pos_tp, "pos_rel": pos_rel,
            "neg_tp": neg_tp, "neg_rel": neg_rel,
        }

    # ── Sanity checks before saving ───────────────────────────────────────
    # Three invariants that are easy to silently break and expensive to
    # detect downstream:
    #   1. Train, val, and test positive edges are disjoint.
    #   2. No negative is a real edge anywhere in the graph.
    #   3. Every split contains the negatives the loader expects.
    print("\n  Running pre-save sanity checks...")
    train_pairs = {tuple(c) for c in splits["train"]["ei"].T.tolist()}
    val_pairs   = {tuple(c) for c in splits["val"]["ei"].T.tolist()}
    test_pairs  = {tuple(c) for c in splits["test"]["ei"].T.tolist()}
    tv_overlap  = train_pairs & val_pairs
    tt_overlap  = train_pairs & test_pairs
    vt_overlap  = val_pairs & test_pairs
    assert not tv_overlap, f"train leaked into val: {len(tv_overlap)} edges"
    assert not tt_overlap, f"train leaked into test: {len(tt_overlap)} edges"
    assert not vt_overlap, f"val leaked into test: {len(vt_overlap)} edges"

    existing_real = set(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    for name in ["train", "val", "test"]:
        neg_ei = negatives[name]["neg_ei"]
        neg_pairs = {tuple(c) for c in neg_ei.T.tolist()}
        leaks = neg_pairs & existing_real
        assert not leaks, (
            f"{name} contains {len(leaks)} negatives that are real edges"
        )
    print("  ✓ Splits are disjoint and no negative is a real edge")

    # ── Save everything ───────────────────────────────────────────────────
    output_file = output_dir / "gnn_splits.pt"
    save_data = {
        # Metadata
        "seed": seed,
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "num_relations": len(relations),
        "relations": relations,
        "rel_to_idx": rel_to_idx,
        "idx_to_rel": idx_to_rel,
        "node_types": node_types_list,
        "type_to_idx": type_to_idx,
        "idx_to_node_type": idx_to_node_type,
        "label_mappings": label_mappings,
        "max_edges": max_edges,
        "max_nodes_target": max_nodes,
        "subsample_strategy": subsample_strategy,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "neg_ratio": neg_ratio,
        "kcore_k": kcore_k,
        "debiased": use_debiased,
        "node_ids": node_ids,  # exact node ordering for flat CSV alignment
        "edge_feature_names": [
            "jaccard_index", "adamic_adar", "shared_sources", "log_degree_product",
            "common_neighbours", "type_pair_density", "value_substring",
        ],
        "edge_features_from_train_only": True,
        # Compatibility: keep max_nodes field so downstream code that reads it
        # still works.  The value now reflects the connected-node count after
        # edge-first subsampling rather than a pre-specified target.
        "max_nodes": num_nodes,
    }

    # Per-split data
    for name in ["train", "val", "test"]:
        save_data[f"{name}_ei"] = splits[name]["ei"]
        save_data[f"{name}_et"] = splits[name]["et"]
        save_data[f"{name}_neg_ei"] = negatives[name]["neg_ei"]
        save_data[f"{name}_neg_et"] = negatives[name]["neg_et"]
        save_data[f"{name}_pos_tp"] = labels[name]["pos_tp"]
        save_data[f"{name}_pos_rel"] = labels[name]["pos_rel"]
        save_data[f"{name}_neg_tp"] = labels[name]["neg_tp"]
        save_data[f"{name}_neg_rel"] = labels[name]["neg_rel"]
        save_data[f"{name}_pos_ef"] = edge_features[name]["pos_ef"]
        save_data[f"{name}_neg_ef"] = edge_features[name]["neg_ef"]

    torch.save(save_data, output_file)
    size_mb = output_file.stat().st_size / (1024 * 1024)

    print(f"\n{'=' * 70}")
    print(f"GNN DATASET SAVED")
    print(f"{'=' * 70}")
    print(f"  File:       {output_file}")
    print(f"  Size:       {size_mb:.1f} MB")
    print(f"  Nodes:      {num_nodes:,} (connected)")
    print(f"  Node types: {len(node_types_list)}")
    print(f"  Relations:  {len(relations)}")
    print(f"  Train:      {splits['train']['ei'].shape[1]:,} pos + "
          f"{negatives['train']['neg_ei'].shape[1]:,} neg")
    print(f"  Val:        {splits['val']['ei'].shape[1]:,} pos + "
          f"{negatives['val']['neg_ei'].shape[1]:,} neg")
    print(f"  Test:       {splits['test']['ei'].shape[1]:,} pos + "
          f"{negatives['test']['neg_ei'].shape[1]:,} neg")
    print(f"  Isolated:   {isolated_count:,} "
          f"({100.0 * isolated_count / num_nodes:.2f}%)")
    print(f"  Rescue:     disabled (V2 — edge-first subsampling)")
    print(f"  Debiased:   {use_debiased}")
    print(f"  Neg ratio:  {neg_ratio}")

    # ── Cache graph data for fast training startup ─────────────────────────
    # IMPORTANT: we pass the already-subsetted nodes_df/edges_df so that
    # build_features sees the same connected node set as the splits above.
    # max_nodes=0 disables build_features' own subsampling (we already did it).
    print(f"\n  Caching graph data for train.py (skip CSV loading on next run)...")
    graph_data = build_features(
        nodes_df, edges_df, kv_df, sources_df,
        max_nodes=0, seed=seed,
        use_kv_features=False, use_value_features=True,
    )
    # save_graph_cache uses (max_nodes, seed) as the cache key.  We pass
    # num_nodes so the cache key matches what train.py will look up.
    save_graph_cache(graph_data, num_nodes, seed)

    return output_file


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Create pre-computed GNN dataset V3 "
                    "(node-first subsampling by default + post-subsample k-core, "
                    "exact ratio splits, no rescue pass)"
    )
    parser.add_argument("--unified-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--subsample-strategy", choices=["node-first", "edge-first"],
                        default=_D["subsample_strategy"],
                        help=f"Subsampling strategy (default {_D['subsample_strategy']}). "
                             "node-first picks N nodes stratified by node-type "
                             "and keeps all edges among them — produces a dense "
                             "subgraph (avg degree 5-10).  edge-first picks "
                             "edges stratified by type-pair — produces a sparse "
                             "subgraph (avg degree ~2) and is incompatible with "
                             "a clean 70/15/15 split on this graph.")
    parser.add_argument("--max-nodes", type=int, default=_D["max_nodes"],
                        help="Target node count for node-first subsampling "
                             f"(default {_D['max_nodes']}; 0 = keep all). Ignored if "
                             "--subsample-strategy edge-first.")
    parser.add_argument("--max-edges", type=int, default=_D["max_edges"],
                        help="Target edge count for edge-first subsampling "
                             "(default 0 = keep all surviving edges). Ignored "
                             "if --subsample-strategy node-first.")
    parser.add_argument("--seed", type=int, default=_D["seed"])
    parser.add_argument("--val-ratio", type=float, default=_D["val_ratio"],
                        help=f"Validation fraction (default {_D['val_ratio']}).")
    parser.add_argument("--test-ratio", type=float, default=_D["test_ratio"],
                        help=f"Test fraction (default {_D['test_ratio']}).")
    parser.add_argument("--no-debiased", action="store_true",
                        default=not _D["use_debiased"])
    parser.add_argument("--neg-ratio", type=int, default=_D["neg_ratio"],
                        help=f"Negatives per positive edge (default {_D['neg_ratio']}).")
    parser.add_argument("--kcore-k", type=int, default=_D["kcore_k"],
                        help=f"Post-subsample k-core threshold (default {_D['kcore_k']}). "
                             "Iteratively drops nodes with degree < k from the "
                             "SUBSAMPLED graph for a clean stratified split. "
                             "Set to 0 or 1 to disable.")

    args = parser.parse_args()

    create_gnn_dataset(
        unified_dir=args.unified_dir,
        output_dir=args.output_dir,
        max_edges=args.max_edges,
        max_nodes=args.max_nodes,
        subsample_strategy=args.subsample_strategy,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        use_debiased=not args.no_debiased,
        neg_ratio=args.neg_ratio,
        kcore_k=args.kcore_k,
    )


if __name__ == "__main__":
    main()