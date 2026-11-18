#!/usr/bin/env python3
"""
Create Multi-Output Link Prediction Dataset — V7.3

Produces TWO label columns for multi-output classification:
  1. type_pair     — Which node types are connected (e.g., "filehash→malware")
  2. relation_type — Semantic relation label (e.g., "CLASSIFIED_AS")

V7.3 changes (May 2026):
  - Negatives are now read directly from gnn_splits.pt instead of being
    independently re-sampled.  This guarantees the flat CSV contains the
    SAME positive AND negative edges as the GNN tier, in the same
    train/val/test partitions.  Previously, only positives were shared,
    while negatives were sampled by a separate algorithm whose quota-based
    bail-out produced a 1:0.99 ratio that did not match the GNN side.

V7.2 changes (May 2026):
  - MIRRORS the new edge-first GNN pipeline (create_gnn_dataset.py V2):
    node set, edges, and train/val/test splits are all pulled directly
    from gnn_splits.pt to guarantee perfect dataset alignment across
    classical ML, deep learning, and GNN tiers.
  - No independent node subsampling.  The flat pipeline no longer calls
    stratified_subsample_nodes — it subsets the raw CSVs to the exact
    node set the GNN pipeline built (read from gnn_splits.pt).
  - --max-nodes / --max-edges flags are still accepted for CLI back-compat
    but are ignored.  Dataset size is controlled via the GNN pipeline only.
  - Fails loudly if gnn_splits.pt is missing, instead of silently falling
    back to an independent split (which would create cross-tier drift).

Usage:
    # Run AFTER create_gnn_dataset.py has produced gnn_splits.pt.
    python -m cti_pipeline.unification.create_multiclass_link_dataset
    python -m cti_pipeline.unification.create_multiclass_link_dataset --no-degree    # ablation
    python -m cti_pipeline.unification.create_multiclass_link_dataset --no-source    # ablation
"""

import json
import math
import random
import argparse
import logging
from pathlib import Path
from collections import defaultdict
from typing import Dict, Optional, Set, List, Tuple

import pandas as pd
import numpy as np

# Paths relative to script location (works from any cwd)
_SCRIPT_DIR = Path(__file__).resolve().parent          # backend/cti_pipeline/unification/
_BACKEND_DIR = _SCRIPT_DIR.parent.parent               # backend/
_DATA_DIR = _BACKEND_DIR / "data"                      # backend/data/

DEFAULT_CONFIG = {
    "unified_dir": str(_DATA_DIR / "unified"),
    "output_dir": str(_DATA_DIR / "ml"),
    "output_filename": "multiclass_link_prediction.csv",
    "json_filename": "multiclass_link_prediction.json",
    "min_type_pair_samples": 100,
    "min_relation_samples": 100,
    "seed": 42,
    "from_gnn_splits": True,              # Always use GNN splits for fair comparison
    "features": {
        "structural": True,
        "degree": True,
        "source": True,
        "value_pattern": True,
    },
}


NO_EDGE_LABEL = "no_edge"


def _load_gnn_splits(
    gnn_splits_path: Path,
    nodes_df_full: pd.DataFrame,
    edges_df_full: pd.DataFrame,
) -> Optional[Dict]:
    """
    V7.3: Load node set + train/val/test POSITIVE edges + train/val/test
    NEGATIVE edges from gnn_splits.pt.

    The GNN pipeline uses edge-first subsampling and drops isolated nodes,
    so the node set is not reproducible from a simple subsampling call.
    The connected node_ids, positive edges, AND pre-computed negative edges
    are all read directly from gnn_splits.pt to guarantee the flat CSV
    pipeline trains and evaluates on exactly the same data as the GNN tier.

    Returns a dict::

        {
          "node_ids":  [node_id_0, node_id_1, ...],          # connected node set
          "positives": {
            "train": [(src_id, dst_id, relation), ...],
            "val":   [...],
            "test":  [...],
          },
          "negatives": {
            "train": [(src_id, dst_id), ...],
            "val":   [...],
            "test":  [...],
          },
        }

    Returns None if gnn_splits.pt is not found, incompatible, or missing
    the pre-computed negative edges.
    """
    import torch

    if not gnn_splits_path.exists():
        print(f"  [unified splits] {gnn_splits_path.name} not found.")
        return None

    try:
        cached = torch.load(gnn_splits_path, weights_only=False)
    except Exception as exc:
        print(f"  [unified splits] Could not load {gnn_splits_path.name}: {exc}")
        return None

    # Sanity check: every required negative edge index must be present.
    required_keys = [f"{s}_neg_ei" for s in ("train", "val", "test")]
    missing_keys = [k for k in required_keys if k not in cached]
    if missing_keys:
        print(f"  [unified splits] gnn_splits.pt is missing negative edge "
              f"tensors: {missing_keys}.  Re-run create_gnn_dataset.py to "
              f"regenerate it with V2 pre-computed negatives.")
        return None

    # Node ordering is authoritative: from gnn_splits.pt directly
    idx_to_node_id: List[str] = cached["node_ids"]
    num_nodes_cached = len(idx_to_node_id)
    node_to_idx = {nid: i for i, nid in enumerate(idx_to_node_id)}
    print(f"  [unified splits] Connected node set: {num_nodes_cached:,} nodes")

    # Build (src_idx, dst_idx) → relation lookup from the full edges table,
    # restricted to edges where BOTH endpoints are in the connected set.
    sub_edges = edges_df_full[
        edges_df_full["src_id"].isin(node_to_idx)
        & edges_df_full["dst_id"].isin(node_to_idx)
    ]
    edge_rel_map: Dict[Tuple[int, int], str] = {}
    for src, rel, dst in zip(
        sub_edges["src_id"], sub_edges["relation"], sub_edges["dst_id"]
    ):
        si = node_to_idx[src]
        di = node_to_idx[dst]
        edge_rel_map[(si, di)] = rel

    positives: Dict[str, List[Tuple[str, str, str]]] = {}
    negatives: Dict[str, List[Tuple[str, str]]] = {}

    total_missing_pos = 0
    for split_name in ["train", "val", "test"]:
        # Positives — convert (src_idx, dst_idx) tensor to (src_id, dst_id, rel)
        pos_ei = cached[f"{split_name}_ei"]
        pos_out: List[Tuple[str, str, str]] = []
        missing = 0
        for j in range(pos_ei.shape[1]):
            si, di = int(pos_ei[0, j].item()), int(pos_ei[1, j].item())
            rel = edge_rel_map.get((si, di))
            if rel is None:
                missing += 1
                continue
            pos_out.append((idx_to_node_id[si], idx_to_node_id[di], rel))
        if missing:
            pct = 100 * missing / max(pos_ei.shape[1], 1)
            if pct > 5:
                print(f"  [unified splits] WARNING: {split_name} positives have "
                      f"{missing} ({pct:.1f}%) edges missing from edge lookup. "
                      f"Check that gnn_splits.pt was built from the same "
                      f"nodes.csv / edges.csv.")
            else:
                print(f"  [unified splits] {split_name} positives: {missing} "
                      f"edges not found in lookup (acceptable < 1%)")
            total_missing_pos += missing
        positives[split_name] = pos_out

        # Negatives — convert (src_idx, dst_idx) tensor to (src_id, dst_id)
        neg_ei = cached[f"{split_name}_neg_ei"]
        neg_out: List[Tuple[str, str]] = []
        for j in range(neg_ei.shape[1]):
            si, di = int(neg_ei[0, j].item()), int(neg_ei[1, j].item())
            neg_out.append((idx_to_node_id[si], idx_to_node_id[di]))
        negatives[split_name] = neg_out

        print(f"  [unified splits] {split_name}: "
              f"{len(pos_out):,} positives, {len(neg_out):,} negatives")

    return {
        "node_ids": idx_to_node_id,
        "positives": positives,
        "negatives": negatives,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 1. Load unified graph
# ═══════════════════════════════════════════════════════════════════════════

def load_graph(unified_dir: Path):
    """Load unified graph CSVs."""
    print("[1/7] Loading unified graph...")

    nodes_df = pd.read_csv(unified_dir / "nodes.csv")
    edges_df = pd.read_csv(unified_dir / "edges.csv", low_memory=False)

    # Handle both naming conventions: kv.csv or node_kv.csv
    kv_path = unified_dir / "node_kv.csv"
    if not kv_path.exists():
        kv_path = unified_dir / "kv.csv"
    kv_df = pd.read_csv(kv_path) if kv_path.exists() else pd.DataFrame()

    sources_path = unified_dir / "node_sources.csv"
    sources_df = pd.read_csv(sources_path) if sources_path.exists() else pd.DataFrame()

    print(f"   Nodes:   {len(nodes_df):>10,}")
    print(f"   Edges:   {len(edges_df):>10,}")
    print(f"   KV:      {len(kv_df):>10,}")
    print(f"   Sources: {len(sources_df):>10,}")

    # Verify edges.csv has 'relation' column
    if "relation" not in edges_df.columns:
        raise ValueError(
            "edges.csv must have a 'relation' column for relation_type labels.\n"
            f"Found columns: {list(edges_df.columns)}"
        )
    rel_dist = edges_df["relation"].value_counts()
    print(f"\n   Edge relation distribution:")
    for rel, cnt in rel_dist.items():
        print(f"      {rel:<20} {cnt:>8,}")

    return nodes_df, edges_df, kv_df, sources_df


# ═══════════════════════════════════════════════════════════════════════════
# 2. Build lookups
# ═══════════════════════════════════════════════════════════════════════════

def build_lookups(nodes_df, edges_df, kv_df, sources_df):
    """Build dicts/sets for sampling and feature computation."""
    print("[2/7] Building lookups...")

    # Node type and value maps (fall back to node_id if value missing)
    node_types: Dict[str, str] = dict(zip(nodes_df["node_id"], nodes_df["node_type"]))
    node_values: Dict[str, str] = {}
    for nid, val in zip(nodes_df["node_id"], nodes_df["value"].fillna("").astype(str)):
        node_values[nid] = val.strip() if val.strip() else str(nid)

    # Nodes grouped by type
    nodes_by_type: Dict[str, List[str]] = defaultdict(list)
    for nid, ntype in node_types.items():
        nodes_by_type[ntype].append(nid)

    # Adjacency (undirected)
    neighbors: Dict[str, Set[str]] = defaultdict(set)
    for src, dst in zip(edges_df["src_id"], edges_df["dst_id"]):
        neighbors[src].add(dst)
        neighbors[dst].add(src)

    # Degree
    src_counts = edges_df["src_id"].value_counts()
    dst_counts = edges_df["dst_id"].value_counts()
    degree: Dict[str, int] = (src_counts.add(dst_counts, fill_value=0)).astype(int).to_dict()

    # Existing edge set
    existing_edges: Set[Tuple[str, str]] = set(zip(edges_df["src_id"], edges_df["dst_id"]))

    # ── Edge relation lookup: (src_id, dst_id) → relation ────────────────
    edge_relations: Dict[Tuple[str, str], str] = {}
    for src, rel, dst in zip(edges_df["src_id"], edges_df["relation"], edges_df["dst_id"]):
        edge_relations[(src, dst)] = rel
    print(f"   Edge relations mapped: {len(edge_relations):,}")

    # Check for nodes in edges that aren't in nodes.csv
    edge_node_ids = set(edges_df["src_id"]) | set(edges_df["dst_id"])
    known_node_ids = set(nodes_df["node_id"])
    orphan_ids = edge_node_ids - known_node_ids
    if orphan_ids:
        print(f"   ⚠️  {len(orphan_ids)} node(s) in edges.csv missing from nodes.csv")
        for oid in list(orphan_ids)[:5]:
            print(f"       e.g. {oid}")
    else:
        print(f"   ✅ All edge nodes found in nodes.csv")

    # Node sources
    node_sources: Dict[str, Set[str]] = defaultdict(set)
    if not sources_df.empty and "source" in sources_df.columns:
        for nid, src in zip(sources_df["node_id"], sources_df["source"]):
            node_sources[nid].add(src)

    all_sources = sorted(set(s for ss in node_sources.values() for s in ss))

    print(f"   Node types: {len(nodes_by_type)}")
    print(f"   Sources:    {all_sources}")
    for ntype in sorted(nodes_by_type.keys()):
        nids = nodes_by_type[ntype]
        degs = np.array([degree.get(n, 0) for n in nids])
        print(f"   {ntype:>15}: {len(nids):>7,} nodes, "
              f"deg median={np.median(degs):.0f}, mean={np.mean(degs):.0f}")

    return {
        "node_types": node_types,
        "node_values": node_values,
        "neighbors": neighbors,
        "degree": degree,
        "existing_edges": existing_edges,
        "edge_relations": edge_relations,
        "node_sources": node_sources,
        "all_sources": all_sources,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 3. Type-pair discovery
# ═══════════════════════════════════════════════════════════════════════════

def discover_type_pairs(positive_edges, node_types):
    """Find all (src_type, dst_type) pairs from edges."""
    type_pairs = defaultdict(int)
    for src, dst in positive_edges:
        st = node_types.get(src, "unknown")
        dt = node_types.get(dst, "unknown")
        type_pairs[(st, dt)] += 1
    return dict(type_pairs)


# ═══════════════════════════════════════════════════════════════════════════
# 4. Vectorized feature computation
# ═══════════════════════════════════════════════════════════════════════════

def compute_features_vectorized(
    src_ids: np.ndarray,
    dst_ids: np.ndarray,
    lookups: dict,
    flags: dict,
    train_nbrs: Optional[Dict] = None,
    train_deg: Optional[Dict] = None,
    type_pair_density: Optional[Dict] = None,
) -> pd.DataFrame:
    """
    Compute all features for all samples in bulk using vectorized operations.

    ~100-200× faster than the per-row Python loop for 4M+ samples.

    train_nbrs / train_deg:
        If provided, Jaccard, Adamic-Adar, degree, and common_neighbours are
        computed from this training-only adjacency (no test leakage).
        If None, falls back to lookups["neighbors"] / lookups["degree"]
        (full-graph — only acceptable when split info is unavailable).

    type_pair_density:
        Dict mapping (src_type, dst_type) → float density computed from
        training edges.  Used for the type_pair_density feature.
    """
    import time as _time
    t0 = _time.perf_counter()
    n = len(src_ids)

    nt = lookups["node_types"]
    nv = lookups["node_values"]
    ns = lookups["node_sources"]
    all_srcs = lookups["all_sources"]

    # Use train-only adjacency when available (no leakage), else full-graph
    nbrs_for_struct = train_nbrs if train_nbrs is not None else lookups["neighbors"]
    deg_for_struct  = train_deg  if train_deg  is not None else lookups["degree"]
    leakage_note = "train-only" if train_nbrs is not None else "full-graph (leakage)"
    print(f"   Vectorizing {n:,} samples (structural features: {leakage_note})...")

    # ── UI columns (vectorized dict lookup via pd.Series.map) ─────────────
    src_series = pd.Series(src_ids)
    dst_series = pd.Series(dst_ids)

    result = pd.DataFrame({
        "src_id": src_ids,
        "src_type": src_series.map(nt).fillna("unknown"),
        "src_value": src_series.map(nv).fillna(""),
        "dst_id": dst_ids,
        "dst_type": dst_series.map(nt).fillna("unknown"),
        "dst_value": dst_series.map(nv).fillna(""),
    })
    print(f"     UI columns: {_time.perf_counter() - t0:.1f}s")

    # ── Degree features (train-only adjacency) ────────────────────────────
    if flags.get("degree", True):
        result["src_degree"] = src_series.map(deg_for_struct).fillna(0).astype(int)
        result["dst_degree"] = dst_series.map(deg_for_struct).fillna(0).astype(int)
        print(f"     Degree features: {_time.perf_counter() - t0:.1f}s")

    # ── Source features ───────────────────────────────────────────────────
    if flags.get("source", True):
        # Pre-build per-source membership sets for O(1) lookup
        source_node_sets = {s: set() for s in all_srcs}
        for nid, srcs in ns.items():
            for s in srcs:
                if s in source_node_sets:
                    source_node_sets[s].add(nid)

        for s in all_srcs:
            s_set = source_node_sets[s]
            result[f"src_from_{s}"] = np.array(
                [1 if sid in s_set else 0 for sid in src_ids], dtype=np.int8
            )
            result[f"dst_from_{s}"] = np.array(
                [1 if did in s_set else 0 for did in dst_ids], dtype=np.int8
            )

        # shared_sources: count how many sources both endpoints share
        shared = np.zeros(n, dtype=np.int8)
        for s in all_srcs:
            shared += (result[f"src_from_{s}"].values & result[f"dst_from_{s}"].values).astype(np.int8)
        result["shared_sources"] = shared
        print(f"     Source features: {_time.perf_counter() - t0:.1f}s")

    # ── Structural features (train-only adjacency — no leakage) ──────────
    if flags.get("structural", True):
        # Pre-compute inverse log degree for Adamic-Adar
        inv_log_deg = {}
        for node, d in deg_for_struct.items():
            if d > 1:
                inv_log_deg[node] = 1.0 / math.log(d)

        jaccard_arr   = np.zeros(n, dtype=np.float32)
        aa_arr        = np.zeros(n, dtype=np.float32)
        common_n_arr  = np.zeros(n, dtype=np.int32)

        chunk_size = 500_000
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            for i in range(start, end):
                src_n = nbrs_for_struct.get(src_ids[i], set())
                dst_n = nbrs_for_struct.get(dst_ids[i], set())

                if not src_n and not dst_n:
                    continue

                common = src_n & dst_n
                n_common = len(common)
                union_len = len(src_n) + len(dst_n) - n_common

                common_n_arr[i] = n_common

                if union_len > 0:
                    jaccard_arr[i] = n_common / union_len

                if n_common > 0:
                    aa_sum = 0.0
                    for z in common:
                        aa_sum += inv_log_deg.get(z, 0.0)
                    aa_arr[i] = aa_sum

            print(f"     Structural features: {end:,}/{n:,} "
                  f"({_time.perf_counter() - t0:.1f}s)")

        result["jaccard_index"]    = jaccard_arr
        result["adamic_adar"]      = aa_arr
        result["common_neighbours"] = common_n_arr

        # Log-transformed degree product for link prediction baseline feature
        src_deg_arr = result["src_degree"].values.astype(np.float32) \
            if "src_degree" in result.columns \
            else np.array([deg_for_struct.get(s, 0) for s in src_ids], dtype=np.float32)
        dst_deg_arr = result["dst_degree"].values.astype(np.float32) \
            if "dst_degree" in result.columns \
            else np.array([deg_for_struct.get(d, 0) for d in dst_ids], dtype=np.float32)
        result["log_degree_product"] = np.log1p(src_deg_arr * dst_deg_arr)

        # ── Type-pair density feature ──────────────────────────────────────
        # Fraction of all possible (src_type, dst_type) node pairs that
        # actually have an edge in the training graph.  Computed once upstream
        # and passed in; values fall back to 0 for unseen type-pairs.
        if type_pair_density is not None:
            tp_dens_arr = np.zeros(n, dtype=np.float32)
            src_types_arr = result["src_type"].values
            dst_types_arr = result["dst_type"].values
            for i in range(n):
                tp_dens_arr[i] = type_pair_density.get(
                    (src_types_arr[i], dst_types_arr[i]), 0.0
                )
            result["type_pair_density"] = tp_dens_arr
        else:
            result["type_pair_density"] = 0.0

        print(f"     Structural+density features: {_time.perf_counter() - t0:.1f}s")

    # ── Value-pattern features ────────────────────────────────────────────
    if flags.get("value_pattern", True):
        def _is_hash(v: str) -> bool:
            """MD5/SHA1/SHA256 detection."""
            if not v:
                return False
            v_stripped = v.strip().lower()
            if len(v_stripped) not in (32, 40, 64):
                return False
            return all(c in "0123456789abcdef" for c in v_stripped)

        # Vectorized over values
        src_vals = result["src_value"].astype(str).values
        dst_vals = result["dst_value"].astype(str).values

        result["src_has_dot"]   = np.array([1 if "." in v else 0 for v in src_vals], dtype=np.int8)
        result["src_has_colon"] = np.array([1 if ":" in v else 0 for v in src_vals], dtype=np.int8)
        result["src_has_slash"] = np.array([1 if "/" in v else 0 for v in src_vals], dtype=np.int8)
        result["src_is_hash"]   = np.array([1 if _is_hash(v) else 0 for v in src_vals], dtype=np.int8)

        result["dst_has_dot"]   = np.array([1 if "." in v else 0 for v in dst_vals], dtype=np.int8)
        result["dst_has_colon"] = np.array([1 if ":" in v else 0 for v in dst_vals], dtype=np.int8)
        result["dst_has_slash"] = np.array([1 if "/" in v else 0 for v in dst_vals], dtype=np.int8)
        result["dst_is_hash"]   = np.array([1 if _is_hash(v) else 0 for v in dst_vals], dtype=np.int8)

        # value_substring: 1 when one node value is a substring of the other.
        # Fires on URL containing its domain or a download URL whose path
        # contains the hash it delivers.
        vs_arr = np.zeros(n, dtype=np.int8)
        for i in range(n):
            a = src_vals[i].strip().lower()
            b = dst_vals[i].strip().lower()
            if a and b and (a in b or b in a) and a != b:
                vs_arr[i] = 1
        result["value_substring"] = vs_arr

        print(f"     Value-pattern features: {_time.perf_counter() - t0:.1f}s")

    print(f"   Total feature time: {_time.perf_counter() - t0:.1f}s")
    return result


# ═══════════════════════════════════════════════════════════════════════════
# 5. JSON export
# ═══════════════════════════════════════════════════════════════════════════

def export_json(df: pd.DataFrame, output_path: Path):
    """
    Export dataset as JSON with dataset metadata and per-sample rows.

    The flat CSV dataset always exports metadata so downstream tooling can
    introspect class vocabularies, feature names, and split counts without
    re-parsing the CSV.
    """
    label_cols = ["type_pair", "relation_type"]
    feature_cols = [c for c in df.columns
                    if c not in {"src_id", "src_type", "src_value",
                                 "dst_id", "dst_type", "dst_value",
                                 "split"} | set(label_cols)]

    # Class vocabularies (sorted for determinism)
    tp_classes = sorted(df["type_pair"].unique().tolist())
    rel_classes = sorted(df["relation_type"].unique().tolist())

    # Split counts (if split column exists)
    split_counts: Dict[str, int] = {}
    if "split" in df.columns:
        for split_name in ["train", "val", "test"]:
            split_counts[split_name] = int((df["split"] == split_name).sum())

    meta = {
        "task": "multi_output_link_prediction",
        "num_samples": len(df),
        "num_features": len(feature_cols),
        "feature_names": feature_cols,
        "classes": {
            "type_pair":     tp_classes,
            "relation_type": rel_classes,
        },
        "split_counts": split_counts,
    }

    output_path.write_text(json.dumps(meta, indent=2))
    print(f"   JSON (metadata only): {output_path}")


# ═══════════════════════════════════════════════════════════════════════════
# 6. Main entry point
# ═══════════════════════════════════════════════════════════════════════════

def create_dataset(config: dict = None) -> Path:
    config = config or DEFAULT_CONFIG

    seed = config.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)

    unified_dir = Path(config["unified_dir"])
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MULTI-OUTPUT LINK PREDICTION DATASET — V7.3")
    print("(Type-Pair + Relation-Type, GNN-mirrored positives AND negatives)")
    print("MODE: Unified splits from gnn_splits.pt (required)")
    print("=" * 70)

    # ── Load full unified graph ───────────────────────────────────────────
    nodes_df_full, edges_df_full, kv_df_full, sources_df_full = load_graph(unified_dir)

    # ── V7.3: Load node set, positives AND negatives from gnn_splits.pt ──
    # Both positive and negative edges are pre-computed by create_gnn_dataset.py
    # so the flat CSV trains and evaluates on the exact same data as the GNN
    # tier — same train/val/test partitions, same negative samples, same
    # 1:1 pos-to-neg ratio.  Previously, only positives were shared while
    # negatives were re-sampled by a separate algorithm whose quota-based
    # bail-out produced a 1:0.99 ratio that did not match the GNN side.
    print("\n[2b/7] Loading node set, positives, and negatives from gnn_splits.pt...")
    gnn_splits = _load_gnn_splits(
        output_dir / "gnn_splits.pt", nodes_df_full, edges_df_full
    )

    if gnn_splits is None:
        raise FileNotFoundError(
            f"\n\n  ERROR: gnn_splits.pt not found or incomplete in {output_dir}.\n"
            f"  The flat CSV pipeline requires gnn_splits.pt with pre-computed\n"
            f"  positive AND negative edges so that all model tiers train and\n"
            f"  evaluate on identical data.  Run create_gnn_dataset.py FIRST\n"
            f"  (V2 or later), then re-run this script.\n"
        )

    connected_node_ids = set(gnn_splits["node_ids"])
    print(f"  Subsetting to connected nodes from gnn_splits.pt: "
          f"{len(connected_node_ids):,}")

    # Subset all tables to the connected node set.  kv_df and sources_df
    # must also be subsetted so lookups don't include orphan metadata.
    nodes_df = nodes_df_full[nodes_df_full["node_id"].isin(connected_node_ids)].reset_index(drop=True)
    edges_df = edges_df_full[
        edges_df_full["src_id"].isin(connected_node_ids)
        & edges_df_full["dst_id"].isin(connected_node_ids)
    ].reset_index(drop=True)
    if kv_df_full is not None and len(kv_df_full) > 0:
        kv_df = kv_df_full[kv_df_full["node_id"].isin(connected_node_ids)].reset_index(drop=True)
    else:
        kv_df = pd.DataFrame()
    if sources_df_full is not None and len(sources_df_full) > 0:
        sources_df = sources_df_full[sources_df_full["node_id"].isin(connected_node_ids)].reset_index(drop=True)
    else:
        sources_df = pd.DataFrame()

    print(f"  After subsetting: {len(nodes_df):,} nodes, {len(edges_df):,} edges")

    lookups = build_lookups(nodes_df, edges_df, kv_df, sources_df)

    # ── Collect positives and negatives directly from gnn_splits.pt ───────
    # The GNN pipeline applies the min-type-pair filter and pre-computes
    # negatives, so all sample selection is already done.  This script only
    # needs to materialise them as (src, dst) pairs and compute features.
    print("[3/7] Collecting positives and negatives from gnn_splits.pt...")
    positives: List[Tuple[str, str]] = []
    negatives: List[Tuple[str, str]] = []
    for split_name in ["train", "val", "test"]:
        for s_id, d_id, _rel in gnn_splits["positives"][split_name]:
            positives.append((s_id, d_id))
        negatives.extend(gnn_splits["negatives"][split_name])
    pos_to_neg = (len(negatives) / len(positives)) if positives else 0.0
    print(f"   Positives: {len(positives):,}  Negatives: {len(negatives):,}  "
          f"(neg:pos ratio = {pos_to_neg:.4f})")

    # Verify type-pair distribution matches what we expect
    type_pairs = discover_type_pairs(positives, lookups["node_types"])
    print(f"   Type-pairs found: {len(type_pairs)}")
    for (st, dt), cnt in sorted(type_pairs.items(), key=lambda x: -x[1])[:10]:
        print(f"      {st}→{dt}: {cnt:,}")

    # Note: micro-class filtering is applied by the GNN pipeline — we do
    # NOT filter here (doing so would cause split drift).  Print a soft
    # warning if any type-pair is below the configured minimum, in case the
    # min_type_pair_samples values diverge between pipelines.
    min_tp = config.get("min_type_pair_samples", 100)
    below_thresh = {tp: c for tp, c in type_pairs.items() if c < min_tp}
    if below_thresh:
        print(f"\n   WARNING: {len(below_thresh)} type-pair(s) below "
              f"--min-type-pair-samples {min_tp} made it past the GNN filter. "
              f"This usually means the two pipelines are configured with "
              f"different thresholds.  Kept as-is to preserve split alignment.")
        for (st, dt), cnt in sorted(below_thresh.items(), key=lambda x: x[1]):
            print(f"      {st}→{dt}: {cnt}")

    # ── Compute features ──────────────────────────────────────────────────
    print("\n[4/7] Computing features...")
    flags = config.get("features", {})
    node_types = lookups["node_types"]
    edge_relations = lookups["edge_relations"]
    node_values = lookups["node_values"]

    all_samples = (
        [(s, d, "positive") for s, d in positives]
        + [(s, d, "negative") for s, d in negatives]
    )
    random.shuffle(all_samples)

    # Extract arrays for vectorized computation
    src_ids = np.array([s for s, d, k in all_samples], dtype=object)
    dst_ids = np.array([d for s, d, k in all_samples], dtype=object)
    sample_kinds = np.array([k for s, d, k in all_samples])

    # ── Build train-only adjacency for structural features ─────────────────
    # gnn_splits is always available, so we always use exact train edges.
    train_nbrs: Dict[str, set] = defaultdict(set)
    train_deg: Dict[str, int] = defaultdict(int)
    type_pair_density: Dict[tuple, float] = {}

    print("   Building train-only adjacency from gnn_splits train edges...")
    train_pos_list = gnn_splits["positives"]["train"]  # list of (src_id, dst_id, relation)
    for src_id, dst_id, *_ in train_pos_list:
        train_nbrs[src_id].add(dst_id)
        train_nbrs[dst_id].add(src_id)
        train_deg[src_id] += 1
        train_deg[dst_id] += 1
    print(f"   Train adjacency: {len(train_pos_list):,} edges")

    # Compute type-pair density from train edges only
    tp_train_counts: Dict[tuple, int] = defaultdict(int)
    for src_id, dst_id, *_ in train_pos_list:
        st = node_types.get(src_id, "unknown")
        dt = node_types.get(dst_id, "unknown")
        tp_train_counts[(st, dt)] += 1

    nodes_by_type_count: Dict[str, int] = defaultdict(int)
    for ntype in node_types.values():
        nodes_by_type_count[ntype] += 1

    for (st, dt), n_edges in tp_train_counts.items():
        denom = nodes_by_type_count.get(st, 0) * nodes_by_type_count.get(dt, 0)
        type_pair_density[(st, dt)] = (n_edges / denom) if denom > 0 else 0.0

    df = compute_features_vectorized(
        src_ids, dst_ids, lookups, flags,
        train_nbrs=dict(train_nbrs),
        train_deg=dict(train_deg),
        type_pair_density=type_pair_density,
    )

    # ── Labels ────────────────────────────────────────────────────────────
    print("\n[5/7] Assigning labels...")
    df["type_pair"] = [NO_EDGE_LABEL] * len(df)
    df["relation_type"] = [NO_EDGE_LABEL] * len(df)

    unknown_relation_count = 0
    for i, (sid, did, kind) in enumerate(zip(src_ids, dst_ids, sample_kinds)):
        if kind == "positive":
            st = node_types.get(sid, "unknown")
            dt = node_types.get(did, "unknown")
            df.at[i, "type_pair"] = f"{st}\u2192{dt}"

            rel = edge_relations.get((sid, did), None)
            if rel is not None:
                df.at[i, "relation_type"] = rel
            else:
                unknown_relation_count += 1

    if unknown_relation_count > 0:
        print(f"   ⚠️  {unknown_relation_count} positive samples with UNKNOWN relation_type")

    # ── Attach GNN-unified split column ──────────────────────────────────
    # Every positive AND negative edge is tagged with the exact split it
    # was assigned in gnn_splits.pt, so all model families train and evaluate
    # on identical edges in identical partitions.  No proportional reassignment.
    pos_split_map: Dict[Tuple[str, str], str] = {}
    neg_split_map: Dict[Tuple[str, str], str] = {}
    for split_name in ["train", "val", "test"]:
        for s_id, d_id, _rel in gnn_splits["positives"][split_name]:
            pos_split_map[(s_id, d_id)] = split_name
        for s_id, d_id in gnn_splits["negatives"][split_name]:
            neg_split_map[(s_id, d_id)] = split_name

    split_col: List[str] = []
    unmapped = 0
    for i in range(len(df)):
        s_id = src_ids[i]
        d_id = dst_ids[i]
        if sample_kinds[i] == "positive":
            sp = pos_split_map.get((s_id, d_id))
        else:
            sp = neg_split_map.get((s_id, d_id))
        if sp is None:
            sp = "train"
            unmapped += 1
        split_col.append(sp)
    df["split"] = split_col

    if unmapped:
        print(f"   ⚠️  {unmapped} edges could not be mapped to a split and "
              f"defaulted to 'train' (this should be 0 if gnn_splits.pt "
              f"matches the loaded data exactly).")

    n_train = split_col.count("train")
    n_val   = split_col.count("val")
    n_test  = split_col.count("test")
    print(f"   [unified splits] 'split' column written: "
          f"train={n_train:,}  val={n_val:,}  test={n_test:,}")
    print(f"   Classical ML / DL loaders should split on this column "
          f"instead of using sklearn train_test_split.")

    # ── Reorder columns ─────────────────────────────────────────────────────
    ui_cols = ["src_id", "src_type", "src_value", "dst_id", "dst_type", "dst_value"]
    label_cols = ["type_pair", "relation_type"]
    meta_cols  = ["split"]
    feature_cols = sorted(
        [c for c in df.columns if c not in set(ui_cols) | set(label_cols) | set(meta_cols)]
    )
    df = df[ui_cols + feature_cols + label_cols + meta_cols]

    # ── Save CSV ──────────────────────────────────────────────────────────
    print("[6/7] Saving CSV...")
    csv_path = output_dir / config["output_filename"]
    df.to_csv(csv_path, index=False)
    csv_mb = csv_path.stat().st_size / (1024 * 1024)
    print(f"   CSV: {csv_path} ({csv_mb:.1f} MB)")

    # ── Save JSON ─────────────────────────────────────────────────────────
    json_filename = config.get("json_filename")
    if json_filename:
        print("   Exporting JSON...")
        json_path = output_dir / json_filename
        export_json(df, json_path)
    else:
        json_path = None

    # ── Verification report ───────────────────────────────────────────────
    print()
    print("[7/7] Verification report")
    print("=" * 70)
    print(f"   Output CSV:  {csv_path}")
    if json_path:
        print(f"   Output JSON: {json_path}")
    print(f"   Total rows:  {len(df):,}")

    pos_df = df[df["type_pair"] != NO_EDGE_LABEL]
    neg_df = df[df["type_pair"] == NO_EDGE_LABEL]
    print(f"   Positive:    {len(pos_df):,}")
    print(f"   Negative:    {len(neg_df):,}")
    print(f"   Columns:     {len(df.columns)}")
    print()

    # type_pair distribution
    print("   --- type_pair Distribution ---")
    tp_counts = df["type_pair"].value_counts()
    for tp, count in tp_counts.items():
        pct = 100 * count / len(df)
        print(f"   {tp:<30} {count:>8,}  ({pct:5.1f}%)")
    print(f"   {'TOTAL':<30} {len(df):>8,}")
    print()

    # relation_type distribution
    print("   --- relation_type Distribution ---")
    rel_counts = df["relation_type"].value_counts()
    for rel, count in rel_counts.items():
        pct = 100 * count / len(df)
        print(f"   {rel:<25} {count:>8,}  ({pct:5.1f}%)")
    print()

    # Cross-tabulation
    print("   --- type_pair × relation_type Cross-Tab ---")
    cross_tab = pd.crosstab(df["type_pair"], df["relation_type"])
    print(cross_tab.to_string())
    print()

    # Leakage check
    print("   --- Leakage Check ---")
    checks = [
        ("shared_sources", "mean"),
        ("src_degree", "median"),
        ("dst_degree", "median"),
    ]
    for col, agg in checks:
        if col not in df.columns:
            continue
        if agg == "median":
            pm = pos_df[col].median()
            nm = neg_df[col].median()
        else:
            pm = pos_df[col].mean()
            nm = neg_df[col].mean()
        ratio = pm / nm if nm > 0 else float("inf")
        if ratio > 3 or ratio < 0.33:
            flag = "\U0001f534"  # red
        elif ratio > 1.5 or ratio < 0.67:
            flag = "\U0001f7e1"  # yellow
        else:
            flag = "\u2705"  # green
        print(f"   {flag} {col} ({agg}): pos={pm:.1f}, neg={nm:.1f}, ratio={ratio:.2f}x")

    # Type-pair match
    print()
    print("   --- Type-Pair Match ---")
    for lbl, name in [("positive", "pos"), ("no_edge", "neg")]:
        if lbl == "positive":
            sub = pos_df
        else:
            sub = neg_df
        top = (
            sub.groupby(["src_type", "dst_type"])
            .size()
            .sort_values(ascending=False)
            .head(3)
        )
        pairs_str = ", ".join(f"{st}\u2192{dt}:{c}" for (st, dt), c in top.items())
        print(f"   {name}: {pairs_str}")

    # Checklist
    print()
    print("   --- Validation Checklist ---")
    pos_valid = all(lbl != NO_EDGE_LABEL for lbl in pos_df["type_pair"])
    print(f"   {'✅' if pos_valid else '❌'} All positives have type-pair labels")

    neg_valid = all(lbl == NO_EDGE_LABEL for lbl in neg_df["type_pair"])
    print(f"   {'✅' if neg_valid else '❌'} All negatives have 'no_edge' type_pair")

    neg_rel_valid = all(lbl == NO_EDGE_LABEL for lbl in neg_df["relation_type"])
    print(f"   {'✅' if neg_rel_valid else '❌'} All negatives have 'no_edge' relation_type")

    pos_rel_valid = all(lbl != NO_EDGE_LABEL for lbl in pos_df["relation_type"])
    print(f"   {'✅' if pos_rel_valid else '⚠️ '} All positives have valid relation_type")

    n_dups = df.duplicated(subset=["src_id", "dst_id"]).sum()
    print(f"   {'✅' if n_dups == 0 else '⚠️ '} Duplicate rows: {n_dups}")

    neg_edge_tuples = set(zip(neg_df["src_id"], neg_df["dst_id"]))
    neg_in_edges = len(neg_edge_tuples & lookups["existing_edges"])
    print(f"   {'✅' if neg_in_edges == 0 else '❌'} Negatives in edge set: {neg_in_edges}")

    # Detailed value check: NaN, empty string, or whitespace-only
    src_nan = df["src_value"].isna().sum()
    dst_nan = df["dst_value"].isna().sum()
    src_empty = ((df["src_value"].fillna("").astype(str).str.strip()) == "").sum()
    dst_empty = ((df["dst_value"].fillna("").astype(str).str.strip()) == "").sum()
    has_values = (src_empty == 0 and dst_empty == 0)
    if has_values:
        print(f"   ✅ All src_value/dst_value populated")
    else:
        print(f"   ⚠️  src_value: {src_nan} NaN, {src_empty - src_nan} empty")
        print(f"   ⚠️  dst_value: {dst_nan} NaN, {dst_empty - dst_nan} empty")
        # Show which node types have missing values
        missing_src = df[df["src_value"].fillna("").astype(str).str.strip() == ""]
        missing_dst = df[df["dst_value"].fillna("").astype(str).str.strip() == ""]
        if len(missing_src) > 0:
            print(f"       src missing by type: {missing_src['src_type'].value_counts().to_dict()}")
        if len(missing_dst) > 0:
            print(f"       dst missing by type: {missing_dst['dst_type'].value_counts().to_dict()}")

    print()
    return csv_path


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Multi-output link prediction dataset V7.2 "
                    "(GNN-mirrored via gnn_splits.pt)"
    )
    parser.add_argument("--unified-dir", type=str, default=None,
                        help="Path to unified graph CSVs")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for CSV and JSON")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-degree", action="store_true",
                        help="Exclude degree features (ablation)")
    parser.add_argument("--no-source", action="store_true",
                        help="Exclude source features (ablation)")
    parser.add_argument("--no-structural", action="store_true",
                        help="Exclude Jaccard + Adamic-Adar structural features. "
                             "Produces a data-leakage-free dataset for ablation studies.")
    parser.add_argument("--no-value-pattern", action="store_true",
                        help="Exclude value-pattern features (ablation)")

    # Back-compat: these flags are accepted but ignored.  Dataset size is
    # now controlled exclusively via create_gnn_dataset.py --max-edges.
    parser.add_argument("--max-samples", type=int, default=None,
                        help="[deprecated in V7.2] ignored. Size is controlled "
                             "via create_gnn_dataset.py --max-edges.")
    parser.add_argument("--max-nodes", type=int, default=0,
                        help="[deprecated in V7.2] ignored. Size is controlled "
                             "via create_gnn_dataset.py --max-edges.")
    parser.add_argument("--min-type-pair-samples", type=int, default=None,
                        help="Soft warning threshold for type-pairs below this "
                             "count (default: 100).  Filtering is applied by "
                             "the GNN pipeline, not here.")

    args = parser.parse_args()

    if args.max_samples is not None or args.max_nodes > 0:
        print(f"[WARNING] --max-samples and --max-nodes are deprecated in V7.2 "
              f"and will be ignored.  Control dataset size via "
              f"create_gnn_dataset.py --max-edges.")

    config = dict(DEFAULT_CONFIG)
    config["features"] = dict(DEFAULT_CONFIG["features"])

    if args.unified_dir:
        config["unified_dir"] = args.unified_dir
    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.min_type_pair_samples is not None:
        config["min_type_pair_samples"] = args.min_type_pair_samples
    config["seed"] = args.seed
    # from_gnn_splits is always True (set in DEFAULT_CONFIG)
    config["features"]["degree"] = not args.no_degree
    config["features"]["source"] = not args.no_source
    config["features"]["structural"] = not args.no_structural
    config["features"]["value_pattern"] = not args.no_value_pattern

    # Ablation suffix — appended to output filename so runs don't overwrite each other
    suffixes = []
    if args.no_degree:
        suffixes.append("no_deg")
    if args.no_source:
        suffixes.append("no_src")
    if args.no_structural:
        suffixes.append("no_struct")
    if args.no_value_pattern:
        suffixes.append("no_vp")
    if suffixes:
        tag = "_".join(suffixes)
        config["output_filename"] = f"multiclass_link_prediction_{tag}.csv"
        config["json_filename"] = f"multiclass_link_prediction_{tag}.json"

    create_dataset(config)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()