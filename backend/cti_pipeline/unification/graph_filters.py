"""
graph_filters.py — Graph preprocessing utilities for the CTI GNN pipeline.

Provides `kcore_filter_edges`: an iterative k-core decomposition that
drops nodes with degree < k until every surviving node has degree >= k.
This is graph CONSTRUCTION, not split modification — every kept edge
then goes through the standard stratified train/val/test split with no
rescue or post-hoc movement.

Why k-core matters for transductive link prediction:
  At a clean random val_frac/test_frac split, P(a node has zero training
  edges) = (val_frac + test_frac)^k for a node of degree k.  On the CTI
  graph (avg degree ~2 after edge-first subsampling), most nodes have
  degree 1 and the per-node cold rate at 70/15/15 is 30%, producing
  ~95% cold-test-edge rate.  Forcing every node to degree >= 3 drops
  the per-node cold rate to 2.7% and the cold-test-edge rate below 10%.

References:
  Seidman, S. B. (1983). "Network structure and minimum degree."
    Social Networks 5(3), 269-287.
  Batagelj, V., & Zaveršnik, M. (2003). "An O(m) algorithm for cores
    decomposition of networks." arXiv:cs/0310049.

Dependencies: numpy, pandas.  No project-internal imports.
"""

from typing import Optional

import numpy as np
import pandas as pd


def kcore_filter_edges(
    edges_df: pd.DataFrame,
    k: int = 3,
    src_col: str = "src_id",
    dst_col: str = "dst_id",
    verbose: bool = True,
    max_iterations: int = 100,
) -> pd.DataFrame:
    """
    Iteratively drop edges incident to any node of degree < k until every
    surviving node has degree >= k (the standard k-core decomposition).

    Args:
        edges_df: DataFrame with src/dst columns (and any other edge columns
                  preserved on output).
        k:        minimum degree threshold (k=3 is the recommended default
                  for transductive link prediction at 70/15/15).  Set to
                  0 or 1 to disable; the function is a no-op in that case.
        src_col, dst_col: column names for source and destination node IDs.
        verbose:  print per-iteration progress.
        max_iterations: safety cap; the algorithm normally converges in
                        a handful of iterations.

    Returns:
        Filtered DataFrame with all original columns preserved.  May be
        empty if k is too high for the graph.
    """
    if k < 2:
        return edges_df.copy()

    if src_col not in edges_df.columns or dst_col not in edges_df.columns:
        raise ValueError(
            f"edges_df missing expected columns: '{src_col}' and '{dst_col}'. "
            f"Got: {list(edges_df.columns)}"
        )

    edges = edges_df.reset_index(drop=True).copy()
    iteration = 0

    while True:
        iteration += 1
        if iteration > max_iterations:
            if verbose:
                print(f"  [kcore k={k}] WARNING: hit max_iterations={max_iterations}; "
                      f"stopping with {len(edges):,} edges.")
            break

        # Degree count via numpy concat (faster than pd.concat on large frames)
        endpoints = np.concatenate([edges[src_col].values, edges[dst_col].values])
        if endpoints.size == 0:
            break
        unique, counts = np.unique(endpoints, return_counts=True)
        low_nodes = unique[counts < k]

        if len(low_nodes) == 0:
            if verbose:
                avg_deg = endpoints.size / len(unique)
                print(f"  [kcore k={k}] converged in {iteration} iter(s). "
                      f"{len(edges):,} edges, {len(unique):,} nodes, "
                      f"avg degree {avg_deg:.2f}.")
            break

        # Use raw values from low_nodes — node IDs may be strings
        # (e.g. "domain:abc123...") or ints; .isin() handles both.
        low_set = set(low_nodes.tolist())
        before = len(edges)
        mask = ~edges[src_col].isin(low_set) & ~edges[dst_col].isin(low_set)
        edges = edges[mask].reset_index(drop=True)
        dropped = before - len(edges)

        if verbose:
            print(f"  [kcore k={k}] iter {iteration}: dropped {dropped:,} edges "
                  f"(touched {len(low_nodes):,} low-degree nodes); "
                  f"{len(edges):,} edges remain")

        if len(edges) == 0:
            if verbose:
                print(f"  [kcore k={k}] all edges removed — k is too high for this graph.")
            break

    return edges


def report_degree_distribution(
    edges_df: pd.DataFrame,
    src_col: str = "src_id",
    dst_col: str = "dst_id",
) -> None:
    """Print a quick degree-distribution summary for the given edge set."""
    endpoints = np.concatenate([edges_df[src_col].values, edges_df[dst_col].values])
    unique, counts = np.unique(endpoints, return_counts=True)
    n_nodes = len(unique)
    if n_nodes == 0:
        print("  (no nodes in graph)")
        return
    print(f"  Nodes: {n_nodes:,}   Edges: {len(edges_df):,}   "
          f"Avg degree: {endpoints.size / n_nodes:.2f}")
    for d in (1, 2, 3, 5):
        n_at = int((counts == d).sum())
        print(f"    deg = {d}        : {n_at:>10,}  ({100 * n_at / n_nodes:5.1f}%)")
    for d in (5, 10, 50):
        n_ge = int((counts >= d).sum())
        print(f"    deg >= {d:<2}      : {n_ge:>10,}  ({100 * n_ge / n_nodes:5.1f}%)")
    print(f"    max degree    : {int(counts.max()):>10,}")
