"""
splits_loader.py — Per-client edge slicing for federated CTI-GNN.

Single responsibility: take the precomputed centralized data dict (the
output of ml.models.GNN.data.precompute_training_data) and slice the
TRAINING edges across N clients by ratio. Validation and test stay
shared — every client sees the same val/test sets.

This is the ONLY divergence between the centralized and federated
data paths. Everything else — feature matrix x, label mappings, edge
features, negatives, vocabulary — is taken from the centralized
precompute output unchanged. The federated pipeline therefore trains
and evaluates on exactly the same data tensors as centralized.

Positives and negatives are sliced INDEPENDENTLY using the same
client_ratios. The centralized pipeline treats them as independent
tensors in the loss (they need not be 1:1 paired — the upstream
debiased sampler may produce slightly fewer negatives if the
constraint set is exhausted), and the federated pipeline mirrors
that semantics exactly. Each client therefore preserves the global
neg/pos ratio.

Usage in train_federated.py:

    from ml.models.GNN.data import (
        load_graph_cache, precompute_training_data,
    )
    from ml.models.federated.splits_loader import slice_train_across_clients

    data       = load_graph_cache(max_nodes, seed)
    precomputed = precompute_training_data(data, config)   # SAME as centralized
    client_slices = slice_train_across_clients(
        precomputed,
        client_ratios=[0.5, 0.33, 0.15, 0.02],
        seed=config.seed,
    )
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch


# Positive-side training tensors (parallel to train_ei)
_POS_TRAIN_KEYS = [
    "train_ei",         # edge_index (2, N_pos_client)
    "train_et",         # edge_type  (N_pos_client,)
    "train_pos_tp",
    "train_pos_rel",
    "train_pos_ef",     # optional edge features
]

# Negative-side training tensors (parallel to train_neg_ei; sliced
# independently of positives — see module docstring).
_NEG_TRAIN_KEYS = [
    "train_neg_ei",
    "train_neg_tp",
    "train_neg_rel",
    "train_neg_ef",     # optional edge features
]

# Tensor names that are SHARED across all clients
_SHARED_TENSOR_KEYS = [
    "x",                # global feature matrix [N_nodes, in_channels]
    "val_ei", "val_et", "val_neg_ei",
    "val_pos_tp", "val_pos_rel", "val_neg_tp", "val_neg_rel",
    "val_pos_ef", "val_neg_ef",
    "test_ei", "test_et", "test_neg_ei",
    "test_pos_tp", "test_pos_rel", "test_neg_tp", "test_neg_rel",
    "test_pos_ef", "test_neg_ef",
]


def slice_train_across_clients(
    precomputed: Dict,
    client_ratios: Optional[List[float]] = None,
    num_clients: Optional[int] = None,
    seed: int = 42,
) -> List[Dict]:
    """
    Split centralized training data across federated clients.

    Positives and negatives are independently shuffled and partitioned
    by the same client_ratios. They are NOT required to be 1:1 paired —
    the upstream debiased sampler may produce slightly fewer negatives
    than positives when its constraint set is exhausted, and the
    centralized pipeline handles that fine.

    Validation and test tensors are NOT sliced — the returned client
    dicts share references to the full val/test tensors so that every
    client evaluates on the same data, mirroring centralized evaluation.

    The feature matrix ``x`` is also shared (single global tensor),
    matching centralized which uses one feature matrix throughout.

    Parameters
    ----------
    precomputed : dict
        Output of ``ml.models.GNN.data.precompute_training_data``. Must
        contain at least: x, train_ei, train_et, train_neg_ei,
        train_pos_tp, train_pos_rel, train_neg_tp, train_neg_rel,
        and the matching val/test tensors.
    client_ratios : list[float] | None
        Relative training-edge share per client. Normalised to sum to 1.
        If None, equal split is used.
    num_clients : int | None
        Required when ``client_ratios`` is None. Ignored otherwise.
    seed : int
        Permutation seed.

    Returns
    -------
    list[dict]
        One dict per client. Each dict has the keys in
        ``_POS_TRAIN_KEYS`` + ``_NEG_TRAIN_KEYS`` (sliced) plus
        ``_SHARED_TENSOR_KEYS`` (full tensors), plus ``client_id``,
        ``client_ratio``, ``num_train_edges`` (positives), and
        ``num_train_negatives``.
    """
    # Resolve client count + ratios
    if client_ratios is None:
        if num_clients is None:
            raise ValueError("Provide either client_ratios or num_clients.")
        client_ratios = [1.0 / num_clients] * num_clients
    else:
        if num_clients is not None and len(client_ratios) != num_clients:
            raise ValueError(
                f"client_ratios length {len(client_ratios)} != num_clients {num_clients}"
            )

    ratios = np.asarray(client_ratios, dtype=np.float64)
    if (ratios < 0).any():
        raise ValueError(f"client_ratios must be non-negative; got {client_ratios}")
    ratios = ratios / ratios.sum()
    n_clients = len(ratios)

    # Sanity
    if "train_ei" not in precomputed:
        raise KeyError("precomputed dict missing 'train_ei'")
    if "train_neg_ei" not in precomputed:
        raise KeyError("precomputed dict missing 'train_neg_ei'")

    n_pos = precomputed["train_ei"].shape[1]
    n_neg = precomputed["train_neg_ei"].shape[1]

    # Independent shuffles for positives and negatives. Different RNG
    # streams (seed vs seed+1) so the two permutations don't alias.
    rng_pos = np.random.RandomState(seed)
    rng_neg = np.random.RandomState(seed + 1)
    perm_pos = torch.from_numpy(rng_pos.permutation(n_pos).astype(np.int64))
    perm_neg = torch.from_numpy(rng_neg.permutation(n_neg).astype(np.int64))

    sizes_pos = (ratios * n_pos).astype(np.int64)
    sizes_pos[-1] = n_pos - sizes_pos[:-1].sum()  # remainder to last client

    sizes_neg = (ratios * n_neg).astype(np.int64)
    sizes_neg[-1] = n_neg - sizes_neg[:-1].sum()  # remainder to last client

    # Build per-client dicts
    clients: List[Dict] = []
    start_pos = 0
    start_neg = 0
    for cid in range(n_clients):
        end_pos = start_pos + int(sizes_pos[cid])
        end_neg = start_neg + int(sizes_neg[cid])
        idx_pos = perm_pos[start_pos:end_pos]
        idx_neg = perm_neg[start_neg:end_neg]
        start_pos = end_pos
        start_neg = end_neg

        client_dict: Dict = {
            "client_id": cid,
            "client_ratio": float(ratios[cid]),
            # num_train_edges = positives count; used for FedAvg
            # client weighting and for parity with the centralized
            # convention where "training edges" means positives.
            "num_train_edges": int(sizes_pos[cid]),
            "num_train_negatives": int(sizes_neg[cid]),
        }

        # Positive-side sliced tensors
        for k in _POS_TRAIN_KEYS:
            t = precomputed.get(k)
            if t is None:
                continue
            if k.endswith("_ei"):           # 2 x N tensor
                client_dict[k] = t[:, idx_pos].clone()
            else:                            # 1-D or N x F tensor
                client_dict[k] = t[idx_pos].clone()

        # Negative-side sliced tensors
        for k in _NEG_TRAIN_KEYS:
            t = precomputed.get(k)
            if t is None:
                continue
            if k.endswith("_ei"):           # 2 x N tensor
                client_dict[k] = t[:, idx_neg].clone()
            else:                            # 1-D or N x F tensor
                client_dict[k] = t[idx_neg].clone()

        # Shared tensors — share references (do NOT clone — large memory)
        for k in _SHARED_TENSOR_KEYS:
            t = precomputed.get(k)
            if t is not None:
                client_dict[k] = t

        clients.append(client_dict)

    return clients


def summarise_partition(client_slices: List[Dict]) -> str:
    """Return a human-readable summary line per client (for logging)."""
    n_total_pos = sum(c["num_train_edges"] for c in client_slices)
    n_total_neg = sum(c.get("num_train_negatives", 0) for c in client_slices)
    lines = []
    for c in client_slices:
        pct_pos = 100.0 * c["num_train_edges"] / n_total_pos if n_total_pos else 0.0
        n_neg = c.get("num_train_negatives", 0)
        lines.append(
            f"  Client {c['client_id']}: {c['num_train_edges']:>7,} pos "
            f"({pct_pos:5.1f}%)  /  {n_neg:>7,} neg"
        )
    return "\n".join(lines)