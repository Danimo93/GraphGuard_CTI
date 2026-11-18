"""
shared.py — Shared Model & Feature Definitions
------------------------------------------------

Single source of truth for components used by BOTH centralized (train.py)
and federated (train_federated.py) pipelines:

- MultiOutputLinkPredictor: dual-head predictor (type_pair + relation_type)
- LinkPredictionModel: GNN encoder + predictor wrapper
- Value-pattern feature builders
- Edge feature computation (7 features, all computed from train edges only)
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Optional, Set

import pandas as pd
import numpy as np
import torch
import torch.nn as nn

# GNN encoder architectures
from ml.models.GNN.rgcn import RGCN
from ml.models.GNN.gat import GAT

try:
    from ml.models.GNN.graphsage import GraphSAGE
    HAS_GRAPHSAGE = True
except ImportError:
    GraphSAGE = None  # type: ignore
    HAS_GRAPHSAGE = False


# =============================================================================
# Vocabulary-Consistent Decoding
# =============================================================================

def apply_vocabulary_consistency(
    tp_preds: torch.Tensor,
    rel_preds: torch.Tensor,
    label_mappings: Dict,
) -> torch.Tensor:
    """
    Enforce CTI vocabulary constraint at inference time.

    The CTI relation vocabulary is structurally deterministic — each
    (src_type, dst_type) pair maps to exactly one relation in the converters
    (REPORTS, HOSTED_ON, DELIVERS, CLASSIFIED_AS, etc.). For any prediction
    the only valid relation labels are therefore {no_edge, R(tp_pred)},
    where R(.) is the deterministic mapping. The relation head occasionally
    picks a different real relation (e.g. predicts CLASSIFIED_AS for a
    (url, ipv4) pair whose only valid relation is HOSTED_ON), which is a
    self-contradiction with its own type_pair prediction.

    This helper enforces the constraint:
      * If rel_pred == no_edge: keep it (model says "fake edge" — valid)
      * Else:                   force rel_pred = R(tp_pred)

    The lookup R(.) lives in ``label_mappings["tp_to_rel"]`` as a list
    indexed by type_pair index. ``build_label_mappings`` populates it
    from the training edges.

    The rule applies symmetrically to centralized and federated pipelines —
    no retraining, no hyperparameters. Both pre- and post-consistency
    metrics should be reported.
    """
    no_edge_rel = label_mappings.get("relation_to_idx", {}).get("no_edge")
    tp_to_rel_arr = label_mappings.get("tp_to_rel")
    if no_edge_rel is None or tp_to_rel_arr is None:
        return rel_preds  # graceful no-op if mapping not built

    lookup = torch.as_tensor(tp_to_rel_arr,
                             dtype=rel_preds.dtype,
                             device=rel_preds.device)
    # Defensive bounds check: if a tp_pred is somehow out of range, leave it
    in_range = (tp_preds >= 0) & (tp_preds < lookup.numel())
    safe_tp = torch.where(in_range, tp_preds, torch.zeros_like(tp_preds))
    deterministic = lookup[safe_tp]

    # If rel_pred says "no_edge", keep it. Otherwise force the deterministic
    # relation for the predicted type_pair. Out-of-range tp falls through.
    no_edge_t = torch.tensor(no_edge_rel, dtype=rel_preds.dtype,
                             device=rel_preds.device)
    forced = torch.where(rel_preds == no_edge_t, rel_preds, deterministic)
    return torch.where(in_range, forced, rel_preds)


# =============================================================================
# Multi-Output Link Predictor
# =============================================================================

class MultiOutputLinkPredictor(nn.Module):
    """
    Multi-output predictor with type_pair and relation_type heads.

    Architecture choices:
    1. LayerNorm on GNN embeddings BEFORE computing interactions — GNN encoders
       have no final normalization, so raw embeddings can be large (10-100+).
       Without this, z_src * z_dst produces values orders of magnitude larger
       than the raw features, causing training collapse.
    2. type_pair head is lightweight (hidden_dim // 4) — task is largely
       determined by node types.
    3. relation_type head gets its own deeper pathway with residual connection
       since it's the harder task that bottlenecks joint accuracy.
    4. Optional edge features concatenated to edge embedding give the predictor
       structural signals without leakage (all computed from training edges).

    NORMALIZATION CHOICE — LayerNorm everywhere, NOT BatchNorm:
       The MLP layers below use LayerNorm (no running statistics, identical
       train/eval behaviour) instead of BatchNorm1d. BatchNorm + FedAvg is a
       known pathology (Hsieh et al. 2020; Li et al. FedBN 2021): the server
       naively averages each client's running_mean / running_var across
       clients with different effective batch distributions, producing buffer
       statistics that don't correspond to any actual data distribution.
       In our setup the resulting "loose" averaged stats acted as an
       implicit regularizer that artificially inflated federated test
       accuracy above centralized — masking the canonical FL≤centralized
       inequality. LayerNorm normalizes per-sample (per-edge), has no
       buffers to average, and behaves identically in train and eval mode,
       making centralized and federated runs strictly comparable on
       normalization grounds.
    """

    def __init__(self, embedding_dim, num_type_pairs, num_relations,
                 hidden_dim=512, dropout=0.3, num_edge_features=0,
                 num_extra_node_features=0):
        super().__init__()
        self.num_type_pairs = num_type_pairs
        self.num_relations = num_relations
        self.num_edge_features = num_edge_features
        self.num_extra_node_features = num_extra_node_features

        # Normalize GNN embeddings before computing interactions
        self.embed_norm = nn.LayerNorm(embedding_dim)

        # Input = concat + product + abs_diff + edge_features
        #         + 2 × extra_node_features (raw per-endpoint slice that the
        #         predictor head doesn't already see, e.g. source flags +
        #         value-pattern + log-degree, NOT type one-hot which is
        #         already encoded in z via message passing).
        input_dim = embedding_dim * 4 + num_edge_features + 2 * num_extra_node_features

        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )

        # Head 1: type_pair — lightweight
        self.head_type_pair = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, num_type_pairs),
        )

        # Head 2: relation_type — deeper pathway with residual
        self.relation_pathway = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        self.head_relation = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_relations),
        )

    def forward(self, z, src, dst, edge_features=None,
                extra_x_src=None, extra_x_dst=None):
        z_src = self.embed_norm(z[src])
        z_dst = self.embed_norm(z[dst])

        parts = [
            z_src,                     # individual source features
            z_dst,                     # individual destination features
            z_src * z_dst,             # Hadamard product (interaction)
            torch.abs(z_src - z_dst),  # absolute difference (asymmetry)
        ]
        if edge_features is not None:
            parts.append(edge_features)
        if extra_x_src is not None and extra_x_dst is not None:
            parts.append(extra_x_src)
            parts.append(extra_x_dst)
        edge_emb = torch.cat(parts, dim=1)

        shared_out = self.shared(edge_emb)

        type_pair_logits = self.head_type_pair(shared_out)

        rel_features = self.relation_pathway(shared_out) + shared_out  # residual
        relation_logits = self.head_relation(rel_features)

        return type_pair_logits, relation_logits


# =============================================================================
# Full Link Prediction Model (GNN Encoder + Predictor)
# =============================================================================

class LinkPredictionModel(nn.Module):
    """
    GNN encoder + multi-output predictor.
    Used identically by both centralized and federated pipelines.
    """

    def __init__(
        self,
        model_type: str,
        in_channels: int,
        hidden_channels: int,
        num_relations: int,
        num_type_pairs: int,
        num_relation_types: int,
        num_layers: int = 2,
        dropout: float = 0.2,
        gat_heads: int = 4,
        sage_aggr: str = "mean",
        num_bases: int = 4,
        predictor_hidden: int = 512,
        num_edge_features: int = 0,
        num_node_types: int = 0,
    ):
        super().__init__()
        self.model_type = model_type
        self.num_type_pairs = num_type_pairs
        self.num_relation_types = num_relation_types
        self.num_node_types = num_node_types

        if model_type == "rgcn":
            self.encoder = RGCN(
                in_channels=in_channels,
                hidden_channels=hidden_channels,
                out_channels=hidden_channels,
                num_relations=num_relations,
                num_layers=num_layers,
                num_bases=num_bases,
                dropout=dropout,
            )
        elif model_type == "gat":
            self.encoder = GAT(
                in_channels=in_channels,
                hidden_channels=hidden_channels,
                out_channels=hidden_channels,
                num_relations=num_relations,
                num_layers=num_layers,
                heads=gat_heads,
                dropout=dropout,
            )
        elif model_type == "graphsage":
            if not HAS_GRAPHSAGE:
                raise ImportError("GraphSAGE not available")
            self.encoder = GraphSAGE(
                in_channels=in_channels,
                hidden_channels=hidden_channels,
                out_channels=hidden_channels,
                num_relations=num_relations,
                num_layers=num_layers,
                dropout=dropout,
                aggr=sage_aggr,
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        # Skip the first num_node_types dims of x (type one-hot, already
        # encoded in z via message passing). The remaining slice (source flags
        # + value-pattern + log-degree) is what the predictor head needs but
        # doesn't currently see.
        extra_node_dim = max(0, in_channels - num_node_types)

        self.predictor = MultiOutputLinkPredictor(
            embedding_dim=hidden_channels,
            num_type_pairs=num_type_pairs,
            num_relations=num_relation_types,
            hidden_dim=predictor_hidden,
            dropout=dropout,
            num_edge_features=num_edge_features,
            num_extra_node_features=extra_node_dim,
        )

    def encode(self, x, edge_index, edge_type=None):
        return self.encoder(x, edge_index, edge_type)

    def decode(self, z, src, dst, edge_features=None, x=None):
        if x is not None and self.num_node_types > 0 and x.shape[1] > self.num_node_types:
            extra_src = x[src, self.num_node_types:]
            extra_dst = x[dst, self.num_node_types:]
            return self.predictor(z, src, dst, edge_features,
                                  extra_x_src=extra_src, extra_x_dst=extra_dst)
        return self.predictor(z, src, dst, edge_features)

    def forward(self, x, edge_index, edge_type, pred_src, pred_dst, edge_features=None):
        z = self.encode(x, edge_index, edge_type)
        return self.decode(z, pred_src, pred_dst, edge_features, x=x)


# =============================================================================
# Value-Pattern Features (shared by centralized + federated)
# =============================================================================

def _looks_like_hash(value: str) -> bool:
    """Check if a value looks like a hex hash."""
    if len(value) not in (32, 40, 64, 128):
        return False
    try:
        int(value, 16)
        return True
    except ValueError:
        return False


def build_value_pattern_features(nodes_df, node_to_idx, num_nodes):
    """
    Build value-derived structural features from node values.

    Features (5 dims):
        0: value_length (normalized to [0, 1])
        1: is_hash (1 if value looks like a hex hash)
        2: has_dot (useful for domains/IPs/URLs)
        3: has_colon (useful for IPv6/ports)
        4: has_slash (useful for URLs/paths)
    """
    features = np.zeros((num_nodes, 5), dtype=np.float32)

    if "value" not in nodes_df.columns:
        return torch.tensor(features)

    values = []
    for _, row in nodes_df.iterrows():
        values.append(str(row.get("value", "")))
    max_len = max((len(v) for v in values), default=1) or 1

    for (_, row), value in zip(nodes_df.iterrows(), values):
        node_idx = node_to_idx.get(row["node_id"])
        if node_idx is None:
            continue

        features[node_idx, 0] = len(value) / max_len
        features[node_idx, 1] = 1.0 if _looks_like_hash(value) else 0.0
        features[node_idx, 2] = 1.0 if "." in value else 0.0
        features[node_idx, 3] = 1.0 if ":" in value else 0.0
        features[node_idx, 4] = 1.0 if "/" in value else 0.0

    return torch.tensor(features)


# =============================================================================
# Edge Features (shared by centralized + federated)
# =============================================================================

# 7 features — all computed from TRAINING EDGES ONLY (no test leakage).
# Both GNN (create_gnn_dataset.py) and flat CSV (create_multiclass_link_dataset.py)
# use this exact set, computed from the same train-only adjacency.
#
#   0: jaccard_index       — |common_nbrs| / |union_nbrs| (train graph)
#   1: adamic_adar         — sum(1/log(deg)) for common neighbours (train graph)
#   2: shared_sources      — CTI sources both endpoints appear in
#   3: log_degree_product  — log(1 + deg_src * deg_dst) (train graph)
#   4: common_neighbours   — raw count of shared neighbours (train graph)
#   5: type_pair_density   — fraction of (src_type, dst_type) node pairs that
#                            have at least one training edge (prior on relation rarity)
#   6: value_substring     — 1 if src_value ⊆ dst_value OR dst_value ⊆ src_value
#                            (e.g. URL contains its domain; no leakage — pure strings)
NUM_EDGE_FEATURES = 7

EDGE_FEATURE_NAMES = [
    "jaccard_index",
    "adamic_adar",
    "shared_sources",
    "log_degree_product",
    "common_neighbours",
    "type_pair_density",
    "value_substring",
]


def build_edge_feature_structures(
    edge_index: torch.Tensor,
    node_sources: Dict[int, Set[str]],
    num_nodes: int,
    node_types: Optional[np.ndarray] = None,
    node_values: Optional[Dict[int, str]] = None,
) -> Dict:
    """
    Build neighbour/degree structures from the provided edge_index.

    IMPORTANT: pass only TRAINING edges here — all structural features
    (Jaccard, Adamic-Adar, degree, common neighbours, type-pair density)
    are computed from this adjacency.  Val/test edges are scored using
    the training-graph neighbourhoods of their endpoints, so the model
    never sees evidence of those edges during feature construction.

    Args:
        edge_index:   [2, num_train_edges] tensor of training edges
        node_sources: dict mapping node_idx → set of CTI source strings
        num_nodes:    total number of nodes in the graph
        node_types:   optional int array [num_nodes] mapping idx → type idx
                      (needed for type_pair_density feature)
        node_values:  optional dict mapping node_idx → string value
                      (needed for value_substring feature)
    """
    num_edges = edge_index.shape[1]

    neighbors: Dict[int, Set[int]] = defaultdict(set)
    for i in range(num_edges):
        s, d = int(edge_index[0, i].item()), int(edge_index[1, i].item())
        neighbors[s].add(d)
        neighbors[d].add(s)

    degree = torch.zeros(num_nodes, dtype=torch.long)
    degree.scatter_add_(0, edge_index[0], torch.ones(num_edges, dtype=torch.long))
    degree.scatter_add_(0, edge_index[1], torch.ones(num_edges, dtype=torch.long))

    # Type-pair density: what fraction of all (src_type, dst_type) node pairs
    # in the training graph actually have at least one edge?
    # Low-density type-pairs (e.g. reporter→threat_actor) are harder to distinguish
    # from no_edge samples — this feature gives the model that prior.
    type_pair_density: Dict[tuple, float] = {}
    if node_types is not None:
        from collections import Counter
        type_counts: Dict[int, int] = Counter(int(t) for t in node_types)
        tp_edge_counts: Dict[tuple, int] = defaultdict(int)
        src_np = edge_index[0].numpy()
        dst_np = edge_index[1].numpy()
        for i in range(num_edges):
            st = int(node_types[src_np[i]])
            dt = int(node_types[dst_np[i]])
            tp_edge_counts[(st, dt)] += 1
        for (st, dt), count in tp_edge_counts.items():
            possible = type_counts.get(st, 1) * type_counts.get(dt, 1)
            type_pair_density[(st, dt)] = count / possible if possible > 0 else 0.0

    return {
        "neighbors": neighbors,
        "degree": degree,
        "node_sources": node_sources,
        "num_nodes": num_nodes,
        "node_types": node_types,
        "node_values": node_values or {},
        "type_pair_density": type_pair_density,
    }


def compute_edge_features(
    edge_index: torch.Tensor,
    ef_structs: Dict,
) -> torch.Tensor:
    """
    Compute 7 edge features.  All structural features use the training-graph
    adjacency stored in ef_structs (built from training edges only).

        0: jaccard_index      — |common_nbrs| / |union_nbrs|
        1: adamic_adar        — sum(1/log(deg)) for common neighbours
        2: shared_sources     — count of CTI sources shared by endpoints
        3: log_degree_product — log(1 + deg_src * deg_dst)
        4: common_neighbours  — raw count of shared neighbours
        5: type_pair_density  — fraction of type-pair slots in training graph
        6: value_substring    — 1 if src_value ⊆ dst_value OR dst_value ⊆ src_value
    """
    neighbors = ef_structs["neighbors"]
    degree = ef_structs["degree"]
    node_sources = ef_structs["node_sources"]
    num_nodes = ef_structs["num_nodes"]
    node_types = ef_structs.get("node_types")
    node_values = ef_structs.get("node_values", {})
    type_pair_density = ef_structs.get("type_pair_density", {})

    num_edges = edge_index.shape[1]
    features = torch.zeros(num_edges, NUM_EDGE_FEATURES)
    degree_np = degree.numpy().astype(np.float64)

    src_np = edge_index[0].numpy()
    dst_np = edge_index[1].numpy()

    for i in range(num_edges):
        src = int(src_np[i])
        dst = int(dst_np[i])

        # ── Neighbourhood-based (training graph only) ─────────────────────
        src_n = neighbors.get(src, set())
        dst_n = neighbors.get(dst, set())
        common = src_n & dst_n
        union = src_n | dst_n
        n_common = len(common)

        features[i, 0] = n_common / len(union) if union else 0.0     # jaccard

        aa = 0.0
        for n in common:
            d = degree_np[n] if n < num_nodes else 1.0
            if d > 1:
                aa += 1.0 / math.log(d)
        features[i, 1] = aa                                            # adamic_adar

        src_s = node_sources.get(src, set())
        dst_s = node_sources.get(dst, set())
        features[i, 2] = len(src_s & dst_s)                           # shared_sources

        sd = degree_np[src] if src < num_nodes else 0.0
        dd = degree_np[dst] if dst < num_nodes else 0.0
        features[i, 3] = math.log1p(sd * dd)                          # log_degree_product

        features[i, 4] = n_common                                      # common_neighbours

        # ── Type-pair density ─────────────────────────────────────────────
        if node_types is not None:
            st = int(node_types[src])
            dt = int(node_types[dst])
            features[i, 5] = type_pair_density.get((st, dt), 0.0)

        # ── Value substring (zero leakage — pure string operation) ────────
        # Captures structural CTI patterns encoded in node values:
        #   URL "http://malware.ru/payload.exe" contains domain "malware.ru"
        #   Some delivery URLs embed a file hash in their path
        # Fires selectively on real HOSTED_ON/DELIVERS edges; near-zero on
        # random negatives of the same type-pair.
        sv = node_values.get(src, "")
        dv = node_values.get(dst, "")
        if sv and dv and len(sv) >= 4 and len(dv) >= 4:
            needle, haystack = (sv, dv) if len(sv) <= len(dv) else (dv, sv)
            features[i, 6] = 1.0 if needle in haystack else 0.0

    return features


def stratified_subsample_nodes(nodes_df, max_nodes: int, seed: int = 42, edges_df=None):
    """
    Subsample nodes while guaranteeing all node types are represented AND
    preserving the power-law hub structure that GNNs rely on.

    Strategy (V2 — hub-aware):
      1. Keep ALL rare-type nodes (existing behaviour).
      2. Keep ALL high-degree hubs (top 1% by global degree) — NEW.
      3. Random-sample remaining slots from leaves (existing behaviour).

    Why this matters on power-law graphs:
      Random uniform sampling within types loses hub-leaf connectivity
      catastrophically.  At a 10% sampling rate the expected edge survival
      is only ~1% (rate²) because both endpoints must be sampled
      independently.  Empirically on the 2.6M-node CTI graph, uniform
      sampling at 100K nodes retained only 0.3% of edges and produced an
      average degree of 0.3 — far below the threshold required for a
      clean k=3 transductive split.

      Forcing hub inclusion preserves the edges that carry the bulk of
      the relational signal, raising average degree by an order of
      magnitude at the same node budget.

    Backwards-compatible: edges_df defaults to None, in which case the
    function falls back to the original V1 (uniform random) behaviour.

    Used by both flat CSV and GNN pipelines for identical subsampling.
    """
    import numpy as np

    if max_nodes <= 0 or len(nodes_df) <= max_nodes:
        return nodes_df

    type_counts = nodes_df["node_type"].value_counts()
    RARE_THRESHOLD = 1000

    rare_types = type_counts[type_counts < RARE_THRESHOLD].index.tolist()

    rare_mask = nodes_df["node_type"].isin(rare_types)
    rare_nodes = nodes_df[rare_mask]

    # ── Hub preservation (NEW) ─────────────────────────────────────────
    # Identify the top 1% of nodes by global degree.  These hubs anchor
    # most of the graph's edges; without them, sampled leaves become
    # isolated and the subgraph collapses under k-core.
    hub_nodes = nodes_df.iloc[0:0]  # empty placeholder
    if edges_df is not None and len(edges_df) > 0:
        endpoints = pd.concat(
            [edges_df["src_id"], edges_df["dst_id"]], ignore_index=True
        )
        degrees = endpoints.value_counts()
        # Top 1% by degree, with a sane floor of 5 so we never include
        # nodes that are themselves leaves.
        hub_thresh = max(int(degrees.quantile(0.99)), 5)
        hub_ids = set(degrees[degrees >= hub_thresh].index)
        hub_nodes = nodes_df[
            nodes_df["node_id"].isin(hub_ids)
            & ~rare_mask  # avoid double-counting rare-type hubs
        ]
        print(f"  Hub nodes (degree >= {hub_thresh}): {len(hub_nodes):,}")

    # ── Fill remaining slots with random leaves ────────────────────────
    used_ids = set(rare_nodes["node_id"]) | set(hub_nodes["node_id"])
    pool = nodes_df[~nodes_df["node_id"].isin(used_ids)]
    remaining = max_nodes - len(rare_nodes) - len(hub_nodes)

    if remaining <= 0:
        # Hubs + rare already exceed budget.  Keep all rare and as many
        # hubs as fit; leaves get zero slots.
        keep_hubs = max_nodes - len(rare_nodes)
        if keep_hubs > 0 and len(hub_nodes) > keep_hubs:
            hub_nodes = hub_nodes.sample(n=keep_hubs, random_state=seed)
        elif keep_hubs <= 0:
            return rare_nodes.head(max_nodes)
        common_sample = pool.iloc[0:0]
    elif len(pool) > 0:
        common_sample = pool.sample(
            n=min(remaining, len(pool)), random_state=seed
        )
    else:
        common_sample = pool.iloc[0:0]

    result = pd.concat(
        [rare_nodes, hub_nodes, common_sample], ignore_index=False
    )

    if edges_df is not None:
        print(
            f"  Stratified+hub-aware: {len(rare_nodes):,} rare "
            f"({', '.join(rare_types)}) + {len(hub_nodes):,} hub + "
            f"{len(common_sample):,} common = {len(result):,} total"
        )
    else:
        # Backwards-compat print path (matches V1 format)
        print(f"  Stratified subsampling: {len(rare_nodes):,} rare nodes "
              f"({', '.join(rare_types)}) + {len(common_sample):,} common "
              f"= {len(result):,} total")

    return result