"""
train_federated.py — Federated CTI-GNN training (rewritten for parity).

This rewrite re-uses the centralized data path (load_graph_cache +
precompute_training_data) and the centralized engine (train_epoch +
evaluate) so that the federated pipeline is bit-for-bit identical to
the centralized one *except* for one thing: the training edges are
sliced across N clients by ratio, and each client's local message
passing uses only its own slice.

Everything else — feature matrix, label vocab, edge features,
negatives, val/test sets — is identical to centralized.

USAGE:

    # FedAvg, matching centralized's R-GCN config (91% joint)
    python -m ml.models.federated.train_federated \\
        --model rgcn --strategy fedavg \\
        --rounds 75 --local-epochs 4 \\
        --hidden-dim 128 \\
        --use-class-weights \\
        --no-focal-loss \\
        --loss-weight-relation 1.0 \\
        --client-ratios 0.5 0.33 0.15 0.02

    # FedProx variant
    python -m ml.models.federated.train_federated \\
        --strategy fedprox --mu 0.01 \\
        ...same other args...

Results are written under <data_dir>/experiments/federated_<model>_<date>/.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# Centralized data + engine — single source of truth
from cti_pipeline.config import get_config as _get_pipeline_config
from ml.models.GNN.data import (
    load_graph_cache,
    precompute_training_data,
    compute_class_weights,
)
from ml.models.GNN.engine import evaluate as central_evaluate
from ml.models.shared import LinkPredictionModel

# Federated-specific
from ml.models.federated.splits_loader import (
    slice_train_across_clients,
    summarise_partition,
)
from ml.models.federated.client import FederatedClient

try:
    import flwr as fl
    from flwr.common import (
        Parameters, ndarrays_to_parameters, parameters_to_ndarrays,
    )
    from ml.models.federated.client import FlowerClientAdapter
    HAS_FLOWER = True
except ImportError:
    HAS_FLOWER = False

_pipeline_config = _get_pipeline_config()


# =============================================================================
# Learning-rate schedule (per-round)
# =============================================================================


def _round_lr(
    round_idx: int,           # 1-based: matches Flower's server_round
    total_rounds: int,
    initial_lr: float,
    schedule: str = "cosine",
    eta_min: float = 1e-6,
) -> float:
    """Return the learning rate for a given federated round.

    Mirrors centralized's ``CosineAnnealingLR(T_max=epochs, eta_min=1e-6)``
    behaviour by treating each FL round as one schedule step. Within a
    single round, all local epochs use the round's lr.

    "constant" schedule simply returns ``initial_lr`` always.
    """
    import math
    if schedule == "constant":
        return float(initial_lr)
    if schedule == "cosine":
        # Map round_idx ∈ [1, total_rounds] to t ∈ [0, 1]
        t = max(0, min(round_idx - 1, total_rounds - 1))
        denom = max(1, total_rounds - 1)
        cos_term = 0.5 * (1.0 + math.cos(math.pi * t / denom))
        return float(eta_min + (initial_lr - eta_min) * cos_term)
    raise ValueError(f"Unknown lr_schedule: {schedule!r}")


# =============================================================================
# Config — mirrors GNN.train.TrainConfig with FL-specific additions
# =============================================================================


@dataclass
class FederatedConfig:
    """Single source of truth for federated training configuration.

    The first block (data + model + loss) MUST match centralized's
    TrainConfig values used to produce the centralized result that the
    federated run is being compared against. Hyperparameter parity is
    intentional and required for a meaningful comparison.

    The second block (strategy, num_rounds, ...) is federated-specific.
    """

    # ── Data ──────────────────────────────────────────────────────────────
    data_dir: str = str(_pipeline_config.paths.unified_dir)
    max_nodes: int = 0           # 0 = auto-discover from gnn_splits.pt
    seed: int = 42

    # ── Model architecture (must mirror centralized's TrainConfig) ─────────
    model_type: str = "rgcn"
    hidden_dim: int = 128         # centralized 91% run used 128
    num_layers: int = 3
    dropout: float = 0.3
    num_bases: int = 8
    gat_heads: int = 4
    sage_aggr: str = "mean"
    predictor_hidden: int = 512

    # ── Loss configuration (must mirror centralized's TrainConfig) ─────────
    use_class_weights: bool = True
    use_focal_loss: bool = False
    focal_gamma: float = 2.0
    weight_cap: float = 5.0
    weight_floor: float = 0.0
    loss_weight_type_pair: float = 1.0
    loss_weight_relation: float = 1.0

    # ── Optimization ──────────────────────────────────────────────────────
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    neg_ratio: int = 1
    use_debiased: bool = True
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    # Learning-rate schedule (mirrors centralized CosineAnnealingLR).
    # Centralized decays lr 0.001 → 1e-6 over `epochs`. We do the same per
    # round: at round t of T, lr_t = eta_min + 0.5*(lr0 - eta_min)*(1+cos(πt/T)).
    # All local epochs within one round share that round's lr.
    # Set lr_schedule="constant" to disable (lr stays at `learning_rate`).
    lr_schedule: str = "cosine"            # "cosine" or "constant"
    lr_eta_min: float = 1e-6               # cosine floor (matches centralized)

    # ── Federated-specific ────────────────────────────────────────────────
    num_clients: int = 4
    client_ratios: List[float] = field(
        default_factory=lambda: [0.5, 0.33, 0.15, 0.02]
    )
    num_rounds: int = 75
    local_epochs: int = 4
    strategy: str = "fedavg"     # "fedavg" or "fedprox"
    mu: float = 0.01             # FedProx proximal coefficient
    patience: int = 20

    # ── Hardware + output ─────────────────────────────────────────────────
    device: str = "auto"
    save_dir: str = str(_pipeline_config.paths.data_dir / "experiments")


# =============================================================================
# Build clients
# =============================================================================


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def build_clients(
    client_slices: List[Dict],
    label_mappings: Dict,
    num_msg_relations: int,
    config: FederatedConfig,
    in_channels: int,
    num_edge_features: int,
    device: torch.device,
    class_weights_tp: Optional[torch.Tensor] = None,
    class_weights_rel: Optional[torch.Tensor] = None,
    num_node_types: int = 0,
) -> List[FederatedClient]:
    """Instantiate one FederatedClient per slice."""
    model_kwargs = {
        "model_type": config.model_type,
        "in_channels": in_channels,
        "hidden_channels": config.hidden_dim,
        "num_relations": num_msg_relations,
        "num_type_pairs": label_mappings["num_type_pairs"],
        "num_relation_types": label_mappings["num_relations"],
        "num_layers": config.num_layers,
        "dropout": config.dropout,
        "gat_heads": config.gat_heads,
        "sage_aggr": config.sage_aggr,
        "num_bases": config.num_bases,
        "predictor_hidden": config.predictor_hidden,
        "num_edge_features": num_edge_features,
        "num_node_types": num_node_types,
    }

    fedprox_mu = config.mu if config.strategy == "fedprox" else 0.0

    clients: List[FederatedClient] = []
    for slice_dict in client_slices:
        clients.append(FederatedClient(
            client_id=slice_dict["client_id"],
            client_data=slice_dict,
            label_mappings=label_mappings,
            model_cls=LinkPredictionModel,
            model_kwargs=model_kwargs,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            local_epochs=config.local_epochs,
            use_class_weights=config.use_class_weights,
            use_focal_loss=config.use_focal_loss,
            focal_gamma=config.focal_gamma,
            loss_weight_tp=config.loss_weight_type_pair,
            loss_weight_rel=config.loss_weight_relation,
            weight_cap=config.weight_cap,
            weight_floor=config.weight_floor,
            class_weights_tp=class_weights_tp,
            class_weights_rel=class_weights_rel,
            fedprox_mu=fedprox_mu,
            device=str(device),
        ))
    return clients, model_kwargs


# =============================================================================
# Flower strategy — FedAvg with metric tracking + best-model retention
# =============================================================================


if HAS_FLOWER:
    class CTIFedAvg(fl.server.strategy.FedAvg):
        """FedAvg with weighted metric aggregation, best-param retention,
        and patience-based early stop."""

        def __init__(self, patience: int = 20, **kwargs):
            super().__init__(**kwargs)
            self.patience = patience
            self.history: List[Dict] = []
            self.best_joint_acc = 0.0
            self.best_parameters = None
            self._rounds_without_improvement = 0
            self._stopped = False

        def aggregate_fit(self, server_round, results, failures):
            if not results:
                return None, {}

            agg_params, agg_metrics = super().aggregate_fit(
                server_round, results, failures
            )

            # Per-client fit metrics
            client_metrics = []
            lr_used = None
            for _, fit_res in results:
                m = fit_res.metrics
                if lr_used is None and m.get("lr_used"):
                    lr_used = float(m["lr_used"])
                client_metrics.append({
                    "client_id": int(m.get("client_id", -1)),
                    "train_loss_final": float(m.get("train_loss", 0.0)),
                    "val": {
                        "type_pair_accuracy": float(m.get("val_type_pair_accuracy", 0.0)),
                        "relation_accuracy": float(m.get("val_relation_accuracy", 0.0)),
                        "joint_accuracy": float(m.get("val_joint_accuracy", 0.0)),
                    },
                    "num_train_edges": int(m.get("num_train_edges", 0)),
                })

            total_edges = sum(cm["num_train_edges"] for cm in client_metrics)
            if total_edges > 0:
                weights = [cm["num_train_edges"] / total_edges for cm in client_metrics]
            else:
                weights = [1.0 / len(client_metrics)] * len(client_metrics)

            avg = lambda key: sum(
                w * cm["val"][key] for w, cm in zip(weights, client_metrics)
            )
            avg_train_loss = sum(
                w * cm["train_loss_final"] for w, cm in zip(weights, client_metrics)
            )
            avg_tp_acc = avg("type_pair_accuracy")
            avg_rel_acc = avg("relation_accuracy")
            avg_joint_acc = avg("joint_accuracy")

            self.history.append({
                "round": server_round,
                "lr": lr_used if lr_used is not None else 0.0,
                "avg_train_loss": avg_train_loss,
                "avg_val_type_pair_accuracy": avg_tp_acc,
                "avg_val_relation_accuracy": avg_rel_acc,
                "avg_val_joint_accuracy": avg_joint_acc,
                "client_metrics": client_metrics,
            })

            if server_round % 5 == 0 or server_round == 1 or server_round <= 3:
                print(
                    f"  Round {server_round:3d}: loss={avg_train_loss:.4f} | "
                    f"tp={avg_tp_acc:.4f} rel={avg_rel_acc:.4f} "
                    f"joint={avg_joint_acc:.4f}"
                )

            if avg_joint_acc > self.best_joint_acc:
                self.best_joint_acc = avg_joint_acc
                self.best_parameters = agg_params
                self._rounds_without_improvement = 0
            else:
                self._rounds_without_improvement += 1

            if self._rounds_without_improvement >= self.patience:
                print(
                    f"  Early stopping at round {server_round} "
                    f"(no improvement for {self.patience} rounds)"
                )
                self._stopped = True

            return agg_params, agg_metrics

        def configure_fit(self, server_round, parameters, client_manager):
            if self._stopped:
                return []
            return super().configure_fit(server_round, parameters, client_manager)

        def configure_evaluate(self, server_round, parameters, client_manager):
            if self._stopped:
                return []
            return super().configure_evaluate(server_round, parameters, client_manager)


# =============================================================================
# Driver
# =============================================================================


def run_federated_training(config: FederatedConfig, output_dir: Path) -> Dict:
    """End-to-end federated run. Returns a results dict that gets dumped to JSON."""
    print("=" * 64)
    print("FEDERATED GNN TRAINING — CTI Knowledge Graphs (centralized-parity build)")
    print("=" * 64)
    print(f"  model={config.model_type}  strategy={config.strategy}"
          f"{f' mu={config.mu}' if config.strategy == 'fedprox' else ''}")
    print(f"  rounds={config.num_rounds}  local_epochs={config.local_epochs}  "
          f"patience={config.patience}")
    print(f"  hidden_dim={config.hidden_dim}  num_layers={config.num_layers}  "
          f"dropout={config.dropout}")
    print(f"  use_class_weights={config.use_class_weights}  "
          f"use_focal_loss={config.use_focal_loss}  "
          f"loss_weight_relation={config.loss_weight_relation}")
    print(f"  num_clients={config.num_clients}  ratios={config.client_ratios}")
    if config.lr_schedule == "cosine":
        lr_first = _round_lr(1, config.num_rounds, config.learning_rate,
                             "cosine", config.lr_eta_min)
        lr_mid = _round_lr(config.num_rounds // 2, config.num_rounds,
                           config.learning_rate, "cosine", config.lr_eta_min)
        lr_last = _round_lr(config.num_rounds, config.num_rounds,
                            config.learning_rate, "cosine", config.lr_eta_min)
        print(f"  lr_schedule=cosine  lr0={config.learning_rate:.0e}  "
              f"eta_min={config.lr_eta_min:.0e}  "
              f"trajectory: r1={lr_first:.2e}  "
              f"r{config.num_rounds // 2}={lr_mid:.2e}  "
              f"r{config.num_rounds}={lr_last:.2e}")
    else:
        print(f"  lr_schedule=constant  lr={config.learning_rate:.0e}")

    device = _resolve_device(config.device)
    print(f"  device={device}")

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    # ── 1. Load data EXACTLY like centralized ──────────────────────────────
    print("\n[1/5] Loading graph cache + splits (centralized data path)...")

    data = None
    if config.max_nodes > 0:
        data = load_graph_cache(config.max_nodes, config.seed)

    if data is None:
        # Auto-discover from gnn_splits.pt — same logic as centralized train.py
        splits_path = Path(config.data_dir)
        if not splits_path.is_absolute():
            splits_path = (
                Path(__file__).resolve().parent.parent.parent.parent / config.data_dir
            )
        splits_path = splits_path.parent / "ml" / "gnn_splits.pt"
        if splits_path.exists():
            try:
                cached = torch.load(splits_path, weights_only=False)
                n_connected = int(cached.get("num_nodes", 0))
                if n_connected > 0:
                    print(f"  Auto-discovered connected node count: {n_connected:,}")
                    data = load_graph_cache(n_connected, config.seed)
                    if data is not None:
                        config.max_nodes = n_connected
            except Exception as exc:
                print(f"  [WARN] could not read gnn_splits.pt: {exc}")

    if data is None:
        raise RuntimeError(
            "Could not load gnn_graph_n*.pt / gnn_splits.pt. "
            "Run: python -m cti_pipeline.unification.create_gnn_dataset"
        )

    label_mappings = data["label_mappings"]
    num_msg_relations = int(data["num_relations"])
    print(f"  nodes={data['num_nodes']:,}  msg-passing relations={num_msg_relations}  "
          f"type_pairs={label_mappings['num_type_pairs']}  "
          f"relation_types={label_mappings['num_relations']}")

    # ── 2. Run centralized's precompute (splits + negatives + degree feats) ──
    print("\n[2/5] Running centralized precompute_training_data...")
    precomputed = precompute_training_data(data, config)
    x = precomputed["x"]
    in_channels = int(x.shape[1])
    num_ef = (
        int(precomputed["train_pos_ef"].shape[1])
        if "train_pos_ef" in precomputed else 0
    )
    print(f"  x: {tuple(x.shape)}  edge_features: {num_ef}")
    print(f"  train edges: {precomputed['train_ei'].shape[1]:,}")
    print(f"  val edges:   {precomputed['val_ei'].shape[1]:,}")
    print(f"  test edges:  {precomputed['test_ei'].shape[1]:,}")

    # ── 2b. Compute GLOBAL class weights from the full training set ────────
    # Centralized parity. Without this, each client computes its own
    # inverse-frequency weights from its slice, so each effectively trains
    # against a slightly different loss function — Client 3 (5K edges) sees
    # rare classes very differently from Client 0 (125K edges). FedAvg then
    # averages parameters trained against non-identical objectives, which
    # produces an aggregation artifact distinct from FedAvg's intended
    # behaviour. Computing weights once here, on the full pos+neg training
    # data, exactly mirrors what centralized's engine.train_epoch computes
    # in its per-batch fallback path (engine.py:118-125), so the federated
    # loss is now bit-equivalent to centralized's on the same data.
    if config.use_class_weights:
        all_train_tp = torch.cat([
            precomputed["train_pos_tp"], precomputed["train_neg_tp"]
        ])
        all_train_rel = torch.cat([
            precomputed["train_pos_rel"], precomputed["train_neg_rel"]
        ])
        global_class_weights_tp = compute_class_weights(
            all_train_tp,
            label_mappings["num_type_pairs"],
            weight_cap=config.weight_cap,
            weight_floor=config.weight_floor,
        )
        global_class_weights_rel = compute_class_weights(
            all_train_rel,
            label_mappings["num_relations"],
            weight_cap=config.weight_cap,
            weight_floor=config.weight_floor,
        )
        print(
            f"  Global class weights computed from {all_train_tp.shape[0]:,} "
            f"labels (broadcast to all clients)"
        )
    else:
        global_class_weights_tp = None
        global_class_weights_rel = None

    # ── 3. Slice train edges across clients ────────────────────────────────
    print("\n[3/5] Slicing train edges across clients...")
    client_slices = slice_train_across_clients(
        precomputed,
        client_ratios=config.client_ratios,
        num_clients=config.num_clients,
        seed=config.seed,
    )
    print(summarise_partition(client_slices))

    # ── 4. Build clients ───────────────────────────────────────────────────
    print("\n[4/5] Building federated clients...")
    clients, model_kwargs = build_clients(
        client_slices=client_slices,
        label_mappings=label_mappings,
        num_msg_relations=num_msg_relations,
        config=config,
        in_channels=in_channels,
        num_edge_features=num_ef,
        device=device,
        class_weights_tp=global_class_weights_tp,
        class_weights_rel=global_class_weights_rel,
        num_node_types=len(data["node_types"]),
    )
    sample_model = LinkPredictionModel(**model_kwargs)
    num_parameters = sum(p.numel() for p in sample_model.parameters())
    print(f"  Model parameters: {num_parameters:,}")
    del sample_model

    # Initial global state — what every client starts from in round 1
    init_model = LinkPredictionModel(**model_kwargs).to(device)
    init_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    init_arrays = [v.numpy() for v in init_state.values()]
    del init_model

    # ── 5. Run Flower simulation ────────────────────────────────────────────
    print("\n[5/5] Running federated training (Flower simulation)...")
    if not HAS_FLOWER:
        raise RuntimeError(
            "Flower is required for this federated pipeline. Install with: pip install flwr"
        )

    init_params = ndarrays_to_parameters(init_arrays)

    def fit_metrics_agg(metrics):
        total = sum(n for n, _ in metrics)
        if total == 0:
            return {}
        return {
            "train_loss": sum(n * m.get("train_loss", 0) for n, m in metrics) / total,
            "val_joint_accuracy": sum(
                n * m.get("val_joint_accuracy", 0) for n, m in metrics
            ) / total,
        }

    def evaluate_metrics_agg(metrics):
        total = sum(n for n, _ in metrics)
        if total == 0:
            return {}
        return {
            k: sum(n * m.get(k, 0) for n, m in metrics) / total
            for k in ["type_pair_accuracy", "relation_accuracy", "joint_accuracy"]
        }

    strategy = CTIFedAvg(
        patience=config.patience,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=config.num_clients,
        min_evaluate_clients=config.num_clients,
        min_available_clients=config.num_clients,
        initial_parameters=init_params,
        fit_metrics_aggregation_fn=fit_metrics_agg,
        evaluate_metrics_aggregation_fn=evaluate_metrics_agg,
        on_fit_config_fn=lambda rnd: {
            # Broadcast per-round learning rate to clients. The client's
            # FlowerClientAdapter.fit() reads "lr" from this dict and passes
            # it into FederatedClient.train_local() so AdamW is (re)built
            # with the scheduled lr each round.
            "lr": _round_lr(
                rnd,
                total_rounds=config.num_rounds,
                initial_lr=config.learning_rate,
                schedule=config.lr_schedule,
                eta_min=config.lr_eta_min,
            ),
            "round": rnd,
        },
    )

    def client_fn(context) -> "fl.client.Client":
        try:
            cid = int(context.node_config["partition-id"])
        except (KeyError, AttributeError):
            cid = int(context.node_id)
        return FlowerClientAdapter(clients[cid]).to_client()

    t_start = time.perf_counter()
    gpu_request = 0.25 if torch.cuda.is_available() else 0.0
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=config.num_clients,
        config=fl.server.ServerConfig(num_rounds=config.num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 2, "num_gpus": gpu_request},
    )
    training_time = time.perf_counter() - t_start

    # ── 6. Recover best global model + final evaluation ────────────────────
    print("\n[FINAL] Evaluating global model on test set (full train graph for msg-passing)...")
    best_arrays = (
        parameters_to_ndarrays(strategy.best_parameters)
        if strategy.best_parameters is not None else init_arrays
    )
    model_keys = list(LinkPredictionModel(**model_kwargs).state_dict().keys())
    global_state = OrderedDict(
        {k: torch.tensor(v) for k, v in zip(model_keys, best_arrays)}
    )
    global_model = LinkPredictionModel(**model_kwargs).to(device)
    global_model.load_state_dict(global_state)

    # Evaluate using the FULL train graph for message passing — apples-to-apples
    # with centralized. The federated cost is in the per-client training loop;
    # at inference time the operator collects the same global graph as
    # centralized would have.
    t_inf = time.perf_counter()
    test_metrics_global = central_evaluate(
        global_model,
        x.to(device),
        precomputed["train_ei"].to(device),
        precomputed["train_et"].to(device),
        precomputed["test_ei"].to(device),
        precomputed["test_pos_tp"], precomputed["test_pos_rel"],
        precomputed["test_neg_ei"].to(device),
        precomputed["test_neg_tp"], precomputed["test_neg_rel"],
        label_mappings, device,
        pos_edge_features=(
            precomputed["test_pos_ef"].to(device)
            if "test_pos_ef" in precomputed else None
        ),
        neg_edge_features=(
            precomputed["test_neg_ef"].to(device)
            if "test_neg_ef" in precomputed else None
        ),
    )
    inference_time = time.perf_counter() - t_inf

    # Per-client test (federated cost view: each client's own msg-passing graph)
    per_client_tests = []
    for c in clients:
        per_client_tests.append(c.evaluate_test(global_state))

    print(
        f"\n  Global test: tp={test_metrics_global['type_pair']['accuracy']:.4f}  "
        f"rel={test_metrics_global['relation_type']['accuracy']:.4f}  "
        f"joint={test_metrics_global['joint_accuracy']:.4f}"
    )

    # ── 7. Assemble results ─────────────────────────────────────────────────
    convergence_round = 0
    if strategy.history:
        best = 0.0
        for h in strategy.history:
            if h.get("avg_val_joint_accuracy", 0) > best:
                best = h["avg_val_joint_accuracy"]
                convergence_round = h["round"]

    # Fairness (across-client variance on shared test set, evaluated with each
    # client's own msg-passing graph — that's the FL-fairness view).
    j = [m["joint_accuracy"] for m in per_client_tests]
    fairness_metrics = {
        "joint_accuracy": {
            "mean": float(np.mean(j)),
            "std": float(np.std(j)),
            "min": float(np.min(j)),
            "max": float(np.max(j)),
            "range": float(np.max(j) - np.min(j)),
            "per_client": [round(v, 4) for v in j],
        },
    }

    bytes_per_model = num_parameters * 4
    rounds_done = len(strategy.history)
    n_active = config.num_clients
    total_bytes = 2 * bytes_per_model * n_active * rounds_done
    communication_metrics = {
        "bytes_per_model": bytes_per_model,
        "bytes_per_round": 2 * bytes_per_model * n_active,
        "total_bytes": total_bytes,
        "total_megabytes": round(total_bytes / (1024 ** 2), 2),
        "num_rounds": rounds_done,
        "num_clients": n_active,
    }

    result = {
        "task": "federated_multi_output_link_prediction",
        "model": config.model_type,
        "strategy": config.strategy,
        "fedprox_mu": config.mu if config.strategy == "fedprox" else 0.0,
        "num_clients": config.num_clients,
        "client_ratios": list(config.client_ratios),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "best_avg_joint_accuracy": float(strategy.best_joint_acc),
        "num_rounds_completed": rounds_done,
        "test_metrics": test_metrics_global,
        "per_client_test_metrics": per_client_tests,
        "training_diagnostics": {
            "training_time_seconds": round(training_time, 2),
            "inference_time_seconds": round(inference_time, 4),
            "num_rounds_completed": rounds_done,
            "convergence_round": convergence_round,
            "rounds_after_best": rounds_done - convergence_round,
            "num_parameters": num_parameters,
            "local_epochs_per_round": config.local_epochs,
        },
        "fairness_metrics": fairness_metrics,
        "communication_metrics": communication_metrics,
        "config": {
            "model_type": config.model_type,
            "hidden_dim": config.hidden_dim,
            "num_layers": config.num_layers,
            "dropout": config.dropout,
            "num_rounds": config.num_rounds,
            "local_epochs": config.local_epochs,
            "strategy": config.strategy,
            "learning_rate": config.learning_rate,
            "num_clients": config.num_clients,
            "client_ratios": list(config.client_ratios),
            "use_class_weights": config.use_class_weights,
            "use_focal_loss": config.use_focal_loss,
            "focal_gamma": config.focal_gamma,
            "loss_weight_relation": config.loss_weight_relation,
            "weight_cap": config.weight_cap,
            "weight_floor": config.weight_floor,
            "lr_schedule": config.lr_schedule,
            "lr_eta_min": config.lr_eta_min,
            "input_dim": in_channels,
            "max_nodes": config.max_nodes,
            "seed": config.seed,
        },
        "history": strategy.history,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"results_{timestamp}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n  Results saved: {out_path}")

    # Save the best global model checkpoint, mirroring centralized's format
    # (ml/models/GNN/train.py:501-506) so downstream tools can load both
    # pipelines uniformly. We persist the FedAvg-aggregated best-validation
    # parameters that were just used for the final test evaluation.
    model_path = output_dir / f"global_model_{timestamp}.pt"
    torch.save({
        "model_state_dict": global_model.state_dict(),
        "model_type": config.model_type,
        "model_kwargs": model_kwargs,
        "config": result["config"],
        "label_mappings": label_mappings,
    }, model_path)
    print(f"  Global model saved: {model_path}")

    return result


# =============================================================================
# CLI
# =============================================================================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Federated CTI-GNN training (centralized-parity)."
    )
    # Model
    p.add_argument("--model", choices=["rgcn", "gat", "graphsage"], default="rgcn")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--num-bases", type=int, default=8)
    p.add_argument("--gat-heads", type=int, default=4)
    p.add_argument("--predictor-hidden", type=int, default=512)
    p.add_argument("--sage-aggr", choices=["mean", "max", "sum"], default="mean")
    # Loss
    p.add_argument("--use-class-weights", action="store_true", default=True)
    p.add_argument("--no-class-weights", action="store_false",
                   dest="use_class_weights")
    p.add_argument("--use-focal-loss", action="store_true", default=False)
    p.add_argument("--no-focal-loss", action="store_false", dest="use_focal_loss")
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--loss-weight-relation", type=float, default=1.0)
    p.add_argument("--weight-cap", type=float, default=5.0)
    p.add_argument("--weight-floor", type=float, default=0.0)
    # Optimization
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lr-schedule", choices=["cosine", "constant"], default="cosine",
                   help="Per-round LR schedule. 'cosine' decays lr from "
                        "--learning-rate down to --lr-eta-min over --rounds, "
                        "matching centralized's CosineAnnealingLR (default). "
                        "'constant' keeps lr fixed.")
    p.add_argument("--lr-eta-min", type=float, default=1e-6,
                   help="Cosine schedule floor (default 1e-6, matches centralized).")
    # Federated
    p.add_argument("--strategy", choices=["fedavg", "fedprox"], default="fedavg")
    p.add_argument("--mu", type=float, default=0.01)
    p.add_argument("--rounds", type=int, default=75, dest="num_rounds")
    p.add_argument("--local-epochs", type=int, default=4)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--num-clients", type=int, default=4)
    p.add_argument("--client-ratios", type=float, nargs="+",
                   default=[0.5, 0.33, 0.15, 0.02])
    # Hardware
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    config = FederatedConfig(
        model_type=args.model,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        num_bases=args.num_bases,
        gat_heads=args.gat_heads,
        sage_aggr=args.sage_aggr,
        predictor_hidden=args.predictor_hidden,
        use_class_weights=args.use_class_weights,
        use_focal_loss=args.use_focal_loss,
        focal_gamma=args.focal_gamma,
        loss_weight_relation=args.loss_weight_relation,
        weight_cap=args.weight_cap,
        weight_floor=args.weight_floor,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        lr_schedule=args.lr_schedule,
        lr_eta_min=args.lr_eta_min,
        strategy=args.strategy,
        mu=args.mu,
        num_rounds=args.num_rounds,
        local_epochs=args.local_epochs,
        patience=args.patience,
        num_clients=args.num_clients,
        client_ratios=list(args.client_ratios),
        device=args.device,
        seed=args.seed,
    )

    timestamp = datetime.now().strftime("%Y%m%d")
    output_dir = (
        Path(config.save_dir) / f"federated_{config.model_type}_{timestamp}"
    )
    run_federated_training(config, output_dir)
    print("\nDone.")


if __name__ == "__main__":
    main()
