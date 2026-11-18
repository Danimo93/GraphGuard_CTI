"""
server.py — Flower server entry point for distributed-mode CTI-GNN training.

For the simulation mode used by ``train_federated.py``, this file is not
imported. It only matters when the operator wants to run the server in a
separate process and have remote clients connect — typically for an
end-to-end federation demo, not for thesis experiments.

Launch:
    $ python -m ml.models.federated.server

Then start each client in separate terminals (the client launcher lives
inside ``ml.models.federated.client`` if invoked directly).
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import flwr as fl
from flwr.common import EvaluateRes, Scalar
from flwr.server.client_proxy import ClientProxy


# =============================================================================
# Metric aggregation (weighted by num_examples per client)
# =============================================================================


def weighted_average_metrics(
    metrics: List[Tuple[int, Dict[str, Scalar]]],
) -> Dict[str, Scalar]:
    """Weighted average of all numeric metrics with weight ∝ num_examples."""
    total = sum(n for n, _ in metrics)
    if total == 0:
        return {"accuracy": 0.0}

    keys = ["accuracy", "joint_accuracy", "type_pair_accuracy", "relation_accuracy"]
    out: Dict[str, Scalar] = {}
    for key in keys:
        contribs = [(n, m.get(key, 0.0)) for n, m in metrics if key in m]
        if contribs:
            t = sum(n for n, _ in contribs)
            out[key] = (
                sum(n * v for n, v in contribs) / t if t > 0 else 0.0
            )
    return out


# =============================================================================
# CSV logging
# =============================================================================


def _append_global_row(
    server_round: int,
    metrics: Dict[str, float],
    loss: float,
    results_dir: Optional[Path],
    experiment_name: str,
) -> None:
    if results_dir is None:
        return
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{experiment_name}.csv"

    fieldnames = [
        "client_id", "round", "joint_accuracy",
        "type_pair_accuracy", "relation_accuracy", "loss",
    ]
    row = {
        "client_id": "GLOBAL",
        "round": server_round,
        "joint_accuracy": f"{metrics.get('joint_accuracy', metrics.get('accuracy', 0.0)):.6f}",
        "type_pair_accuracy": f"{metrics.get('type_pair_accuracy', 0.0):.6f}",
        "relation_accuracy": f"{metrics.get('relation_accuracy', 0.0):.6f}",
        "loss": f"{loss:.6f}",
    }
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())


# =============================================================================
# LoggingFedAvg — FedAvg with per-round CSV logging
# =============================================================================


class LoggingFedAvg(fl.server.strategy.FedAvg):
    """FedAvg + per-round CSV log of weighted-average global metrics."""

    def __init__(
        self,
        results_dir: Optional[Path] = None,
        experiment_name: str = "cti_fl",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.results_dir = results_dir
        self.experiment_name = experiment_name

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List[Union[Tuple[ClientProxy, EvaluateRes], BaseException]],
    ):
        agg = super().aggregate_evaluate(server_round, results, failures)
        if agg is not None:
            loss, metrics = agg
            _append_global_row(
                server_round,
                metrics=dict(metrics) if metrics else {},
                loss=float(loss),
                results_dir=self.results_dir,
                experiment_name=self.experiment_name,
            )
            if server_round % 5 == 0 or server_round == 1:
                acc = metrics.get("accuracy", 0.0) if metrics else 0.0
                tp = metrics.get("type_pair_accuracy", 0.0) if metrics else 0.0
                rel = metrics.get("relation_accuracy", 0.0) if metrics else 0.0
                print(
                    f"  [Server] Round {server_round}: joint={acc:.4f} "
                    f"tp={tp:.4f} rel={rel:.4f} loss={loss:.4f}"
                )
        return agg


# =============================================================================
# Distributed-mode launcher
# =============================================================================


def start_server(
    num_clients: int = 4,
    num_rounds: int = 75,
    results_dir: Optional[Path] = None,
    experiment_name: str = "cti_fl",
    server_address: str = "0.0.0.0:8080",
) -> None:
    """Start a Flower server expecting ``num_clients`` distributed clients."""

    def on_fit_config_fn(rnd: int) -> Dict[str, int]:
        return {"round": rnd}

    strategy = LoggingFedAvg(
        results_dir=results_dir,
        experiment_name=experiment_name,
        fraction_fit=1.0,
        min_fit_clients=num_clients,
        fraction_evaluate=1.0,
        min_evaluate_clients=num_clients,
        min_available_clients=num_clients,
        accept_failures=False,
        evaluate_metrics_aggregation_fn=weighted_average_metrics,
        fit_metrics_aggregation_fn=weighted_average_metrics,
        on_fit_config_fn=on_fit_config_fn,
    )

    print("\n" + "=" * 60)
    print("CTI-GNN FEDERATED SERVER (Flower distributed mode)")
    print("=" * 60)
    print(f"  Address: {server_address}")
    print(f"  Clients: {num_clients}")
    print(f"  Rounds:  {num_rounds}")
    if results_dir is not None:
        print(f"  CSV:     {results_dir / f'{experiment_name}.csv'}")

    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--num-clients", type=int, default=4)
    p.add_argument("--rounds", type=int, default=75, dest="num_rounds")
    p.add_argument("--address", default="0.0.0.0:8080")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--experiment-name", default="cti_fl")
    args = p.parse_args()

    start_server(
        num_clients=args.num_clients,
        num_rounds=args.num_rounds,
        results_dir=Path(args.results_dir) if args.results_dir else None,
        experiment_name=args.experiment_name,
        server_address=args.address,
    )
