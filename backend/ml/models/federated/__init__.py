"""
Federated Graph Learning for CTI Knowledge Graphs.

Privacy-preserving GNN training where each client (organization) holds a
slice of the CTI training-edge stream. All clients see the same four
sources in proportion to their slice — the federation is by edge volume,
not by source provenance.

The federated pipeline shares its data path with the centralized GNN
pipeline. The only difference is:
    - Training edges are split across clients.
    - Each client's local message-passing uses its own slice.
    - FedAvg / FedProx aggregates weight updates across clients.

Everything else — feature matrix, label vocab, edge features,
negatives, val/test sets — is identical to centralized.

Two modes:
    1. Simulation (recommended for thesis experiments) — train_federated.py
    2. Distributed (separate processes)                — server.py + client.py
"""

from .splits_loader import slice_train_across_clients, summarise_partition
from .client import FederatedClient
from .server import LoggingFedAvg, start_server, weighted_average_metrics
from ml.models.shared import LinkPredictionModel, MultiOutputLinkPredictor

try:
    from .client import FlowerClientAdapter, HAS_FLOWER
except ImportError:
    FlowerClientAdapter = None  # type: ignore
    HAS_FLOWER = False

__all__ = [
    "slice_train_across_clients",
    "summarise_partition",
    "FederatedClient",
    "FlowerClientAdapter",
    "HAS_FLOWER",
    "LoggingFedAvg",
    "start_server",
    "weighted_average_metrics",
    "LinkPredictionModel",
    "MultiOutputLinkPredictor",
]
