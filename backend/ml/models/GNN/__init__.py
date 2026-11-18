"""
GNN Models for CTI Knowledge Graphs

Architecture:
    rgcn.py      — R-GCN encoder
    gat.py       — GAT encoder
    graphsage.py — GraphSAGE encoder
    data.py      — Data loading, features, labels, splitting
    engine.py    — Training loop and evaluation
    train.py     — Orchestration, grid search, CLI
    debiased_negative_sampling.py — Type-constrained negative sampling
                                     (lives in cti_pipeline/unification/)
"""

from .rgcn import RGCN
from .gat import GAT

try:
    from .graphsage import GraphSAGE
except ImportError:
    pass