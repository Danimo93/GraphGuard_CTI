"""
GraphSAGE Encoder for CTI Knowledge Graphs

GraphSAGE (Graph Sample and AggregatE) encoder that learns node embeddings
using neighborhood sampling and aggregation. Unlike R-GCN, GraphSAGE does
NOT explicitly model relation types.

Based on: Hamilton et al., "Inductive Representation Learning on Large Graphs" (NeurIPS 2017)

The encoder is used by shared.py's LinkPredictionModel for multi-output
link prediction (type_pair + relation_type).

Usage:
    from ml.models.GNN.graphsage import GraphSAGE

    encoder = GraphSAGE(
        in_channels=128,
        hidden_channels=64,
        out_channels=32,
        num_relations=10,  # Stored but not used in forward pass
    )
    embeddings = encoder(x, edge_index)  # [num_nodes, 32]
"""

from __future__ import annotations


import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import SAGEConv
    HAS_TORCH_GEOMETRIC = True
except ImportError:
    HAS_TORCH_GEOMETRIC = False
    SAGEConv = None


# =============================================================================
# GraphSAGE Encoder
# =============================================================================

class GraphSAGE(nn.Module):
    """
    GraphSAGE Encoder.

    Learns node embeddings using sampling and aggregation from neighbors.
    Does NOT use relation types (unlike R-GCN).

    Args:
        in_channels: Input feature dimension per node
        hidden_channels: Hidden layer dimension
        out_channels: Output embedding dimension
        num_relations: Number of edge/relation types (stored but not used)
        num_layers: Number of GraphSAGE layers
        dropout: Dropout probability
        aggr: Aggregation function ('mean', 'max', 'lstm')
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_relations: int,
        num_layers: int = 2,
        dropout: float = 0.2,
        aggr: str = 'mean',
    ):
        super().__init__()

        if not HAS_TORCH_GEOMETRIC:
            raise ImportError(
                "torch_geometric is required for GraphSAGE. "
                "Install with: pip install torch-geometric"
            )

        self.num_layers = num_layers
        self.dropout = dropout
        self.num_relations = num_relations  # Stored but not used

        # Build GraphSAGE layers
        self.convs = nn.ModuleList()

        # First layer: in_channels -> hidden_channels
        self.convs.append(
            SAGEConv(in_channels, hidden_channels, aggr=aggr)
        )

        # Middle layers: hidden_channels -> hidden_channels
        for _ in range(num_layers - 2):
            self.convs.append(
                SAGEConv(hidden_channels, hidden_channels, aggr=aggr)
            )

        # Last layer: hidden_channels -> out_channels
        if num_layers > 1:
            self.convs.append(
                SAGEConv(hidden_channels, out_channels, aggr=aggr)
            )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor = None,  # Ignored - kept for API compatibility
    ) -> torch.Tensor:
        """
        Compute node embeddings.

        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge connectivity [2, num_edges]
            edge_type: IGNORED - kept for API compatibility with R-GCN

        Returns:
            Node embeddings [num_nodes, out_channels]
        """
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.gelu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Last layer without activation
        x = self.convs[-1](x, edge_index)
        return x

    def embed(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor = None,
    ) -> torch.Tensor:
        """Alias for forward() - get node embeddings."""
        return self.forward(x, edge_index, edge_type)