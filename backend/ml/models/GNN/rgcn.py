"""
R-GCN Encoder for CTI Knowledge Graphs

Relational Graph Convolutional Network encoder that learns node embeddings
capturing both node features and graph structure with multiple relation types.

Based on: Schlichtkrull et al., "Modeling Relational Data with Graph Convolutional Networks"

The encoder is used by shared.py's LinkPredictionModel for multi-output
link prediction (type_pair + relation_type).

Usage:
    from ml.models.GNN.rgcn import RGCN

    encoder = RGCN(
        in_channels=128,
        hidden_channels=64,
        out_channels=32,
        num_relations=10,
    )
    embeddings = encoder(x, edge_index, edge_type)  # [num_nodes, 32]
"""

from __future__ import annotations


import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import RGCNConv
    HAS_TORCH_GEOMETRIC = True
except ImportError:
    HAS_TORCH_GEOMETRIC = False
    RGCNConv = None


# =============================================================================
# R-GCN Encoder (Shared by all tasks)
# =============================================================================

class RGCN(nn.Module):
    """
    Relational Graph Convolutional Network Encoder.

    Learns node embeddings that capture both node features and
    graph structure with multiple relation types.

    Args:
        in_channels: Input feature dimension per node
        hidden_channels: Hidden layer dimension
        out_channels: Output embedding dimension
        num_relations: Number of edge/relation types in the graph
        num_layers: Number of R-GCN layers (depth)
        num_bases: Number of basis matrices for weight decomposition
                   (reduces parameters, prevents overfitting)
        dropout: Dropout probability between layers

    Example:
        >> encoder = RGCN(in_channels=128, hidden_channels=64,
        ...                out_channels=32, num_relations=10)
        >> x = torch.randn(1000, 128)  # 1000 nodes, 128 features each
        >> edge_index = torch.randint(0, 1000, (2, 5000))  # 5000 edges
        >> edge_type = torch.randint(0, 10, (5000,))  # relation types
        >> embeddings = encoder(x, edge_index, edge_type)  # [1000, 32]
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_relations: int,
        num_layers: int = 8,
        num_bases: int = 8,
        dropout: float = 0.2,
    ):
        super().__init__()

        if not HAS_TORCH_GEOMETRIC:
            raise ImportError(
                "torch_geometric is required for R-GCN. "
                "Install with: pip install torch-geometric"
            )

        self.num_layers = num_layers
        self.dropout = dropout

        # Build R-GCN layers
        self.convs = nn.ModuleList()

        # First layer: in_channels -> hidden_channels
        self.convs.append(
            RGCNConv(in_channels, hidden_channels, num_relations, num_bases=num_bases)
        )

        # Middle layers: hidden_channels -> hidden_channels
        for _ in range(num_layers - 2):
            self.convs.append(
                RGCNConv(hidden_channels, hidden_channels, num_relations, num_bases=num_bases)
            )

        # Last layer: hidden_channels -> out_channels
        if num_layers > 1:
            self.convs.append(
                RGCNConv(hidden_channels, out_channels, num_relations, num_bases=num_bases)
            )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute node embeddings.

        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge connectivity [2, num_edges]
            edge_type: Relation type per edge [num_edges]

        Returns:
            Node embeddings [num_nodes, out_channels]
        """
        # Pass through all layers except the last
        for conv in self.convs[:-1]:
            x = conv(x, edge_index, edge_type)
            x = F.gelu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Last layer without activation (let downstream task decide)
        x = self.convs[-1](x, edge_index, edge_type)
        return x

    def embed(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        """Alias for forward() - get node embeddings."""
        return self.forward(x, edge_index, edge_type)