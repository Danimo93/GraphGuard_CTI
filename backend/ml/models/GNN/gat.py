"""
GAT Encoder for CTI Knowledge Graphs

Graph Attention Network encoder that learns node embeddings using
attention-weighted message passing. Unlike R-GCN, GAT does NOT
explicitly model relation types.

Based on: Veličković et al., "Graph Attention Networks" (ICLR 2018)

The encoder is used by shared.py's LinkPredictionModel for multi-output
link prediction (type_pair + relation_type).

Usage:
    from ml.models.GNN.gat import GAT

    encoder = GAT(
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
    # Original GATConv (Veličković et al., ICLR 2018). GATv2 was tested but
    # required ~2× memory due to the non-factorizable attention computation,
    # which OOM'd on a 32 GB M1 Pro. The dropout and last-layer head fixes
    # below are the meaningful changes for type_pair accuracy on heterogeneous
    # CTI graphs; the v1/v2 swap was orthogonal and reverted.
    from torch_geometric.nn import GATConv
    HAS_TORCH_GEOMETRIC = True
except ImportError:
    HAS_TORCH_GEOMETRIC = False
    GATConv = None


# =============================================================================
# GAT Encoder
# =============================================================================

class GAT(nn.Module):
    """
    Graph Attention Network Encoder.

    Learns node embeddings using attention-weighted message passing.
    Does NOT use relation types (unlike R-GCN).

    Args:
        in_channels: Input feature dimension per node
        hidden_channels: Hidden layer dimension
        out_channels: Output embedding dimension
        num_relations: Number of edge/relation types (stored but not used)
        num_layers: Number of GAT layers
        heads: Number of attention heads
        dropout: Dropout probability
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_relations: int,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()

        if not HAS_TORCH_GEOMETRIC:
            raise ImportError(
                "torch_geometric is required for GAT. "
                "Install with: pip install torch-geometric"
            )

        self.num_layers = num_layers
        self.dropout = dropout
        self.num_relations = num_relations  # Stored but not used

        # Build GAT layers.
        # NOTE: dropout=0.0 is passed to *Conv layers because the `dropout` arg
        # in PyG's GAT(v2)Conv applies to *attention weights*, not features.
        # On heterogeneous KGs that breaks self-loop attention and smears the
        # node-type signal needed for trivially-solvable type_pair prediction.
        # Feature dropout is still applied between layers in forward().
        self.convs = nn.ModuleList()

        # First layer: in_channels -> hidden_channels
        self.convs.append(
            GATConv(in_channels, hidden_channels, heads=heads, dropout=0.0)
        )

        # Middle layers: hidden_channels * heads -> hidden_channels
        for _ in range(num_layers - 2):
            self.convs.append(
                GATConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=0.0)
            )

        # Last layer: hidden_channels * heads -> out_channels
        # Average over all heads (concat=False) instead of collapsing to 1 head.
        if num_layers > 1:
            self.convs.append(
                GATConv(hidden_channels * heads, out_channels, heads=heads, concat=False, dropout=0.0)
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
            x = F.elu(x)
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