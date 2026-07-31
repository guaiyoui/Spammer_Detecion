"""The two-layer Jumping-Knowledge GraphSAGE classifier used by v4."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphSAGE(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 256, dropout: float = .3) -> None:
        super().__init__()
        self.dropout = dropout
        # Kept solely to preserve v2B's parameter-initialisation sequence.
        # It is not read by the forward path or by any loss.
        self.cluster_layer = nn.Parameter(torch.empty(2, 2 * hidden))
        nn.init.xavier_normal_(self.cluster_layer)
        self.convs = nn.ModuleList((SAGEConv(input_dim, hidden), SAGEConv(hidden, hidden)))
        self.bns = nn.ModuleList((nn.BatchNorm1d(hidden), nn.BatchNorm1d(hidden)))
        self.jump = nn.Linear(2 * hidden, 2)
        self.node_embedding: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        layers = []
        for conv, bn in zip(self.convs, self.bns):
            x = F.dropout(F.relu(bn(conv(x, edge_index))), p=self.dropout, training=self.training)
            layers.append(x)
        self.node_embedding = torch.cat(layers, dim=1)
        return self.jump(self.node_embedding)
