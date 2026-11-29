import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv, global_add_pool

HIDDEN = 128
LAYERS = 3
DROPOUT = 0.1


def _mlp(sizes, dropout):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers += [nn.ReLU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers)


class GINEEncoder(nn.Module):
    def __init__(self, atom_dim, bond_dim, hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT):
        super().__init__()
        self.proj = nn.Linear(atom_dim, hidden)
        self.convs = nn.ModuleList(
            GINEConv(_mlp([hidden, hidden, hidden], dropout), edge_dim=bond_dim)
            for _ in range(layers)
        )
        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden

    def forward(self, data):
        h = self.proj(data.x)
        for conv in self.convs:
            h = self.dropout(torch.relu(conv(h, data.edge_index, data.edge_attr)))
        # sum pooling, so shared substructures contribute the same amount to both ends of a pair
        return global_add_pool(h, data.batch)


class AbsoluteMPNN(nn.Module):
    def __init__(self, atom_dim, bond_dim, hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT):
        super().__init__()
        self.encoder = GINEEncoder(atom_dim, bond_dim, hidden, layers, dropout)
        self.head = _mlp([hidden, 64, 1], dropout)

    def forward(self, data):
        return self.head(self.encoder(data)).squeeze(-1)


class DeltaMPNN(nn.Module):
    # one encoder for both molecules, the head reads the pair
    def __init__(self, atom_dim, bond_dim, head="concat", hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT):
        super().__init__()
        if head not in ("concat", "antisym"):
            raise ValueError(head)
        self.encoder = GINEEncoder(atom_dim, bond_dim, hidden, layers, dropout)
        self.head_kind = head
        width = 3 * hidden if head == "concat" else 2 * hidden
        self.head = _mlp([width, 128, 64, 1], dropout)

    def _q(self, a, b):
        return self.head(torch.cat([a, b], dim=-1)).squeeze(-1)

    def score(self, hp, hc):
        if self.head_kind == "concat":
            return self.head(torch.cat([hp, hc, hc - hp], dim=-1)).squeeze(-1)
        # antisymmetric by construction: g(p,c) = -g(c,p) and g(p,p) = 0
        return 0.5 * (self._q(hp, hc) - self._q(hc, hp))

    def forward(self, parent, child):
        return self.score(self.encoder(parent), self.encoder(child))


def build_model(name, atom_dim, bond_dim, **kwargs):
    if name == "absolute":
        return AbsoluteMPNN(atom_dim, bond_dim, **kwargs)
    if name.startswith("delta_"):
        return DeltaMPNN(atom_dim, bond_dim, head=name.split("_", 1)[1], **kwargs)
    raise ValueError(name)
