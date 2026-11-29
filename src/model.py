import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv, global_add_pool

from .graph import DESC_DIM, FP_DIM

HIDDEN = 128
LAYERS = 3
DROPOUT = 0.1
FEATURES = ["none", "descriptors", "fingerprints", "all"]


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


class FeatureEncoder(nn.Module):
    # graph embedding widened with whole-molecule descriptors or fingerprints
    def __init__(self, atom_dim, bond_dim, features, hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT):
        super().__init__()
        self.graph = GINEEncoder(atom_dim, bond_dim, hidden, layers, dropout)
        self.out_dim = hidden
        self.desc = self.fp = None
        if features in ("descriptors", "all"):
            self.desc = _mlp([DESC_DIM, 16], dropout)
            self.out_dim += 16
        if features in ("fingerprints", "all"):
            self.fp = _mlp([FP_DIM, 64], dropout)
            self.out_dim += 64

    def forward(self, data):
        parts = [self.graph(data)]
        if self.desc is not None:
            parts.append(torch.relu(self.desc(data.descriptors)))
        if self.fp is not None:
            parts.append(torch.relu(self.fp(data.fingerprint)))
        return torch.cat(parts, dim=-1)


def make_encoder(atom_dim, bond_dim, features, hidden, layers, dropout):
    # features="none" gives the plain encoder, so checkpoints trained before the
    # feature probe still load, their weights are not nested under .graph
    if features not in FEATURES:
        raise ValueError(features)
    if features == "none":
        return GINEEncoder(atom_dim, bond_dim, hidden, layers, dropout)
    return FeatureEncoder(atom_dim, bond_dim, features, hidden, layers, dropout)


class AbsoluteMPNN(nn.Module):
    def __init__(self, atom_dim, bond_dim, features="none", hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT):
        super().__init__()
        self.encoder = make_encoder(atom_dim, bond_dim, features, hidden, layers, dropout)
        self.head = _mlp([self.encoder.out_dim, 64, 1], dropout)

    def forward(self, data):
        return self.head(self.encoder(data)).squeeze(-1)


class DeltaMPNN(nn.Module):
    # one encoder for both molecules, the head reads the pair
    def __init__(self, atom_dim, bond_dim, head="concat", features="none", hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT):
        super().__init__()
        if head not in ("concat", "antisym"):
            raise ValueError(head)
        self.encoder = make_encoder(atom_dim, bond_dim, features, hidden, layers, dropout)
        self.head_kind = head
        size = self.encoder.out_dim
        width = 3 * size if head == "concat" else 2 * size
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