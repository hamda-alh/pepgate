import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

from .graph import ATOM_DIM, BOND_DIM
from .model import build_model
from .monomers import ROOT

MODELS = ROOT / "models"
RESULTS = ROOT / "results" / "runs"

EPOCHS = 200
PATIENCE = 25
MIN_DELTA = 1e-4
BATCH = 32
LR = 1e-3
PAIRS_PER_EPOCH = 6000


def _batches(n, size, rng=None):
    idx = np.arange(n)
    if rng is not None:
        rng.shuffle(idx)
    for i in range(0, n, size):
        yield idx[i : i + size]


def _encode_unique(encoder, graphs, ids):
    # a molecule shows up in many pairs, encode it once per batch and index into it
    uniq = list(dict.fromkeys(ids))
    pos = {s: i for i, s in enumerate(uniq)}
    h = encoder(Batch.from_data_list([graphs[s] for s in uniq]))
    return h, [pos[s] for s in ids]


def scale_descriptors(graphs, train_ids):
    # descriptors are on wildly different scales, fit on training molecules only
    x = torch.cat([graphs[i].descriptors for i in train_ids])
    mean, std = x.mean(0, keepdim=True), x.std(0, keepdim=True).clamp(min=1e-6)
    for g in graphs.values():
        g.descriptors = (g.descriptors - mean) / std
    return mean.tolist()[0], std.tolist()[0]


class Norm:
    def __init__(self, values):
        self.mean = float(np.mean(values))
        self.std = float(np.std(values)) or 1.0

    def encode(self, y):
        return (y - self.mean) / self.std

    def decode(self, z):
        return z * self.std + self.mean


def _run(model, step_fn, eval_fn, epochs, patience, tag, config):
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    history, best, best_epoch, bad = [], float("inf"), -1, 0
    state = None
    start = time.time()

    for epoch in range(epochs):
        model.train()
        loss = step_fn(opt)
        model.eval()
        with torch.no_grad():
            train_mae, val_mae = eval_fn()
        history.append({"epoch": epoch, "loss": loss, "train_mae": train_mae, "val_mae": val_mae})

        if val_mae < best - MIN_DELTA:
            best, best_epoch, bad = val_mae, epoch, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(state)
    meta = {**config, "best_epoch": best_epoch, "best_val_mae": best, "epochs_run": len(history),
            "seconds": round(time.time() - start, 1)}
    _save(model, history, meta, tag)
    return meta


def _save(model, history, meta, tag):
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, MODELS / f"{tag}.pt")
    pd.DataFrame(history).to_csv(RESULTS / f"{tag}_history.csv", index=False)
    (RESULTS / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2))


def train_absolute(graphs, train_df, val_df, seed=0, tag="absolute", epochs=EPOCHS, patience=PATIENCE,
                   features="none"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model("absolute", ATOM_DIM, BOND_DIM, features=features)
    norm = Norm(train_df.pampa.values)

    tr_ids, tr_y = train_df.structure_id.tolist(), torch.tensor(norm.encode(train_df.pampa.values), dtype=torch.float)
    va_ids, va_y = val_df.structure_id.tolist(), val_df.pampa.values

    def step(opt):
        total = 0.0
        for sel in _batches(len(tr_ids), BATCH, rng):
            batch = Batch.from_data_list([graphs[tr_ids[i]] for i in sel])
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(batch), tr_y[sel])
            loss.backward()
            opt.step()
            total += loss.detach().item() * len(sel)
        return total / len(tr_ids)

    def predict(ids):
        out = []
        for sel in _batches(len(ids), 128):
            out.append(model(Batch.from_data_list([graphs[ids[i]] for i in sel])))
        return norm.decode(torch.cat(out).numpy())

    def evaluate():
        return (
            float(np.abs(predict(tr_ids) - train_df.pampa.values).mean()),
            float(np.abs(predict(va_ids) - va_y).mean()),
        )

    config = {"model": "absolute", "features": features, "seed": seed,
              "target_mean": norm.mean, "target_std": norm.std,
              "n_train": len(tr_ids), "n_val": len(va_ids)}
    return _run(model, step, evaluate, epochs, patience, tag, config)


def train_delta(graphs, train_pairs, val_pairs, name="delta_concat", seed=0, tag=None,
                epochs=EPOCHS, patience=PATIENCE, pairs_per_epoch=PAIRS_PER_EPOCH, features="none"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tag = tag or f"{name}_seed{seed}"
    model = build_model(name, ATOM_DIM, BOND_DIM, features=features)

    # both orientations, so the model never assumes a fixed parent/child order
    tr = pd.concat(
        [
            train_pairs.rename(columns={"a_id": "p", "b_id": "c"}).assign(d=train_pairs.delta),
            train_pairs.rename(columns={"b_id": "p", "a_id": "c"}).assign(d=-train_pairs.delta),
        ],
        ignore_index=True,
    )[["p", "c", "d"]]
    # normalise on the augmented set: its mean is exactly 0, which keeps the
    # antisymmetric head antisymmetric after denormalisation
    norm = Norm(tr.d.values)
    va = val_pairs.rename(columns={"parent_id": "p", "candidate_id": "c"}).assign(d=val_pairs.gain)[["p", "c", "d"]]

    def step(opt):
        # subsample pairs each epoch, every pair is still seen many times over a full run
        take = min(pairs_per_epoch, len(tr))
        sub = tr.iloc[rng.choice(len(tr), take, replace=False)]
        p, c, d = sub.p.tolist(), sub.c.tolist(), torch.tensor(norm.encode(sub.d.values), dtype=torch.float)
        total = 0.0
        for sel in _batches(take, BATCH, rng):
            ids = [p[i] for i in sel] + [c[i] for i in sel]
            h, order = _encode_unique(model.encoder, graphs, ids)
            k = len(sel)
            opt.zero_grad()
            pred = model.score(h[order[:k]], h[order[k:]])
            loss = torch.nn.functional.mse_loss(pred, d[sel])
            loss.backward()
            opt.step()
            total += loss.detach().item() * k
        return total / take

    def predict(df):
        out = []
        for sel in _batches(len(df), 256):
            ids = df.p.values[sel].tolist() + df.c.values[sel].tolist()
            h, order = _encode_unique(model.encoder, graphs, ids)
            k = len(sel)
            out.append(model.score(h[order[:k]], h[order[k:]]))
        return norm.decode(torch.cat(out).numpy())

    def evaluate():
        probe = tr.iloc[rng.choice(len(tr), min(4000, len(tr)), replace=False)]
        return (
            float(np.abs(predict(probe) - probe.d.values).mean()),
            float(np.abs(predict(va) - va.d.values).mean()),
        )

    config = {"model": name, "features": features, "seed": seed,
              "target_mean": norm.mean, "target_std": norm.std,
              "n_train_pairs": len(tr), "n_val_pairs": len(va), "pairs_per_epoch": pairs_per_epoch}
    return _run(model, step, evaluate, epochs, patience, tag, config)


def load_model(tag, device="cpu"):
    blob = torch.load(MODELS / f"{tag}.pt", map_location=device, weights_only=False)
    meta = blob["meta"]
    model = build_model(meta["model"], ATOM_DIM, BOND_DIM, features=meta.get("features", "none"))
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, meta


def predict_molecules(model, meta, graphs, ids, batch=128):
    # absolute pampa for one molecule at a time
    out = []
    with torch.no_grad():
        for sel in _batches(len(ids), batch):
            out.append(model(Batch.from_data_list([graphs[ids[i]] for i in sel])))
    return torch.cat(out).numpy() * meta["target_std"] + meta["target_mean"]


def predict_pairs(model, meta, graphs, parent_ids, child_ids, batch=256):
    # delta for parent -> child, same unique-molecule trick as training
    out = []
    with torch.no_grad():
        for sel in _batches(len(parent_ids), batch):
            ids = [parent_ids[i] for i in sel] + [child_ids[i] for i in sel]
            h, order = _encode_unique(model.encoder, graphs, ids)
            k = len(sel)
            out.append(model.score(h[order[:k]], h[order[k:]]))
    return torch.cat(out).numpy() * meta["target_std"] + meta["target_mean"]