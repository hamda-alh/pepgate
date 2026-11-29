import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

RDLogger.DisableLog("rdApp.*")

FP_BITS = 2048
RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]


def ends(df):
    # pair tables use a_id/b_id, pool tables use parent_id/candidate_id
    if "parent_id" in df.columns:
        return df.parent_id.values, df.candidate_id.values, df.gain.values
    return df.a_id.values, df.b_id.values, df.delta.values


def both_directions(pairs):
    p, c, d = ends(pairs)
    tok_a = pairs.tok_a.values if "tok_a" in pairs else np.full(len(pairs), None)
    tok_b = pairs.tok_b.values if "tok_b" in pairs else np.full(len(pairs), None)
    fwd = pd.DataFrame({"p": p, "c": c, "d": d, "from": tok_a, "to": tok_b, "edit": pairs.edit.values})
    rev = pd.DataFrame({"p": c, "c": p, "d": -d, "from": tok_b, "to": tok_a, "edit": pairs.edit.values})
    return pd.concat([fwd, rev], ignore_index=True)


def fingerprints(peptides, bits=FP_BITS):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits, includeChirality=True)
    out = {}
    for sid, smi in zip(peptides.structure_id, peptides.canonical_smiles):
        if sid not in out:
            fp = gen.GetFingerprint(Chem.MolFromSmiles(smi))
            out[sid] = np.frombuffer(fp.ToBitString().encode(), "u1") - ord("0")
    return out


def predict_zero(df):
    return np.zeros(len(df))


def _snap(means, tol=1e-9):
    # a class with no net direction averages to exactly zero, do not let float noise give it a sign
    return {k: (0.0 if abs(v) < tol else v) for k, v in means.items()}


class MatchedPair:
    # classical matched-molecular-pair lookup: what did this exact swap do on average before?
    def __init__(self, min_count=2):
        self.min_count = min_count

    def fit(self, train_pairs, monomers):
        d = both_directions(train_pairs)
        # methylation has a direction, so record whether the swap adds or removes the methyl
        nme = monomers.is_nme.to_dict()
        d["klass"] = [
            f"{e}:{'add' if nme.get(t) and not nme.get(f) else 'remove' if nme.get(f) and not nme.get(t) else 'na'}"
            for e, f, t in zip(d.edit, d["from"], d.to)
        ]
        swap = d.groupby(["from", "to"]).d.agg(["mean", "size"])
        self.swap = _snap(swap[swap["size"] >= self.min_count]["mean"].to_dict())
        self.klass = _snap(d.groupby("klass").d.mean().to_dict())
        self.monomers = monomers
        return self

    def predict(self, df):
        nme = self.monomers.is_nme.to_dict()
        out = []
        for f, t, e in zip(df.tok_from, df.tok_to, df.edit):
            if (f, t) in self.swap:
                out.append(self.swap[(f, t)])
                continue
            direction = "add" if nme.get(t) and not nme.get(f) else "remove" if nme.get(f) and not nme.get(t) else "na"
            out.append(self.klass.get(f"{e}:{direction}", 0.0))
        return np.array(out)


class FingerprintDelta:
    # difference of the two fingerprints, regressed onto the measured change
    def __init__(self, kind="ridge", seed=0):
        self.kind = kind
        self.seed = seed

    def _x(self, p, c, fps):
        return np.stack([fps[b].astype(np.int8) - fps[a].astype(np.int8) for a, b in zip(p, c)])

    def fit(self, train_pairs, fps, val_pairs=None):
        d = both_directions(train_pairs)
        x, y = self._x(d.p, d.c, fps), d.d.values
        if self.kind == "ridge":
            # no intercept, so reversing a pair flips the prediction exactly
            best, self.model = None, None
            for alpha in RIDGE_ALPHAS:
                m = Ridge(alpha=alpha, fit_intercept=False).fit(x, y)
                if val_pairs is None:
                    self.model, self.alpha = m, alpha
                    break
                vp, vc, vy = ends(val_pairs)
                mae = np.abs(m.predict(self._x(vp, vc, fps)) - vy).mean()
                if best is None or mae < best:
                    best, self.model, self.alpha = mae, m, alpha
        else:
            self.model = RandomForestRegressor(
                n_estimators=300, min_samples_leaf=2, max_features="sqrt", random_state=self.seed, n_jobs=-1
            ).fit(x, y)
        self.fps = fps
        return self

    def predict(self, df):
        p, c, _ = ends(df)
        return self.model.predict(self._x(p, c, self.fps))


def attach_tokens(pools, pairs):
    # pools lose the token columns, join them back so the lookup baseline can work
    key = pairs.set_index("pair_id")[["a_id", "tok_a", "tok_b"]]
    joined = pools.join(key, on="pair_id")
    forward = joined.parent_id == joined.a_id
    out = pools.copy()
    out["tok_from"] = np.where(forward, joined.tok_a, joined.tok_b)
    out["tok_to"] = np.where(forward, joined.tok_b, joined.tok_a)
    return out