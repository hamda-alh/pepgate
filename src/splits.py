import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

from .monomers import PROCESSED

RDLogger.DisableLog("rdApp.*")

FRACTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}
HELD_OUT = ["val", "test"]


def _fingerprints(smiles_list):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    return [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles_list]


def _assign(groups, fractions, total):
    # biggest group first, always into whichever partition is furthest below target
    out = {}
    filled = {k: 0 for k in fractions}
    for members in sorted(groups, key=len, reverse=True):
        deficit = {k: fractions[k] * total - filled[k] for k in fractions}
        pick = max(deficit, key=deficit.get)
        for m in members:
            out[m] = pick
        filled[pick] += len(members)
    return out


def identity_split(peptides, seed=0, fractions=FRACTIONS):
    # in-distribution: random over molecules, all study rows of a molecule stay together
    ids = sorted(peptides.structure_id.unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    return _assign([[i] for i in ids], fractions, len(ids))


def scaffold_split(peptides, cutoff=0.4, fractions=FRACTIONS):
    # out-of-distribution: butina clusters of similar molecules move as one block
    mols = peptides.drop_duplicates("structure_id").sort_values("structure_id")
    ids = mols.structure_id.tolist()
    fps = _fingerprints(mols.canonical_smiles.tolist())

    dists = []
    for i in range(1, len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1 - s for s in sims)

    clusters = Butina.ClusterData(dists, len(fps), cutoff, isDistData=True)
    groups = [[ids[i] for i in c] for c in clusters]
    cluster_of = {m: k for k, g in enumerate(groups) for m in g}
    return _assign(groups, fractions, len(ids)), cluster_of


def training_pairs(pairs, split_map):
    # a training pair needs both molecules inside the training partition
    a = pairs.a_id.map(split_map)
    b = pairs.b_id.map(split_map)
    return pairs[(a == "train") & (b == "train")].reset_index(drop=True)


def _directed(pairs):
    # every pair seen from both ends, so either molecule can act as the parent
    forward = pairs.rename(columns={"a_id": "parent_id", "b_id": "candidate_id",
                                    "pampa_a": "parent_pampa", "pampa_b": "candidate_pampa"})
    reverse = pairs.rename(columns={"b_id": "parent_id", "a_id": "candidate_id",
                                    "pampa_b": "parent_pampa", "pampa_a": "candidate_pampa"})
    return pd.concat([forward, reverse], ignore_index=True)


def build_pools(pairs, split_map, mode="within", min_candidates=2):
    # within: parent and candidates all held out, the harder claim
    # train_parent: parent is a measured training molecule, candidates held out
    d = _directed(pairs)
    d["parent_split"] = d.parent_id.map(split_map)
    d["candidate_split"] = d.candidate_id.map(split_map)
    d = d[d.candidate_split.isin(HELD_OUT)]
    if mode == "within":
        d = d[d.parent_split == d.candidate_split]
    else:
        d = d[d.parent_split == "train"]

    d = d.rename(columns={"candidate_split": "split"})
    n = d.groupby(["split", "source", "parent_id"]).candidate_id.transform("nunique")
    pools = d[n >= min_candidates].copy()
    pools["gain"] = pools.candidate_pampa - pools.parent_pampa
    cols = ["split", "source", "parent_id", "candidate_id", "parent_pampa",
            "candidate_pampa", "gain", "edit", "position", "length", "pair_id"]
    return pools[cols].reset_index(drop=True)


def save(split_map, train_pairs, pools, name, cluster_of=None):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    s = pd.Series(split_map, name="split").rename_axis("structure_id").reset_index()
    if cluster_of:
        s["cluster"] = s.structure_id.map(cluster_of)
    s.to_csv(PROCESSED / f"split_{name}.csv", index=False)
    train_pairs.to_csv(PROCESSED / f"train_pairs_{name}.csv", index=False)
    pools.to_csv(PROCESSED / f"pools_{name}.csv", index=False)
