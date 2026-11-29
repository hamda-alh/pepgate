import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import Batch

from src import metrics
from src.edits import enumerate_edits
from src.graph import to_graph
from src.model import build_model
from src.monomers import PROCESSED, edit_type, load_monomers

FAILED = []


def check(name, ok, detail=""):
    if not ok:
        FAILED.append(name)
    print(f"  {'pass' if ok else 'FAIL'}  {name:<46} {detail}")


def check_monomers(monomers):
    # symbol spelling is unreliable, so edit typing reads structure instead
    print("\nmonomer vocabulary")
    check("every monomer parses", monomers.skeleton.notna().all(), f"{len(monomers)} monomers")
    check("n-methyl detection", int(monomers.is_nme.sum()) > 60, f"{int(monomers.is_nme.sum())} flagged")

    known = [("L", "dL", "D<->L"), ("L", "meL", "NMe"), ("L", "Me_dL", "D+NMe"),
             ("dL", "Me_dL", "NMe"), ("G", "Sar", "NMe"), ("L", "F", "substitution")]
    wrong = [(a, b, edit_type(a, b, monomers)) for a, b, want in known
             if edit_type(a, b, monomers) != want]
    check("edit typing on known swaps", not wrong, str(wrong) if wrong else f"{len(known)}/{len(known)}")


def check_pairs(pairs, monomers):
    # a bad pair table poisons everything downstream and never raises an error
    print("\npairs")
    check("pairs exist", len(pairs) > 0, f"{len(pairs)} pairs, {pairs.source.nunique()} sources")
    check("no self pairs", not (pairs.a_id == pairs.b_id).any())
    check("the two tokens differ", (pairs.tok_a != pairs.tok_b).all())
    check("both tokens in the vocabulary",
          pairs.tok_a.isin(monomers.index).all() and pairs.tok_b.isin(monomers.index).all())
    check("delta matches the two labels", np.allclose(pairs.delta, pairs.pampa_b - pairs.pampa_a))

    unordered = [tuple(sorted(x)) for x in zip(pairs.a_id, pairs.b_id)]
    check("no pair counted twice",
          not pairs.assign(k=unordered).duplicated(["source", "k"]).any())


def check_graphs(smi, pairs):
    # if the graph cannot see an edit, the model silently predicts noise for it
    print("\ngraphs")
    sample = smi.sample(min(300, len(smi)), random_state=0)
    graphs = {k: to_graph(v) for k, v in sample.items()}
    check("all graphs build", all(g is not None for g in graphs.values()), f"{len(graphs)} sampled")
    check("edges are bidirectional", all(g.num_edges % 2 == 0 for g in graphs.values()))

    # d/l pairs have identical formulas, only the cip labels tell them apart
    stereo = pairs[pairs.edit == "D<->L"].head(100)
    distinct = same_size = 0
    for a, b in zip(stereo.a_id, stereo.b_id):
        ga, gb = to_graph(smi[a]), to_graph(smi[b])
        same_size += ga.num_nodes == gb.num_nodes
        distinct += sorted(map(tuple, ga.x.tolist())) != sorted(map(tuple, gb.x.tolist()))
    check("stereo pairs are distinguishable", distinct == len(stereo),
          f"{distinct}/{len(stereo)}, same atom count in {same_size}")

    # the same molecule written two ways must give the same features
    invariant = 0
    for s in sample.head(40):
        shuffled = Chem.MolToSmiles(Chem.MolFromSmiles(s), doRandom=True, canonical=False)
        a, b = to_graph(s), to_graph(shuffled)
        invariant += sorted(map(tuple, a.x.tolist())) == sorted(map(tuple, b.x.tolist()))
    check("graphs ignore smiles atom order", invariant == 40, f"{invariant}/40")


def check_model(smi):
    # the antisymmetric head's guarantee is easy to break and invisible when it is
    print("\nmodel")
    torch.manual_seed(0)
    gs = [to_graph(s) for s in smi.head(8)]
    parent, child = Batch.from_data_list(gs[:4]), Batch.from_data_list(gs[4:])
    model = build_model("delta_antisym", gs[0].x.shape[1], gs[0].edge_attr.shape[1]).eval()
    with torch.no_grad():
        forward, reverse, self_pair = model(parent, child), model(child, parent), model(parent, parent)
    check("g(P,C) = -g(C,P)", float((forward + reverse).abs().max()) < 1e-6)
    check("g(P,P) = 0", float(self_pair.abs().max()) < 1e-6)


def check_splits():
    # leakage here would inflate every result without any visible symptom
    print("\nsplits and pools")
    for name, mode in [("identity", "train_parent"), ("scaffold", "within")]:
        if not (PROCESSED / f"split_{name}.csv").exists():
            continue
        where = pd.read_csv(PROCESSED / f"split_{name}.csv").set_index("structure_id").split.to_dict()
        train_pairs = pd.read_csv(PROCESSED / f"train_pairs_{name}.csv")
        pools = pd.read_csv(PROCESSED / f"pools_{name}.csv")
        held_out = {k for k, v in where.items() if v != "train"}

        check(f"{name}: training pairs stay in train",
              not (set(train_pairs.a_id) | set(train_pairs.b_id)) & held_out, f"{len(train_pairs)} pairs")
        check(f"{name}: every candidate is held out",
              pools.candidate_id.map(where).isin(["val", "test"]).all())
        check(f"{name}: parents match mode '{mode}'",
              (pools.parent_id.map(where) == "train").all() if mode == "train_parent"
              else (pools.parent_id.map(where) == pools.candidate_id.map(where)).all())
        check(f"{name}: two or more candidates per pool",
              pools.groupby(["split", "source", "parent_id"]).candidate_id.nunique().min() >= 2)


def check_metrics():
    # predictors whose answer we know in advance, to prove the policies are wired up right
    print("\nmetrics")
    pools = pd.read_csv(PROCESSED / "pools_identity.csv").query("split == 'val'")
    perfect = metrics.evaluate_pools(pools.assign(pred_delta=pools.gain))
    never = metrics.evaluate_pools(pools.assign(pred_delta=0.0))
    noise = metrics.evaluate_pools(
        pools.assign(pred_delta=np.random.default_rng(0).normal(size=len(pools))))

    check("perfect predictor reaches the oracle",
          np.isclose(perfect.forced_gain.mean(), perfect.oracle_forced.mean()))
    check("perfect predictor has zero regret", np.isclose(perfect.optional_regret.mean(), 0))
    check("zero predictor never edits", not never.edited.any())

    got = metrics.optimization_metrics(noise)
    check("random predictor matches its own bound",
          abs(got["forced_gain"] - got["random_forced"]) < 0.05,
          f"{got['forced_gain']:+.3f} vs {got['random_forced']:+.3f}")


def check_edit_enumeration(smi, pairs):
    # the tool is only credible if it rebuilds analogs chemists actually made
    print("\nedit enumeration")
    sample = pairs[pairs.edit.isin(["NMe", "D<->L", "D+NMe"])].sample(400, random_state=0)
    cache, hits = {}, 0
    for a, b in zip(sample.a_id, sample.b_id):
        if a not in cache:
            cache[a] = {e["smiles"] for e in enumerate_edits(smi[a])}
        hits += smi[b] in cache[a]
    check("round-trip recovery above 99%", hits / len(sample) > 0.99,
          f"{100 * hits / len(sample):.1f}% of {len(sample)} sampled")


def main():
    if not (PROCESSED / "pairs.csv").exists():
        raise SystemExit("run pipeline/prepare.py first")

    monomers = load_monomers()
    peptides = pd.read_csv(PROCESSED / "peptides.csv")
    pairs = pd.read_csv(PROCESSED / "pairs.csv")
    smi = peptides.drop_duplicates("structure_id").set_index("structure_id").canonical_smiles

    check_monomers(monomers)
    check_pairs(pairs, monomers)
    check_graphs(smi, pairs)
    check_model(smi)
    check_splits()
    check_metrics()
    check_edit_enumeration(smi, pairs)

    print(f"\n{len(FAILED)} failed: {', '.join(FAILED)}" if FAILED else "\nall checks passed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
