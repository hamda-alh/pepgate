import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import metrics
from src.edits import enumerate_edits
from src.graph import to_graph
from src.monomers import PROCESSED, ROOT
from src.train import load_model, predict_pairs

TABLES = ROOT / "results" / "tables"
BACKBONE = ["NMe", "D<->L", "D+NMe"]


def enumerate_cached(smiles, cache):
    if smiles not in cache:
        cache[smiles] = enumerate_edits(smiles)
    return cache[smiles]


def recovery(peptides, pairs, cache):
    # can the enumerator rebuild the backbone analogs chemists actually made?
    smi = peptides.drop_duplicates("structure_id").set_index("structure_id").canonical_smiles
    bb = pairs[pairs.edit.isin(BACKBONE)]
    rows = []
    for a, b, edit in zip(bb.a_id, bb.b_id, bb.edit):
        made = {e["smiles"] for e in enumerate_cached(smi[a], cache)}
        rows.append({"edit": edit, "hit": smi[b] in made})
    out = pd.DataFrame(rows)
    summary = out.groupby("edit").hit.agg(["mean", "size"]).reset_index()
    summary.loc[len(summary)] = ["all", out.hit.mean(), len(out)]
    return summary.rename(columns={"edit": "level", "mean": "recovery", "size": "n"})


def tool_scope(sub, pred):
    # the same metrics as the main table, restricted to the edits the tool can make
    keep = sub.edit.isin(BACKBONE).values
    if keep.sum() == 0:
        return None, None
    s, p = sub[keep], pred[keep]
    overall = {"level": "all", **metrics.regression_metrics(s.gain.values, p),
               **metrics.optimization_metrics(metrics.evaluate_pools(s.assign(pred_delta=p)))}
    per = [overall]
    for edit, g in s.assign(pred_delta=p).groupby("edit"):
        per.append({"level": edit, **metrics.regression_metrics(g.gain.values, g.pred_delta.values)})
    return pd.DataFrame(per), s.assign(pred_delta=p)


def ranking(sub, smi, model, meta, cache, graphs):
    # score every edit the tool can propose, then see where the measured ones land
    rows = []
    for (source, parent), pool in sub.groupby(["source", "parent_id"]):
        pool = pool[pool.edit.isin(BACKBONE)]
        if pool.empty:
            continue
        parent_smiles = smi[parent]
        proposals = enumerate_cached(parent_smiles, cache)
        if not proposals:
            continue
        for e in proposals:
            graphs.setdefault(e["smiles"], to_graph(e["smiles"]))
        graphs.setdefault(parent_smiles, to_graph(parent_smiles))

        child = [e["smiles"] for e in proposals]
        pred = predict_pairs(model, meta, graphs, [parent_smiles] * len(child), child)
        order = np.argsort(-pred)
        ranked = [child[i] for i in order]

        measured = {smi[c]: g for c, g in zip(pool.candidate_id, pool.gain)}
        found = {s: ranked.index(s) + 1 for s in measured if s in ranked}
        if not found:
            continue
        best_measured = max(measured, key=measured.get)
        # fair test: among the measured analogs the tool actually proposed, does the
        # model pick the best one? asking it to rank measured above unmeasured is not
        # a test it can pass, nothing says a measured analog is the better edit
        picked = min(found, key=found.get)
        best_found = max(found, key=measured.get)
        rows.append({
            "source": source, "parent_id": parent,
            "n_enumerated": len(ranked), "n_measured": len(measured), "n_found": len(found),
            "best_measured_rank": found.get(best_measured, np.nan),
            "best_measured_gain": measured[best_measured],
            "top1_is_best": found.get(best_measured) == 1,
            "top5_has_best": found.get(best_measured, 10 ** 6) <= 5,
            "top1_measured": ranked[0] in measured,
            "top1_gain": measured.get(ranked[0], np.nan),
            "picked_gain": measured[picked],
            "best_found_gain": measured[best_found],
            "picked_is_best": picked == best_found,
            "regret": measured[best_found] - measured[picked],
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="delta_antisym")
    ap.add_argument("--experiment", default="identity")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="val")
    args = ap.parse_args()

    TABLES.mkdir(parents=True, exist_ok=True)
    peptides = pd.read_csv(PROCESSED / "peptides.csv")
    pairs = pd.read_csv(PROCESSED / "pairs.csv")
    pools = pd.read_csv(PROCESSED / f"pools_{args.experiment}.csv")
    sub = pools[pools.split == args.split].reset_index(drop=True)
    smi = peptides.drop_duplicates("structure_id").set_index("structure_id").canonical_smiles

    cache = {}
    rec = recovery(peptides, pairs, cache)
    rec.to_csv(TABLES / "tool_recovery.csv", index=False)
    print("round-trip recovery of measured backbone analogs")
    for _, r in rec.iterrows():
        print(f"  {r.level:<12} {100 * r.recovery:5.1f}%  ({int(r.n)})")

    tag = f"{args.model}_{args.experiment}_seed{args.seed}"
    model, meta = load_model(tag)
    graphs = {sid: to_graph(s) for sid, s in smi.items()}
    pred = predict_pairs(model, meta, graphs, sub.parent_id.values, sub.candidate_id.values)

    scope, scored = tool_scope(sub, pred)
    scope.insert(0, "model", tag)
    scope.to_csv(TABLES / "tool_scope.csv", index=False)
    print(f"\ntool-scope accuracy on held-out backbone pairs  [{tag}]")
    print(scope[["level", "n", "mae", "spearman", "sign_accuracy"]].round(3).to_string(index=False))
    row = scope.iloc[0]
    print(f"  pools {int(row.n_pools)}  optional {row.optional_gain:+.3f}  "
          f"oracle {row.oracle_optional:+.3f}  worsen {row.optional_worsen_rate:.3f}")

    rank = ranking(sub, smi, model, meta, cache, graphs)
    rank.to_csv(TABLES / "tool_ranking.csv", index=False)
    print(f"\nranking measured analogs among all enumerated edits  ({len(rank)} parents)")
    print(f"  edits proposed per parent   median {rank.n_enumerated.median():.0f}")
    print(f"  measured analogs recovered  {rank.n_found.sum()}/{rank.n_measured.sum()}")
    print(f"  best measured analog rank   median {rank.best_measured_rank.median():.0f}")
    print(f"  best is top-1 / top-5       {100 * rank.top1_is_best.mean():.0f}% / {100 * rank.top5_has_best.mean():.0f}%")
    print(f"  top-ranked edit was measured {100 * rank.top1_measured.mean():.0f}% of the time")

    fair = rank[rank.n_found >= 2]
    print(f"\nranking only the measured analogs it proposed  ({len(fair)} parents with 2 or more)")
    print(f"  picks the best of them      {100 * fair.picked_is_best.mean():.0f}%  (random {100 / fair.n_found.mean():.0f}%)")
    print(f"  mean regret                 {fair.regret.mean():+.3f} log units")
    print(f"  mean gain if you take top-1 {fair.picked_gain.mean():+.3f}  vs best available {fair.best_found_gain.mean():+.3f}")
    print(f"\nwrote {TABLES}")


if __name__ == "__main__":
    main()