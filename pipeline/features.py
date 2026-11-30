import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import baselines as B
from src import metrics
from src.graph import build_graphs
from src.monomers import PROCESSED, ROOT
from src.train import MODELS, load_model, predict_pairs, scale_descriptors

TABLES, RUNS = ROOT / "results" / "tables", ROOT / "results" / "runs"
SETTINGS = ["none", "descriptors", "fingerprints", "all"]


def tag_for(model, features, experiment, seed):
    suffix = "" if features == "none" else f"_{features}"
    return f"{model}{suffix}_{experiment}_seed{seed}"


def run(experiment, model, seeds, graphs, pairs):
    pools = B.attach_tokens(pd.read_csv(PROCESSED / f"pools_{experiment}.csv"), pairs)
    sub = pools[pools.split == "val"].reset_index(drop=True)

    rows, saved = [], []
    for features in SETTINGS:
        for seed in seeds:
            tag = tag_for(model, features, experiment, seed)
            if not (MODELS / f"{tag}.pt").exists():
                print(f"missing {tag}")
                continue
            net, meta = load_model(tag)
            pred = predict_pairs(net, meta, graphs, sub.parent_id.values, sub.candidate_id.values)
            reg = metrics.regression_metrics(sub.gain.values, pred)
            opt = metrics.optimization_metrics(metrics.evaluate_pools(sub.assign(pred_delta=pred)))
            rows.append({"experiment": experiment, "features": features, "seed": seed, **reg, **opt})
            saved.append(sub[["pair_id", "source", "parent_id", "candidate_id", "gain"]]
                         .assign(features=features, seed=seed, pred_delta=pred))
    return pd.DataFrame(rows), pd.concat(saved, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description="score the feature-probe runs against the graph-only model")
    ap.add_argument("--model", default="delta_antisym")
    ap.add_argument("--experiments", nargs="+", default=["scaffold"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()

    peptides = pd.read_csv(PROCESSED / "peptides.csv")
    pairs = pd.read_csv(PROCESSED / "pairs.csv")

    raw, preds = [], []
    for experiment in args.experiments:
        graphs = build_graphs(peptides, features=True)
        # refit the same scaling used at training; same split means the same train ids
        split = pd.read_csv(PROCESSED / f"split_{experiment}.csv").set_index("structure_id").split
        train_ids = peptides.structure_id[peptides.structure_id.map(split) == "train"].unique()
        scale_descriptors(graphs, train_ids)
        a, b = run(experiment, args.model, args.seeds, graphs, pairs)
        raw.append(a), preds.append(b.assign(experiment=experiment))

    raw = pd.concat(raw, ignore_index=True)
    raw.to_csv(TABLES / "features_per_seed.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv(RUNS / f"predictions_features_{args.model}.csv", index=False)

    cols = ["mae", "spearman", "sign_accuracy", "optional_gain", "optional_regret"]
    g = raw.groupby(["experiment", "features"])
    summary = g[cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.join(g.size().rename("n_seeds")).reset_index()
    summary.to_csv(TABLES / "features.csv", index=False)

    for experiment, s in summary.groupby("experiment"):
        s = s.set_index("features").reindex([f for f in SETTINGS if f in set(s.features)])
        print(f"\n{experiment} / val   ({args.model})")
        print(pd.DataFrame({
            "mae": s.mae_mean.round(3), "±": s.mae_std.round(3),
            "spearman": s.spearman_mean.round(3), "sign": s.sign_accuracy_mean.round(3),
            "optional": s.optional_gain_mean.round(3), "±opt": s.optional_gain_std.round(3),
            "regret": s.optional_regret_mean.round(3), "seeds": s.n_seeds,
        }).to_string())
    print(f"\nwrote {TABLES / 'features.csv'}")


if __name__ == "__main__":
    main()
