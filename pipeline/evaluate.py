import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import baselines as B
from src import metrics
from src.graph import build_graphs
from src.monomers import PROCESSED, ROOT
from src.train import MODELS, load_model, predict_molecules, predict_pairs

TABLES = ROOT / "results" / "tables"
RUNS = ROOT / "results" / "runs"

BASELINES = ["zero", "edit_mean", "matched_pair", "fp_ridge", "fp_rf"]
MPNN = ["absolute", "delta_concat", "delta_antisym"]
STRATA = ["edit", "source", "length"]


def baseline_predictions(experiment, part, index):
    out = {}
    for name in BASELINES:
        path = RUNS / f"baseline_{experiment}_{name}_{part}.csv"
        if path.exists():
            out[name] = pd.read_csv(path).pred_delta.values
    return out


def mpnn_predictions(experiment, part, sub, graphs, all_ids, seeds):
    # one absolute model yields two rows, they differ in what the parent contributes
    out = {}
    for name in MPNN:
        for seed in seeds:
            tag = f"{name}_{experiment}_seed{seed}"
            if not (MODELS / f"{tag}.pt").exists():
                continue
            model, meta = load_model(tag)
            if name == "absolute":
                pampa = dict(zip(all_ids, predict_molecules(model, meta, graphs, all_ids)))
                child = np.array([pampa[c] for c in sub.candidate_id])
                parent = np.array([pampa[p] for p in sub.parent_id])
                out[("absolute_anchored", seed)] = child - sub.parent_pampa.values
                out[("absolute_diff", seed)] = child - parent
            else:
                out[(name, seed)] = predict_pairs(
                    model, meta, graphs, sub.parent_id.values, sub.candidate_id.values
                )
    return out


def score(sub, pred):
    reg = metrics.regression_metrics(sub.gain.values, pred)
    opt = metrics.optimization_metrics(metrics.evaluate_pools(sub.assign(pred_delta=pred)))
    return {**reg, **opt}


def run(experiment, part, graphs, peptides, pairs, seeds):
    pools = B.attach_tokens(pd.read_csv(PROCESSED / f"pools_{experiment}.csv"), pairs)
    sub = pools[pools.split == part].reset_index(drop=True)
    all_ids = peptides.drop_duplicates("structure_id").structure_id.tolist()

    preds = {(k, -1): v for k, v in baseline_predictions(experiment, part, sub.index).items()}
    preds.update(mpnn_predictions(experiment, part, sub, graphs, all_ids, seeds))

    rows, strat, boots, saved = [], [], [], []
    for (model, seed), pred in preds.items():
        rows.append({"experiment": experiment, "split": part, "model": model, "seed": seed, **score(sub, pred)})
        saved.append(sub[["pair_id", "source", "parent_id", "candidate_id", "gain", "edit", "length"]]
                     .assign(model=model, seed=seed, pred_delta=pred))
        for by in STRATA:
            s = metrics.stratify(sub.assign(pred_delta=pred), "gain", "pred_delta", by)
            strat.append(s.assign(experiment=experiment, split=part, model=model, seed=seed, stratum=by)
                          .rename(columns={by: "level"}))
        if seed in (-1, seeds[0]):
            # sampling uncertainty, resampling whole parents; seed spread is reported separately
            pools_out = metrics.evaluate_pools(sub.assign(pred_delta=pred))
            est, lo, hi = metrics.bootstrap_ci(pools_out.optional_gain.values, pools_out.parent_id.values)
            boots.append({"experiment": experiment, "split": part, "model": model,
                          "optional_gain": est, "lo": lo, "hi": hi})

    # keep every prediction so figures do not have to re-run inference
    pd.concat(saved, ignore_index=True).to_csv(RUNS / f"predictions_{experiment}_{part}.csv", index=False)
    return pd.DataFrame(rows), pd.concat(strat, ignore_index=True), pd.DataFrame(boots)


def summarise(raw):
    cols = ["mae", "rmse", "r2", "spearman", "sign_accuracy", "forced_gain", "optional_gain",
            "optional_improve_rate", "optional_worsen_rate", "edit_rate", "optional_regret",
            "picked_best_rate", "missed_opportunity_rate"]
    g = raw.groupby(["experiment", "split", "model"])
    out = g[cols].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.join(g.size().rename("n_seeds")).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="+", default=["identity", "scaffold"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--test", action="store_true", help="unseal the test pools")
    args = ap.parse_args()

    TABLES.mkdir(parents=True, exist_ok=True)
    peptides = pd.read_csv(PROCESSED / "peptides.csv")
    pairs = pd.read_csv(PROCESSED / "pairs.csv")
    graphs = build_graphs(peptides)

    raw, strat, boots = [], [], []
    for experiment in args.experiments:
        for part in (["val", "test"] if args.test else ["val"]):
            a, b, c = run(experiment, part, graphs, peptides, pairs, args.seeds)
            raw.append(a), strat.append(b), boots.append(c)

    raw = pd.concat(raw, ignore_index=True)
    summary = summarise(raw)
    raw.to_csv(TABLES / "results_per_seed.csv", index=False)
    summary.to_csv(TABLES / "results.csv", index=False)
    pd.concat(strat, ignore_index=True).to_csv(TABLES / "stratified.csv", index=False)
    pd.concat(boots, ignore_index=True).to_csv(TABLES / "bootstrap.csv", index=False)

    order = BASELINES + ["absolute_anchored", "absolute_diff", "delta_concat", "delta_antisym"]
    for (exp, part), s in summary.groupby(["experiment", "split"]):
        s = s.set_index("model").reindex([m for m in order if m in set(s.model)])
        print(f"\n{exp} / {part}")
        show = pd.DataFrame({
            "mae": s.mae_mean.round(3), "±": s.mae_std.round(3),
            "spearman": s.spearman_mean.round(3), "sign": s.sign_accuracy_mean.round(3),
            "optional": s.optional_gain_mean.round(3), "±opt": s.optional_gain_std.round(3),
            "worsen": s.optional_worsen_rate_mean.round(3), "regret": s.optional_regret_mean.round(3),
            "seeds": s.n_seeds,
        })
        print(show.to_string())
    print(f"\nwrote {TABLES}")


if __name__ == "__main__":
    main()