import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import baselines as B
from src import metrics
from src.monomers import PROCESSED, ROOT, load_monomers

TABLES = ROOT / "results" / "tables"
RUNS = ROOT / "results" / "runs"

EXPERIMENTS = ["identity", "scaffold"]


def fit_all(train_pairs, monomers, fps, val):
    # cheap reference points the mpnn has to beat
    return {
        "zero": B.predict_zero,
        # min_count so high that no individual swap qualifies, leaving the edit-class average
        "edit_mean": B.MatchedPair(min_count=10 ** 9).fit(train_pairs, monomers).predict,
        "matched_pair": B.MatchedPair().fit(train_pairs, monomers).predict,
        "fp_ridge": B.FingerprintDelta("ridge").fit(train_pairs, fps, val).predict,
        "fp_rf": B.FingerprintDelta("rf").fit(train_pairs, fps).predict,
    }


def run(experiment, peptides, pairs, splits_on_test=False):
    train_pairs = pd.read_csv(PROCESSED / f"train_pairs_{experiment}.csv")
    pools = B.attach_tokens(pd.read_csv(PROCESSED / f"pools_{experiment}.csv"), pairs)
    monomers = load_monomers()
    fps = B.fingerprints(peptides)

    val = pools[pools.split == "val"]
    models = fit_all(train_pairs, monomers, fps, val)

    wanted = ["val", "test"] if splits_on_test else ["val"]
    rows = []
    for name, predict in models.items():
        for part in wanted:
            sub = pools[pools.split == part]
            pred = predict(sub)
            reg = metrics.regression_metrics(sub.gain.values, pred)
            opt = metrics.optimization_metrics(metrics.evaluate_pools(sub.assign(pred_delta=pred)))
            rows.append({"experiment": experiment, "split": part, "model": name, **reg, **opt})
            sub.assign(pred_delta=pred).to_csv(
                RUNS / f"baseline_{experiment}_{name}_{part}.csv", index=False
            )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="+", default=EXPERIMENTS)
    ap.add_argument("--test", action="store_true", help="also score the sealed test pools")
    args = ap.parse_args()

    RUNS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    peptides = pd.read_csv(PROCESSED / "peptides.csv")
    pairs = pd.read_csv(PROCESSED / "pairs.csv")

    out = pd.concat([run(e, peptides, pairs, args.test) for e in args.experiments], ignore_index=True)
    out.to_csv(TABLES / "baselines.csv", index=False)

    cols = ["mae", "rmse", "r2", "spearman", "sign_accuracy", "forced_gain", "optional_gain",
            "optional_worsen_rate", "edit_rate", "optional_regret"]
    for (exp, part), sub in out.groupby(["experiment", "split"]):
        ref = sub.iloc[0]
        print(f"\n{exp} / {part}   {int(ref.n_pools)} pools, {int(ref.n)} candidate rows")
        print(sub.set_index("model")[cols].round(3).to_string())
        print(f"  random  forced {ref.random_forced:+.3f}  optional {ref.random_optional:+.3f}")
        print(f"  oracle  forced {ref.oracle_forced:+.3f}  optional {ref.oracle_optional:+.3f}")
    print(f"\nwrote {TABLES / 'baselines.csv'}")


if __name__ == "__main__":
    main()
