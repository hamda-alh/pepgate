# bootstrap the test numbers over parents, seed-ensembled, so the poster claim is defensible
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from src import metrics
from src.monomers import ROOT

RUNS, TABLES = ROOT / "results" / "runs", ROOT / "results" / "tables"
KEY = ["fp_rf", "absolute_anchored", "absolute_diff", "delta_concat", "delta_antisym"]
PRETTY = {"fp_rf": "FP + RF", "absolute_anchored": "absolute, measured parent",
          "absolute_diff": "absolute, both predicted", "delta_concat": "delta MPNN",
          "delta_antisym": "delta MPNN, antisym"}

rows = []
for experiment in ["identity", "scaffold"]:
    d = pd.read_csv(RUNS / f"predictions_{experiment}_test.csv")
    for model in KEY:
        g = d[d.model == model]
        if g.empty:
            continue
        keys = ["pair_id", "source", "parent_id", "candidate_id", "gain"]
        ens = g.groupby(keys, as_index=False).pred_delta.mean()
        ens["split"] = "test"
        pools = metrics.evaluate_pools(ens)
        est, lo, hi = metrics.bootstrap_ci(pools.optional_gain.values, pools.parent_id.values, n=2000)
        reg = metrics.regression_metrics(ens.gain.values, ens.pred_delta.values)
        rows.append({"experiment": experiment, "model": PRETTY[model], "mae": reg["mae"],
                     "optional gain": est, "lo": lo, "hi": hi, "pools": len(pools)})

out = pd.DataFrame(rows)
out.to_csv(TABLES / "test_ci.csv", index=False)
for experiment, s in out.groupby("experiment"):
    print(f"\n{experiment} / test")
    print(s.drop(columns="experiment").set_index("model").round(3).to_string())

print("\ndelta_antisym vs absolute_anchored, optional gain:")
for experiment, s in out.groupby("experiment"):
    s = s.set_index("model")
    a, d = s.loc["absolute, measured parent"], s.loc["delta MPNN, antisym"]
    print(f"  {experiment:9s} {d['optional gain'] - a['optional gain']:+.3f}   "
          f"each inside the other's CI: {a.lo <= d['optional gain'] <= a.hi and d.lo <= a['optional gain'] <= d.hi}")
