# seed-ensemble the feature probe and bootstrap over parents, same as analysis.ipynb
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from src import metrics
from src.monomers import ROOT

RUNS, TABLES = ROOT / "results" / "runs", ROOT / "results" / "tables"
d = pd.read_csv(RUNS / "predictions_features_delta_antisym.csv")

rows = []
for features, g in d.groupby("features"):
    keys = ["pair_id", "source", "parent_id", "candidate_id", "gain"]
    ens = g.groupby(keys, as_index=False).pred_delta.mean()
    ens["split"] = "val"
    pools = metrics.evaluate_pools(ens)
    est, lo, hi = metrics.bootstrap_ci(pools.optional_gain.values, pools.parent_id.values, n=2000)
    rows.append({"features": features, "optional gain": est, "lo": lo, "hi": hi, "pools": len(pools)})

out = pd.DataFrame(rows).set_index("features").reindex(["none", "descriptors", "fingerprints", "all"])
out.to_csv(TABLES / "features_ci.csv")
print(out.round(3).to_string())

base = out.loc["none", "optional gain"]
print("\nvs graph-only:")
for f in ["descriptors", "fingerprints", "all"]:
    r = out.loc[f]
    overlap = r.lo <= base <= r.hi
    print(f"  {f:13s} {r['optional gain'] - base:+.3f}   graph-only inside its CI: {overlap}")
