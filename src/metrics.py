import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

POOL_KEYS = ["split", "source", "parent_id"]

def _varies(values, tol=1e-12):
    # guard the correlations: two points, or an effectively constant vector, give a meaningless number
    return len(values) >= 3 and float(np.ptp(values)) > tol

def regression_metrics(y_true, y_pred, tol=0.0):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_res = float((err ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())

    # sign accuracy ignores pairs too close to zero to have a meaningful direction
    keep = np.abs(y_true) > tol
    sign = float((np.sign(y_pred[keep]) == np.sign(y_true[keep])).mean()) if keep.any() else np.nan

    return {
        "n": len(y_true),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "r2": 1 - ss_res / ss_tot if ss_tot else np.nan,
        "pearson": float(pearsonr(y_true, y_pred)[0]) if _varies(y_true) and _varies(y_pred) else np.nan,
        "spearman": float(spearmanr(y_true, y_pred)[0]) if _varies(y_true) and _varies(y_pred) else np.nan,
        "sign_accuracy": sign,
        "n_signed": int(keep.sum()),
        "bias": float(err.mean()),
    }


def evaluate_pools(df, pred_col="pred_delta"):
    # one row per pool: what each policy would have picked and what it actually gained
    rows = []
    for keys, pool in df.groupby(POOL_KEYS, sort=False):
        gains = pool.gain.values
        preds = pool[pred_col].values
        m = len(gains)
        pick = int(np.argmax(preds))

        forced = gains[pick]
        edits = preds[pick] > 0
        optional = forced if edits else 0.0

        oracle_forced = gains.max()
        oracle_optional = max(0.0, oracle_forced)

        # random optional draws uniformly from the candidates plus keeping the parent
        rows.append(
            {
                **dict(zip(POOL_KEYS, keys)),
                "n_candidates": m,
                "forced_gain": forced,
                "optional_gain": optional,
                "edited": bool(edits),
                "picked_best": bool(np.isclose(forced, oracle_forced)),
                "oracle_forced": oracle_forced,
                "oracle_optional": oracle_optional,
                "random_forced": gains.mean(),
                "random_optional": gains.sum() / (m + 1),
                "random_improve_rate": (gains > 0).sum() / (m + 1),
                "random_worsen_rate": (gains < 0).sum() / (m + 1),
            }
        )
    out = pd.DataFrame(rows)
    out["forced_regret"] = out.oracle_forced - out.forced_gain
    out["optional_regret"] = out.oracle_optional - out.optional_gain
    return out


def optimization_metrics(pools):
    p = pools
    return {
        "n_pools": len(p),
        "mean_candidates": float(p.n_candidates.mean()),
        "forced_gain": float(p.forced_gain.mean()),
        "optional_gain": float(p.optional_gain.mean()),
        "forced_improve_rate": float((p.forced_gain > 0).mean()),
        "optional_improve_rate": float((p.optional_gain > 0).mean()),
        "optional_worsen_rate": float((p.optional_gain < 0).mean()),
        "edit_rate": float(p.edited.mean()),
        "picked_best_rate": float(p.picked_best.mean()),
        "forced_regret": float(p.forced_regret.mean()),
        "optional_regret": float(p.optional_regret.mean()),
        "oracle_forced": float(p.oracle_forced.mean()),
        "oracle_optional": float(p.oracle_optional.mean()),
        "random_forced": float(p.random_forced.mean()),
        "random_optional": float(p.random_optional.mean()),
        "random_improve_rate": float(p.random_improve_rate.mean()),
        "random_worsen_rate": float(p.random_worsen_rate.mean()),
        # a pool where we kept the parent but an edit would have helped
        "missed_opportunity_rate": float((~p.edited & (p.oracle_optional > 0)).mean()),
    }


def macro_by(pools, column):
    # average within each group first, so one big source cannot dominate
    per = pools.groupby(column).apply(lambda d: pd.Series(optimization_metrics(d)), include_groups=False)
    return per, per.mean().to_dict()


def bootstrap_ci(values, groups, stat=np.mean, n=1000, alpha=0.05, seed=0):
    # resample whole parents, not single rows, because pools share molecules
    values, groups = np.asarray(values, float), np.asarray(groups)
    uniq = np.unique(groups)
    index = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        picked = rng.choice(uniq, len(uniq), replace=True)
        draws.append(stat(np.concatenate([values[index[g]] for g in picked])))
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(stat(values)), float(lo), float(hi)


def stratify(df, y_true, y_pred, by, tol=0.0):
    # the same regression metrics computed inside each edit type, source, length...
    rows = []
    for key, sub in df.groupby(by, sort=False):
        rows.append({by: key, **regression_metrics(sub[y_true], sub[y_pred], tol)})
    return pd.DataFrame(rows).sort_values("n", ascending=False)
