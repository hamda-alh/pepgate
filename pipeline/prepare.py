import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import data, splits
from src.monomers import PROCESSED, ROOT, load_monomers

TABLES = ROOT / "results" / "tables"


def rule(title):
    print(f"\n{title}\n" + "-" * len(title))


def main():
    monomers = load_monomers()
    print(f"monomers {len(monomers)} | n-methylated {int(monomers.is_nme.sum())}")

    rule("curation")
    raw = data.load_raw()
    curated, stages = data.curate(raw)
    for name, n in stages:
        print(f"  {name:<28} {n:>6}")

    agg = data.aggregate(curated)
    print(f"  {'study-molecule rows':<28} {len(agg):>6}")

    peptides, dropped = data.add_structure(agg, monomers)
    for name, n in dropped.items():
        if n:
            print(f"  dropped, {name:<21} {n:>6}")
    print(f"  {'usable peptides':<28} {len(peptides):>6}  ({peptides.structure_id.nunique()} identities)")
    print(f"  repeat-measurement groups {int((peptides.n_measurements > 1).sum())}, "
          f"disagreeing by >0.5 {int(peptides.high_disagreement.sum())}")

    rule("one-token analog pairs")
    pairs = data.build_pairs(peptides, monomers)
    data.save(peptides, pairs)
    print(f"  total {len(pairs)} over {len(set(pairs.a_id) | set(pairs.b_id))} molecules, "
          f"{pairs.source.nunique()} sources")
    print(f"  ambiguous alignments {int((pairs.n_alignments > 1).sum())}")

    # stored direction is arbitrary, so only methylation edits get a signed mean
    pairs["oriented"] = data.oriented_delta(pairs, monomers)
    signed = pairs.edit.isin(["NMe", "D+NMe"])
    stats = pairs.groupby("edit").agg(
        n=("delta", "size"), abs_mean=("delta", lambda d: d.abs().mean()), sd=("delta", "std"),
        sources=("source", "nunique"),
    )
    stats["signed_mean"] = pairs[signed].groupby("edit").oriented.mean()
    stats["frac_improved"] = pairs[signed].groupby("edit").oriented.apply(lambda d: (d > 0).mean())
    stats = stats.sort_values("n", ascending=False)
    print(stats.round(3).to_string())
    print("  signed_mean is add-the-methyl direction; the other edits have no canonical direction")
    top = pairs.source.value_counts(normalize=True).head(2)
    print(f"  concentration: {', '.join(f'{s} {100 * v:.0f}%' for s, v in top.items())}")

    rule("splits")
    rows = []
    for name, mapping, extra, mode in [
        ("identity", *(splits.identity_split(peptides), None), "train_parent"),
        ("scaffold", *splits.scaffold_split(peptides), "within"),
    ]:
        train_pairs = splits.training_pairs(pairs, mapping)
        pools = splits.build_pools(pairs, mapping, mode=mode)
        splits.save(mapping, train_pairs, pools, name, extra)

        counts = pd.Series(mapping).value_counts()
        n_pools = pools.groupby(["split", "source", "parent_id"]).ngroups
        per_split = pools.groupby("split").apply(
            lambda d: d.groupby(["source", "parent_id"]).ngroups, include_groups=False
        ).to_dict()
        rows.append({
            "split": name, "mode": mode, "clusters": len(set(extra.values())) if extra else len(mapping),
            "train_mols": counts.get("train", 0), "val_mols": counts.get("val", 0), "test_mols": counts.get("test", 0),
            "train_pairs": len(train_pairs), "pools_val": per_split.get("val", 0), "pools_test": per_split.get("test", 0),
        })
        print(f"  {name}: {counts.to_dict()} | train pairs {len(train_pairs)} | pools {per_split} (total {n_pools})")

        check(pairs, mapping, pools, mode, name)

    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(stages + [("usable peptides", len(peptides)), ("pairs", len(pairs))],
                 columns=["stage", "n"]).to_csv(TABLES / "curation.csv", index=False)
    stats.to_csv(TABLES / "edit_types.csv")
    pd.DataFrame(rows).to_csv(TABLES / "splits.csv", index=False)
    print(f"\nwrote {PROCESSED} and {TABLES}")


def check(pairs, mapping, pools, mode, name):
    # nothing held out may reach training, and pools must match their declared mode
    train_pairs = splits.training_pairs(pairs, mapping)
    held = {k for k, v in mapping.items() if v != "train"}
    assert not (set(train_pairs.a_id) | set(train_pairs.b_id)) & held, f"{name}: held-out molecule in training pairs"
    assert pools.candidate_id.map(mapping).isin(["val", "test"]).all(), f"{name}: candidate not held out"
    assert not (pools.parent_id == pools.candidate_id).any(), f"{name}: molecule is its own candidate"
    if mode == "within":
        assert (pools.parent_id.map(mapping) == pools.candidate_id.map(mapping)).all(), f"{name}: pool crosses partitions"
    else:
        assert (pools.parent_id.map(mapping) == "train").all(), f"{name}: parent not in training"
    print(f"    checks passed")


if __name__ == "__main__":
    main()
