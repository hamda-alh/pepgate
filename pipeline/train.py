import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch

from src import train as T
from src.graph import build_graphs
from src.monomers import PROCESSED

MODELS = ["absolute", "delta_concat", "delta_antisym"]
EXPERIMENTS = ["identity", "scaffold"]


def load(experiment):
    peptides = pd.read_csv(PROCESSED / "peptides.csv")
    split = pd.read_csv(PROCESSED / f"split_{experiment}.csv").set_index("structure_id").split
    return (
        peptides,
        split,
        pd.read_csv(PROCESSED / f"train_pairs_{experiment}.csv"),
        pd.read_csv(PROCESSED / f"pools_{experiment}.csv"),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=T.EPOCHS)
    ap.add_argument("--patience", type=int, default=T.PATIENCE)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tag = f"{args.model}_{args.experiment}_seed{args.seed}"

    peptides, split, train_pairs, pools = load(args.experiment)
    graphs = build_graphs(peptides)

    if args.model == "absolute":
        # the absolute model is trained on single molecules, pairs come in later at evaluation
        mols = peptides.drop_duplicates("structure_id")
        where = mols.structure_id.map(split)
        meta = T.train_absolute(
            graphs, mols[where == "train"], mols[where == "val"],
            seed=args.seed, tag=tag, epochs=args.epochs, patience=args.patience,
        )
    else:
        meta = T.train_delta(
            graphs, train_pairs, pools[pools.split == "val"],
            name=args.model, seed=args.seed, tag=tag,
            epochs=args.epochs, patience=args.patience,
        )

    print(f"{tag}  best epoch {meta['best_epoch']}  val mae {meta['best_val_mae']:.4f}  "
          f"{meta['epochs_run']} epochs in {meta['seconds']}s")


if __name__ == "__main__":
    main()
