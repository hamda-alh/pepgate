import argparse

import pandas as pd

from src.edits import enumerate_edits
from src.graph import to_graph
from src.monomers import PROCESSED
from src.train import MODELS, load_model, predict_pairs

DEFAULT_MODEL = "delta_antisym_scaffold_seed1"

# labels for the single-residue backbone edits used in literature
LABELS = {
    "methylate": "N-Me",
    "demethylate": "N-Me removal",
    "invert": "L↔D",
    "methylate+invert": "N-Me + L↔D",
    "demethylate+invert": "N-Me removal + L↔D",
}

# spelled out for the recommendation line, where there is room
FULL_LABELS = {
    "methylate": "N-methylation",
    "demethylate": "N-demethylation",
    "invert": "Cα stereoinversion",
    "methylate+invert": "N-methylation + stereoinversion",
    "demethylate+invert": "N-demethylation + stereoinversion",
}

HEADERS = {
    "rank": "Rank", "residue": "Residue", "modification": "Modification",
    "predicted_delta": "Predicted ΔPAMPA", "predicted_pampa": "Predicted PAMPA",
}


def available():
    return sorted(p.stem for p in MODELS.glob("*.pt")) if MODELS.exists() else []


def lookup(structure_id):
    # a peptide from our own dataset already has a measured pampa
    peptides = pd.read_csv(PROCESSED / "peptides.csv").drop_duplicates("structure_id")
    row = peptides[peptides.structure_id == structure_id]
    if row.empty:
        raise SystemExit(f"structure_id {structure_id} not found in peptides.csv")
    return row.canonical_smiles.iloc[0], float(row.pampa.iloc[0])


def rank(smiles, tag, pampa=None):
    edits = enumerate_edits(smiles)
    if not edits:
        raise SystemExit("no backbone edits found, is this a cyclic peptide?")

    model, meta = load_model(tag)
    children = [e["smiles"] for e in edits]
    graphs = {s: to_graph(s) for s in [smiles] + children}
    delta = predict_pairs(model, meta, graphs, [smiles] * len(children), children)

    out = pd.DataFrame(edits).assign(
        predicted_delta=delta,
        residue=lambda d: d.position + 1,  # chemists count residues from 1
        modification=lambda d: d.kind.map(LABELS),
        modification_full=lambda d: d.kind.map(FULL_LABELS),
    )
    if pampa is not None:
        out["predicted_pampa"] = pampa + out.predicted_delta
    out = out.sort_values("predicted_delta", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", out.index + 1)
    return out


def show(table, smiles, pampa, tag, top):
    cols = ["rank", "residue", "modification", "predicted_delta"]
    if pampa is not None:
        cols.append("predicted_pampa")

    print("\nPepGate — single-residue backbone edit ranking\n")
    print(f"Parent     {smiles}")
    if pampa is not None:
        print(f"           measured PAMPA {pampa:+.2f}")
    print(f"Model      {tag}")
    print(f"Candidates {len(table)} single-residue backbone edits\n")
    print(table.head(top)[cols].rename(columns=HEADERS)
          .to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    best = table.iloc[0]
    print("\nRecommendation")
    if best.predicted_delta > 0:
        print(f"  {best.modification_full} at residue {int(best.residue)} "
              f"({best.predicted_delta:+.3f} log units)")
        print(f"  {best.smiles}\n")
    else:
        # optional-edit policy: nothing predicted to help means do nothing
        print("  Keep the parent, no edit is predicted to improve permeability.\n")


def build_parser():
    ap = argparse.ArgumentParser(
        prog="pepgate",
        description="Rank single-residue backbone modifications of a cyclic peptide "
                    "by predicted change in PAMPA permeability.",
        epilog="examples:\n"
               "  python main.py models\n"
               "  python main.py rank --id 2\n"
               "  python main.py rank --smiles 'CC(C)...' --pampa -6.2 --top 15 --csv out.csv",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="command", required=True, metavar="command")
    sub.add_parser("models", help="list trained checkpoints")

    r = sub.add_parser("rank", help="score every single-residue backbone edit of a peptide")
    source = r.add_mutually_exclusive_group(required=True)
    source.add_argument("--smiles", metavar="STR", help="parent peptide as SMILES")
    source.add_argument("--id", type=int, metavar="N", help="structure_id from the processed dataset")
    r.add_argument("--pampa", type=float, metavar="X", help="measured parent PAMPA, looked up when --id is used")
    r.add_argument("--model", default=DEFAULT_MODEL, metavar="TAG", help=f"checkpoint (default: {DEFAULT_MODEL})")
    r.add_argument("--top", type=int, default=10, metavar="N", help="rows to display (default: 10)")
    r.add_argument("--csv", metavar="PATH", help="write the full ranking to this file")
    return ap


def main():
    args = build_parser().parse_args()
    if args.command == "models":
        print("\n".join(available()) or "no checkpoints yet, run pipeline/train.py")
        return
    if args.model not in available():
        raise SystemExit(f"no checkpoint '{args.model}'. available: {', '.join(available()) or 'none'}")

    smiles, pampa = (args.smiles, None) if args.smiles else lookup(args.id)
    if args.pampa is not None:
        pampa = args.pampa

    table = rank(smiles, args.model, pampa)
    if args.csv:
        table.to_csv(args.csv, index=False)
    show(table, smiles, pampa, args.model, args.top)


if __name__ == "__main__":
    main()