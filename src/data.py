import ast
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from .monomers import PROCESSED, RAW, edit_type

RDLogger.DisableLog("rdApp.*")


def load_raw():
    return pd.read_csv(RAW / "CycPeptMPDB_Peptide_All.csv", low_memory=False)


def curate(raw):
    # keep quantitative pampa measurements on fully cyclic peptides
    stages = [("raw", len(raw))]
    df = raw[raw.PAMPA.notna()]
    stages.append(("has pampa", len(df)))

    censored = df.Detection_Limit_1.notna() | df.Detection_Limit_2.notna()
    df = df[~censored]
    stages.append(("no detection-limit note", len(df)))

    # -10 is a placeholder, a few rows carry it without a note
    df = df[df.PAMPA != -10]
    stages.append(("no -10 placeholder", len(df)))

    df = df[df.Molecule_Shape == "Circle"]
    stages.append(("circle only", len(df)))
    return df.copy(), stages


def aggregate(df):
    # one row per study-molecule, median over repeats, keep the spread for auditing
    g = df.groupby(["Source", "Structurally_Unique_ID"])
    out = g.agg(
        pampa=("PAMPA", "median"),
        n_measurements=("PAMPA", "size"),
        pampa_min=("PAMPA", "min"),
        pampa_max=("PAMPA", "max"),
        smiles=("SMILES", "first"),
        sequence=("Sequence", "first"),
        length=("Monomer_Length_in_Main_Chain", "first"),
    ).reset_index()
    out.columns = ["source", "structure_id"] + list(out.columns[2:])
    out["pampa_range"] = out.pampa_max - out.pampa_min
    out["high_disagreement"] = out.pampa_range > 0.5
    return out


def add_structure(df, monomers):
    # parse the monomer token list and canonicalise the molecule, drop anything unusable
    df = df.copy()
    df["tokens"] = df.sequence.apply(ast.literal_eval).apply(tuple)
    df["canonical_smiles"] = [_canonical(s) for s in df.smiles]

    length_ok = df.tokens.apply(len) == df.length
    known_ok = df.tokens.apply(lambda t: all(x in monomers.index for x in t))
    parse_ok = df.canonical_smiles.notna()
    dropped = {
        "length mismatch": int((~length_ok).sum()),
        "unknown monomer": int((~known_ok).sum()),
        "smiles parse failure": int((~parse_ok).sum()),
    }
    return df[length_ok & known_ok & parse_ok].reset_index(drop=True), dropped


def _canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol else None


def _align(a, b):
    # rotate b against a, collect every rotation that differs at exactly one position
    hits = []
    for r in range(len(b)):
        rotated = b[r:] + b[:r]
        diff = [i for i in range(len(a)) if a[i] != rotated[i]]
        if len(diff) == 1:
            hits.append((diff[0], a[diff[0]], rotated[diff[0]]))
    return hits


def build_pairs(peptides, monomers):
    # analog pairs live inside one study and one chain length, never across them
    rows = []
    for (source, length), sub in peptides.groupby(["source", "length"]):
        records = sub.to_dict("records")
        counts = [Counter(r["tokens"]) for r in records]
        for (i, x), (j, y) in combinations(enumerate(records), 2):
            # cheap reject: one aligned swap means the token multisets differ by one
            if sum((counts[i] - counts[j]).values()) != 1:
                continue
            hits = _align(x["tokens"], y["tokens"])
            if not hits:
                continue
            position, tok_a, tok_b = hits[0]
            rows.append(
                {
                    "source": source,
                    "length": length,
                    "a_id": x["structure_id"],
                    "b_id": y["structure_id"],
                    "position": position,
                    "tok_a": tok_a,
                    "tok_b": tok_b,
                    "edit": edit_type(tok_a, tok_b, monomers),
                    "pampa_a": x["pampa"],
                    "pampa_b": y["pampa"],
                    "delta": y["pampa"] - x["pampa"],
                    "n_alignments": len(hits),
                }
            )
    pairs = pd.DataFrame(rows)
    pairs.insert(0, "pair_id", range(len(pairs)))
    return pairs


def save(peptides, pairs):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = peptides.copy()
    out["tokens"] = out.tokens.apply(list)
    out.to_csv(PROCESSED / "peptides.csv", index=False)
    pairs.to_csv(PROCESSED / "pairs.csv", index=False)


def oriented_delta(pairs, monomers):
    # methylation has a natural direction (adding the methyl), so flip pairs stored the other way
    nme = monomers.is_nme.to_dict()
    adds = (~pairs.tok_a.map(nme).astype(bool)) & pairs.tok_b.map(nme).astype(bool)
    methylating = pairs.edit.isin(["NMe", "D+NMe"])
    return pairs.delta.values * np.where(methylating & ~adds, -1.0, 1.0)
