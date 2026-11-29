from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

EDIT_TYPES = ["D<->L", "NMe", "D+NMe", "substitution"]


def _mol(cxsmiles):
    # cxsmiles has an atom-label block after " |" that rdkit does not need
    return Chem.MolFromSmiles(cxsmiles.split(" |")[0])


def _nme_methyl(mol):
    # index of a methyl sitting on a backbone nitrogen, or none
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "N":
            continue
        if not any(n.GetAtomicNum() == 0 for n in atom.GetNeighbors()):
            continue
        for n in atom.GetNeighbors():
            if n.GetSymbol() == "C" and n.GetDegree() == 1:
                return n.GetIdx()
    return None


def _demethylate(mol):
    i = _nme_methyl(mol)
    if i is None:
        return mol
    rw = Chem.RWMol(mol)
    rw.RemoveAtom(i)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return mol
    return out


def _keys(cxsmiles):
    # skeleton keeps stereo, flat drops it, both with any backbone methyl removed
    mol = _mol(cxsmiles)
    bare = _demethylate(mol)
    return (
        Chem.MolToSmiles(bare),
        Chem.MolToSmiles(bare, isomericSmiles=False),
        _nme_methyl(mol) is not None,
    )


def load_monomers():
    df = pd.read_csv(RAW / "CycPeptMPDB_Monomer_All.csv", low_memory=False)
    df.columns = [c.lstrip("\ufeff") for c in df.columns]
    df = df[["Symbol", "Natural_Analog", "Monomer_Type", "CXSMILES"]].copy()
    df.columns = ["symbol", "natural_analog", "monomer_type", "cxsmiles"]
    keys = [_keys(c) for c in df.cxsmiles]
    df["skeleton"] = [k[0] for k in keys]
    df["flat"] = [k[1] for k in keys]
    df["is_nme"] = [k[2] for k in keys]
    return df.set_index("symbol")


def edit_type(a, b, monomers):
    # classify one token swap from structure, not from how the symbol is spelled
    ma, mb = monomers.loc[a], monomers.loc[b]
    if ma["flat"] != mb["flat"]:
        return "substitution"
    stereo_changed = ma["skeleton"] != mb["skeleton"]
    methyl_changed = ma["is_nme"] != mb["is_nme"]
    if stereo_changed and methyl_changed:
        return "D+NMe"
    if methyl_changed:
        return "NMe"
    if stereo_changed:
        return "D<->L"
    return "substitution"
