from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

FLIP = {
    Chem.ChiralType.CHI_TETRAHEDRAL_CW: Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW: Chem.ChiralType.CHI_TETRAHEDRAL_CW,
}
KINDS = ["methyl", "stereo", "methyl+stereo"]


def macrocycle(mol):
    # the peptide ring is the biggest one
    rings = mol.GetRingInfo().AtomRings()
    return set(max(rings, key=len)) if rings else set()


def _is_carbonyl(atom):
    return atom.GetSymbol() == "C" and any(
        b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetSymbol() == "O"
        for b in atom.GetBonds()
    )


def backbone_sites(mol):
    # every N-CA pair sitting on the macrocycle, one per residue
    ring = macrocycle(mol)
    sites = []
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "N" or atom.GetIdx() not in ring:
            continue
        neigh = [n for n in atom.GetNeighbors() if n.GetIdx() in ring]
        carbonyl = [n for n in neigh if _is_carbonyl(n)]
        alpha = [n for n in neigh if not _is_carbonyl(n) and n.GetSymbol() == "C"]
        if not carbonyl or not alpha:
            continue
        ca = alpha[0]
        methyl = next(
            (n.GetIdx() for n in atom.GetNeighbors()
             if n.GetSymbol() == "C" and n.GetDegree() == 1 and n.GetIdx() not in ring),
            None,
        )
        sites.append({
            "n_idx": atom.GetIdx(),
            "ca_idx": ca.GetIdx(),
            "methyl_idx": methyl,
            "is_nme": methyl is not None,
            "has_nh": atom.GetTotalNumHs() > 0,
            "chiral": ca.GetChiralTag() in FLIP,
        })
    return sorted(sites, key=lambda s: s["ca_idx"])


def _apply(mol, site, kind):
    rw = Chem.RWMol(mol)
    # stereo first: removing the methyl renumbers every atom above it
    if "stereo" in kind:
        ca = rw.GetAtomWithIdx(site["ca_idx"])
        if ca.GetChiralTag() not in FLIP:
            return None
        ca.SetChiralTag(FLIP[ca.GetChiralTag()])
    if "methyl" in kind:
        if site["is_nme"]:
            rw.RemoveAtom(site["methyl_idx"])
        elif site["has_nh"]:
            c = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(site["n_idx"], c, Chem.BondType.SINGLE)
            rw.GetAtomWithIdx(site["n_idx"]).SetNumExplicitHs(0)
            rw.GetAtomWithIdx(site["n_idx"]).SetNoImplicit(True)
        else:
            return None

    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return None
    return Chem.MolToSmiles(out)


def enumerate_edits(smiles):
    # every single-residue backbone change: toggle the methyl, flip the alpha carbon, or both
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    parent = Chem.MolToSmiles(mol)
    out, seen = [], {parent}
    for position, site in enumerate(backbone_sites(mol)):
        for kind in KINDS:
            child = _apply(mol, site, kind)
            if child is None or child in seen:
                continue
            seen.add(child)
            out.append({
                "position": position,
                "kind": ("demethylate" if site["is_nme"] else "methylate") if kind == "methyl"
                        else "invert" if kind == "stereo"
                        else ("demethylate+invert" if site["is_nme"] else "methylate+invert"),
                "smiles": child,
            })
    return out
