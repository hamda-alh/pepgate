import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from torch_geometric.data import Data

RDLogger.DisableLog("rdApp.*")

ATOMS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si"]
DEGREES = [0, 1, 2, 3, 4, 5]
CHARGES = [-2, -1, 0, 1, 2]
NUM_HS = [0, 1, 2, 3, 4]
HYBRIDS = [
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
    Chem.HybridizationType.SP3D,
    Chem.HybridizationType.SP3D2,
]
CIP = ["R", "S"]
BOND_TYPES = [
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
]
BOND_STEREO = [
    Chem.BondStereo.STEREONONE,
    Chem.BondStereo.STEREOZ,
    Chem.BondStereo.STEREOE,
    Chem.BondStereo.STEREOCIS,
    Chem.BondStereo.STEREOTRANS,
    Chem.BondStereo.STEREOANY,
]


def _one_hot(value, options):
    # last slot catches anything not in the list
    bits = [0.0] * (len(options) + 1)
    bits[options.index(value) if value in options else -1] = 1.0
    return bits


def atom_features(atom):
    # cip label rather than the parity tag, so the graph does not depend on atom order
    cip = atom.GetPropsAsDict().get("_CIPCode")
    return (
        _one_hot(atom.GetSymbol(), ATOMS)
        + _one_hot(atom.GetDegree(), DEGREES)
        + _one_hot(atom.GetFormalCharge(), CHARGES)
        + _one_hot(atom.GetTotalNumHs(), NUM_HS)
        + _one_hot(atom.GetHybridization(), HYBRIDS)
        + [float(atom.GetIsAromatic()), float(atom.IsInRing())]
        + _one_hot(cip, CIP)
    )


def bond_features(bond):
    return (
        _one_hot(bond.GetBondType(), BOND_TYPES)
        + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
        + _one_hot(bond.GetStereo(), BOND_STEREO)
    )


ATOM_DIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
BOND_DIM = len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


def to_graph(smiles, features=False):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)

    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)

    src, dst, attr = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        f = bond_features(bond)
        # both directions, message passing needs them
        src += [i, j]
        dst += [j, i]
        attr += [f, f]

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(attr, dtype=torch.float)
    if edge_index.numel() == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_DIM), dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if features:
        data.descriptors, data.fingerprint = molecule_features(mol)
    return data


def build_graphs(peptides, features=False):
    # one graph per molecular identity, reused by every pair that touches it
    graphs = {}
    for sid, smiles in zip(peptides.structure_id, peptides.canonical_smiles):
        if sid not in graphs:
            graphs[sid] = to_graph(smiles, features)
    return graphs


DESCRIPTORS = ["MolWt", "TPSA", "MolLogP", "NumHDonors", "NumHAcceptors",
               "NumRotatableBonds", "FractionCSP3"]
DESC_DIM, FP_DIM = len(DESCRIPTORS), 2048
_FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_DIM, includeChirality=True)


def molecule_features(mol):
    # whole-molecule descriptors and a chirality-aware morgan fingerprint
    desc = [getattr(Descriptors, name)(mol) for name in DESCRIPTORS]
    bits = list(_FP.GetFingerprint(mol))
    return (torch.tensor([desc], dtype=torch.float),
            torch.tensor([bits], dtype=torch.float))