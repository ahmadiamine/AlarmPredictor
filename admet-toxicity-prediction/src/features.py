"""
Turn a molecule into numbers, two different ways.

A computer cannot read a drawing of a molecule, so every model here starts by
converting a SMILES string into a row of numbers. The two conversions are
deliberately different in character, because the comparison between them is half
the point of the project.

DESCRIPTORS (12 numbers)
    Measured physical properties - weight, greasiness, polar surface area, ring
    counts. Short, human-readable, and the same vocabulary medicinal chemists
    use. Easy to interpret, but blurry: two unrelated molecules can share the
    same twelve values.

MORGAN FINGERPRINT (2048 numbers, each 0 or 1)
    The molecule is chopped into small neighbourhoods - every atom together with
    whatever is within two bonds of it - and each distinct neighbourhood switches
    on one slot. Nothing is measured; it is a presence/absence inventory of
    structural pieces. Far more specific than the descriptors, and unreadable on
    its own.

Everything goes through rdFingerprintGenerator and rdMolDescriptors, which is the
same C++ code RDKit.js runs in the browser. That is what lets the website
reproduce these numbers exactly, and tests/test_browser_parity.py proves it.
"""
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# the twelve Tox21 assays, in the order used everywhere in this project
TASKS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
         "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]

# what each assay is actually watching for, for the website and the figures
TASK_LABELS = {
    "NR-AR":         ("Androgen receptor", "male hormone signalling"),
    "NR-AR-LBD":     ("Androgen receptor (LBD)", "same receptor, binding pocket"),
    "NR-AhR":        ("Aryl hydrocarbon receptor", "foreign chemical sensor"),
    "NR-Aromatase":  ("Aromatase", "converts testosterone to estrogen"),
    "NR-ER":         ("Estrogen receptor", "female hormone signalling"),
    "NR-ER-LBD":     ("Estrogen receptor (LBD)", "same receptor, binding pocket"),
    "NR-PPAR-gamma": ("PPAR-gamma", "fat and sugar metabolism"),
    "SR-ARE":        ("Antioxidant response", "oxidative stress"),
    "SR-ATAD5":      ("ATAD5", "DNA replication damage"),
    "SR-HSE":        ("Heat shock response", "proteins losing their shape"),
    "SR-MMP":        ("Mitochondrial membrane", "cell power failure"),
    "SR-p53":        ("p53", "DNA damage alarm"),
}

TASK_FAMILY = {t: ("hormone" if t.startswith("NR") else "stress") for t in TASKS}

# ----------------------------------------------------------------- descriptors

DESCRIPTOR_NAMES = [
    "mol_weight", "logp", "tpsa", "h_donors", "h_acceptors", "rotatable_bonds",
    "aromatic_rings", "rings", "heavy_atoms", "fraction_csp3", "heteroatoms",
    "formal_charge",
]

DESCRIPTOR_LABELS = {
    "mol_weight": "Molecular weight", "logp": "logP (greasiness)",
    "tpsa": "Polar surface area", "h_donors": "H-bond donors",
    "h_acceptors": "H-bond acceptors", "rotatable_bonds": "Rotatable bonds",
    "aromatic_rings": "Aromatic rings", "rings": "Rings",
    "heavy_atoms": "Heavy atoms", "fraction_csp3": "Fraction sp3 carbons",
    "heteroatoms": "Heteroatoms", "formal_charge": "Formal charge",
}


def parse(smiles):
    """SMILES string -> RDKit molecule, or None if it is not valid chemistry."""
    return Chem.MolFromSmiles(str(smiles).strip())


def descriptors_from_mol(mol):
    """Molecule -> the twelve measured properties, as a dict."""
    return {
        "mol_weight": rdMolDescriptors.CalcExactMolWt(mol),
        "logp": rdMolDescriptors.CalcCrippenDescriptors(mol)[0],
        "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "h_donors": float(rdMolDescriptors.CalcNumHBD(mol)),
        "h_acceptors": float(rdMolDescriptors.CalcNumHBA(mol)),
        "rotatable_bonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "aromatic_rings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "rings": float(rdMolDescriptors.CalcNumRings(mol)),
        "heavy_atoms": float(mol.GetNumHeavyAtoms()),
        "fraction_csp3": rdMolDescriptors.CalcFractionCSP3(mol),
        "heteroatoms": float(rdMolDescriptors.CalcNumHeteroatoms(mol)),
        "formal_charge": float(Chem.GetFormalCharge(mol)),
    }


# ---------------------------------------------------------------- fingerprints

FP_RADIUS = 2
FP_BITS = 2048

_gen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)


def fingerprint_from_mol(mol):
    """Molecule -> 2048 zeros and ones, as a numpy array of float32."""
    return _gen.GetFingerprintAsNumPy(mol).astype(np.float32)


# -------------------------------------------------------------------- batching

def featurize_frame(df, smiles_col="smiles"):
    """
    A dataframe with a SMILES column -> (descriptor matrix, fingerprint matrix,
    the rows that survived).

    Any molecule RDKit refuses to parse is dropped from all three, so the three
    stay aligned.
    """
    desc_rows, fp_rows, keep = [], [], []
    for i, smi in enumerate(df[smiles_col]):
        mol = parse(smi)
        if mol is None:
            continue
        desc_rows.append([descriptors_from_mol(mol)[n] for n in DESCRIPTOR_NAMES])
        fp_rows.append(fingerprint_from_mol(mol))
        keep.append(i)
    return (np.array(desc_rows, dtype=np.float64),
            np.array(fp_rows, dtype=np.float32),
            np.array(keep))


if __name__ == "__main__":
    for name, smi in [("Caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
                      ("Nitrobenzene", "O=[N+]([O-])c1ccccc1"),
                      ("Ethanol", "CCO")]:
        mol = parse(smi)
        d = descriptors_from_mol(mol)
        fp = fingerprint_from_mol(mol)
        print(f"{name:14} MW={d['mol_weight']:7.1f}  logP={d['logp']:6.2f}  "
              f"TPSA={d['tpsa']:6.1f}  fingerprint bits on: {int(fp.sum())}")
