"""
Build the dataset from the public Tox21 benchmark -> data/tox21_clean.csv

  python src/fetch_data.py

SOURCE: Tox21, the US federal toxicology screening programme (NIH, EPA, FDA).
Around 7,800 compounds, each run through up to 12 cell-based assays. The labels
are laboratory measurements, not predictions.

The 12 assays split into two families:

  NR-*   nuclear receptor pathways - the molecule switches a hormone receptor on
         when it should not. Endocrine disruption.
  SR-*   stress response pathways - the molecule triggers a cell's damage alarms:
         oxidative stress, DNA damage, mitochondrial failure.

Cleaning, applied identically to every record:
  1. keep only the largest fragment   - salts and counterions are not what gets
                                        screened
  2. neutralise charges               - one molecule, one representation
  3. re-canonicalise the SMILES       - so duplicates become detectable
  4. drop unparseable records
  5. merge duplicates, drop conflicts - a molecule appearing twice with opposite
                                        labels in the same assay is unusable

Two facts about this dataset shape the whole project, and step 5 is where you
first see them:

  - 17% of the label cells are EMPTY. Not negative - never measured. Most
    compounds were not run through all 12 assays.
  - the positive rate ranges from 2.9% to 16.2% depending on the assay.

Both are handled in src/train_nn.py rather than papered over here.
"""
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
URL = ("https://raw.githubusercontent.com/GLambard/Molecules_Dataset_Collection/"
       "master/latest/tox21.csv")

TASKS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
         "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]

ORGANIC = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Se", "Cl", "Br", "I"}
MIN_MW, MAX_MW = 50.0, 1000.0
MIN_HEAVY = 4

_chooser = rdMolStandardize.LargestFragmentChooser()
_uncharger = rdMolStandardize.Uncharger()


def clean(smiles):
    """One raw SMILES in, one canonical SMILES out (or None if unusable)."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    mol = _chooser.choose(mol)
    mol = _uncharger.uncharge(mol)
    if mol is None or mol.GetNumHeavyAtoms() < MIN_HEAVY:
        return None
    if any(a.GetSymbol() not in ORGANIC for a in mol.GetAtoms()):
        return None
    if not (MIN_MW <= Descriptors.MolWt(mol) <= MAX_MW):
        return None
    return Chem.MolToSmiles(mol)


def download(dest):
    if dest.exists():
        print(f"  using cached {dest.name}")
        return dest
    print(f"  downloading {dest.name} ...", flush=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "admet-tox/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, dest.open("wb") as fh:
        fh.write(r.read())
    return dest


def main():
    cache = ROOT / "data" / "raw"
    cache.mkdir(parents=True, exist_ok=True)

    print("Source")
    try:
        path = download(cache / "tox21.csv")
    except Exception as exc:                                   # noqa: BLE001
        sys.exit(f"download failed ({exc}).\nThe file is on GitHub; if you are "
                 "offline, copy tox21.csv into data/raw/ by hand.")

    raw = pd.read_csv(path)
    print(f"\nread {len(raw)} records, {len(TASKS)} assays")

    # ------------------------------------------------ clean and canonicalise
    dropped = 0
    groups = defaultdict(list)          # canonical smiles -> [row index, ...]
    for i, smi in enumerate(raw["smiles"]):
        c = clean(smi)
        if c is None:
            dropped += 1
            continue
        groups[c].append(i)
    print(f"  {dropped} records dropped as unparseable or out of scope")

    # --------------------------------------- merge duplicates, drop conflicts
    rows, merged, conflicts = [], 0, 0
    for smi, idxs in groups.items():
        block = raw.loc[idxs, TASKS]
        record = {"smiles": smi, "mol_id": raw.loc[idxs[0], "mol_id"]}
        bad = False
        for t in TASKS:
            vals = block[t].dropna().unique()
            if len(vals) > 1:           # same molecule, opposite results
                bad = True
                break
            record[t] = float(vals[0]) if len(vals) == 1 else np.nan
        if bad:
            conflicts += 1
            continue
        if len(idxs) > 1:
            merged += len(idxs) - 1
        rows.append(record)

    print(f"  {merged} duplicate records merged")
    print(f"  {conflicts} molecules dropped for contradictory labels")

    df = pd.DataFrame(rows)[["mol_id", "smiles"] + TASKS]
    out = ROOT / "data" / "tox21_clean.csv"
    df.to_csv(out, index=False)

    # ------------------------------------------------------------- report
    cells = len(df) * len(TASKS)
    measured = int(df[TASKS].notna().sum().sum())
    print(f"\nwrote {out}")
    print(f"  {len(df)} molecules x {len(TASKS)} assays")
    print(f"  {measured} measured labels, {100 * (1 - measured / cells):.1f}% empty")
    print("\n  assay            tested    pos    % pos")
    for t in TASKS:
        s = df[t].dropna()
        print(f"  {t:16} {len(s):6d} {int(s.sum()):6d} {100 * s.mean():7.1f}%")
    print("\nnow run:  python src/baselines.py")


if __name__ == "__main__":
    main()
