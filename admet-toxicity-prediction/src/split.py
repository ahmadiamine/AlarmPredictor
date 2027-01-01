"""
Split the molecules into three piles, grouped by chemical skeleton.

  python src/split.py        (prints what the split looks like)

Three piles, not two:

  TRAIN  (60%)  the models learn here
  VALID  (20%)  the three models are compared here, and the winner is chosen
  TEST   (20%)  opened once, at the very end, to report the winner's score

Two piles would not be enough. If you pick the winning model by looking at the
test set, the test score is no longer an honest estimate - you chose whichever
model happened to suit those particular molecules. Every decision is made on
VALID, and TEST is touched exactly once.

THE GROUPING RULE
Molecules are grouped by their Bemis-Murcko scaffold: strip every side chain and
keep the core ring system. Whole groups are assigned to one pile, never split.

Without this, a molecule's close analogue - the same core with one group moved -
can sit in training while the molecule itself sits in test. The model then scores
well by recognising a family it has already met, which tells you nothing about
how it will behave on genuinely new chemistry. Scaffold splitting is the standard
protocol for molecular property benchmarks for exactly this reason.

Largest scaffold groups are assigned to TRAIN first, which is the usual
convention: it leaves the evaluation piles made of rarer, more varied chemistry.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

import features as F

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]

FRAC_TRAIN, FRAC_VALID, FRAC_TEST = 0.6, 0.2, 0.2


def scaffold_of(smiles):
    """The molecule's core ring system, as a canonical SMILES ('' if acyclic)."""
    mol = F.parse(smiles)
    if mol is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:                                          # noqa: BLE001
        return ""


def scaffold_split(smiles_list, frac_train=FRAC_TRAIN, frac_valid=FRAC_VALID):
    """
    smiles -> (train_idx, valid_idx, test_idx), as numpy arrays.

    Groups are filled largest-first into train, then valid, then test.
    """
    groups = defaultdict(list)
    for i, smi in enumerate(smiles_list):
        groups[scaffold_of(smi)].append(i)

    # biggest groups first; ties broken by first appearance so the split is
    # identical every run
    ordered = sorted(groups.values(), key=lambda g: (-len(g), g[0]))

    n = len(smiles_list)
    n_train, n_valid = int(frac_train * n), int(frac_valid * n)

    train, valid, test = [], [], []
    for group in ordered:
        if len(train) + len(group) <= n_train:
            train.extend(group)
        elif len(valid) + len(group) <= n_valid:
            valid.extend(group)
        else:
            test.extend(group)

    return (np.array(sorted(train)), np.array(sorted(valid)),
            np.array(sorted(test)), len(groups))


def load_split(path=None):
    """Read the cleaned data and return it with the three index arrays."""
    path = path or ROOT / "data" / "tox21_clean.csv"
    df = pd.read_csv(path)
    tr, va, te, n_scaffolds = scaffold_split(list(df.smiles))
    return df, tr, va, te, n_scaffolds


def main():
    df, tr, va, te, n_scaffolds = load_split()
    n = len(df)
    print(f"\n{n} molecules, {n_scaffolds} distinct scaffolds")
    print(f"  train {len(tr):5d}  ({100 * len(tr) / n:.0f}%)")
    print(f"  valid {len(va):5d}  ({100 * len(va) / n:.0f}%)")
    print(f"  test  {len(te):5d}  ({100 * len(te) / n:.0f}%)")

    # the check that matters: no scaffold may appear in two piles
    sc = [scaffold_of(s) for s in df.smiles]
    s_tr, s_va, s_te = ({sc[i] for i in idx} for idx in (tr, va, te))
    print("\nscaffold overlap between piles")
    print(f"  train & valid: {len(s_tr & s_va)}")
    print(f"  train & test : {len(s_tr & s_te)}")
    print(f"  valid & test : {len(s_va & s_te)}")

    print("\npositive rate per assay, by pile")
    print(f"  {'assay':16} {'train':>7} {'valid':>7} {'test':>7}")
    for t in F.TASKS:
        rates = []
        for idx in (tr, va, te):
            s = df.iloc[idx][t].dropna()
            rates.append(f"{100 * s.mean():6.1f}%" if len(s) else "     -")
        print(f"  {t:16} {rates[0]} {rates[1]} {rates[2]}")


if __name__ == "__main__":
    main()
