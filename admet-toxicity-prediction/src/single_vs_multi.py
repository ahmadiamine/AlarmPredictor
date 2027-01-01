"""
The experiment this project exists to run.

  python src/single_vs_multi.py

The multi-task network's whole claim is that sharing one body across twelve
assays, and skipping the blanks instead of dropping the molecule, is worth
something. The random forest comparison cannot test that claim - the forest
differs from the network in several ways at once.

So this compares the network against ITSELF:

  SINGLE-TASK   twelve separate networks, same architecture, same settings.
                Each one is trained only on the molecules measured in its own
                assay, and learns its own body from scratch. This is what the
                baselines do, in neural network form.

  MULTI-TASK    one body, twelve heads, masked loss. Every molecule trains the
                body, whatever is missing from its row.

Everything else is held constant - architecture, learning rate, dropout, number
of epochs, seeds, splits. The only difference is sharing and masking, so any gap
between them is attributable to exactly that.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import features as F
import train_nn as T
from split import load_split

ROOT = Path(__file__).resolve().parents[1]
SEEDS = 5
EPOCHS = 150


def run_single_task(seed, X, Y, M, i_tr, i_va, i_te):
    """Twelve separate networks, one per assay, each dropping its own blanks."""
    valid, test = [], []
    for k in range(len(F.TASKS)):
        m_tr = M[i_tr][:, k] > 0
        m_va = M[i_va][:, k] > 0
        m_te = M[i_te][:, k] > 0

        idx_tr = i_tr[m_tr]
        y1 = Y[:, k:k + 1]
        M1 = M[:, k:k + 1]

        r = T.run_seed(seed + 100 * k, X, y1, M1, idx_tr, i_va[m_va],
                       i_te[m_te], EPOCHS)
        valid.append(r["valid_per_task"][0])
        test.append(r["test_per_task"][0])
    return np.array(valid), np.array(test)


def main():
    df, i_tr, i_va, i_te, _ = load_split()
    _, X, _ = F.featurize_frame(df)
    labels = df[F.TASKS].to_numpy(dtype=np.float32)
    M = (~np.isnan(labels)).astype(np.float32)
    Y = np.nan_to_num(labels, nan=0.0)

    print(f"\nsame architecture both ways: {list(T.HIDDEN)}, "
          f"dropout {T.DROPOUT}, lr {T.LR}")
    print(f"{SEEDS} seeds each\n")

    multi_v, multi_t, single_v, single_t = [], [], [], []
    for seed in range(SEEDS):
        r = T.run_seed(seed, X, Y, M, i_tr, i_va, i_te, EPOCHS)
        mv = float(np.nanmean(r["valid_per_task"]))
        mt = float(np.nanmean(r["test_per_task"]))
        multi_v.append(mv)
        multi_t.append(mt)

        sv, st = run_single_task(seed, X, Y, M, i_tr, i_va, i_te)
        single_v.append(float(np.nanmean(sv)))
        single_t.append(float(np.nanmean(st)))
        print(f"seed {seed}:  multi {mv:.3f} / {mt:.3f}   "
              f"single {single_v[-1]:.3f} / {single_t[-1]:.3f}   (valid / test)")

    out = {
        "multi_task": {"valid_mean": float(np.mean(multi_v)),
                       "valid_std": float(np.std(multi_v)),
                       "test_mean": float(np.mean(multi_t)),
                       "test_std": float(np.std(multi_t))},
        "single_task": {"valid_mean": float(np.mean(single_v)),
                        "valid_std": float(np.std(single_v)),
                        "test_mean": float(np.mean(single_t)),
                        "test_std": float(np.std(single_t))},
        "seeds": SEEDS,
    }
    g_v = out["multi_task"]["valid_mean"] - out["single_task"]["valid_mean"]
    g_t = out["multi_task"]["test_mean"] - out["single_task"]["test_mean"]
    out["gain_valid"] = float(g_v)
    out["gain_test"] = float(g_t)

    print(f"\n{'':14} {'valid':>16} {'test':>16}")
    for name in ("single_task", "multi_task"):
        d = out[name]
        print(f"{name:14} {d['valid_mean']:8.3f} +/-{d['valid_std']:.3f} "
              f"{d['test_mean']:8.3f} +/-{d['test_std']:.3f}")
    print(f"{'gain':14} {g_v:+8.3f}          {g_t:+8.3f}")

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "single_vs_multi.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote results/single_vs_multi.json")


if __name__ == "__main__":
    main()
