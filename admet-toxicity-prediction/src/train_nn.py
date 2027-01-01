"""
The multi-task neural network: one shared body, twelve heads, masked loss.

  python src/train_nn.py
  python src/train_nn.py --seeds 5 --epochs 200

WHY A NETWORK AT ALL
The two baselines train twelve separate models, one per assay, and each of them
has to discard every molecule whose label for that assay is missing. Across the
twelve, that throws away 6,964 training rows - real laboratory measurements,
binned because of a gap in a different column.

This network does two things neither baseline can:

  SHARING       2048 pieces -> 256 -> 128 is one body, learned once and used by
                all twelve heads. Chemistry that helps predict one assay is
                available to the others. NR-AR and NR-AR-LBD are literally the
                same receptor measured two ways; separate models learn it twice.

  MASKING       every molecule produces twelve outputs, but only the measured
                ones are graded. The error from a missing label is multiplied by
                zero, so it contributes nothing and corrects nothing. A molecule
                with 9 of 12 results still trains the body of the network.

No blank is ever filled with a zero. A zero means "measured, nothing happened";
a blank means "nobody looked". Confusing the two would invent thousands of fake
clean results and push the model towards answering "safe" to everything.

Several seeds are run because a single run can win by luck. The reported figure
is the mean and spread across seeds, which is what makes the comparison against
the random forest meaningful.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

import features as F
from split import load_split

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# chosen on the VALIDATION pile only, by the sweep in sweep_config.py
HIDDEN = (256, 128)
DROPOUT = 0.7
INPUT_DROPOUT = 0.2
BATCH = 128
LR = 1e-4
WEIGHT_DECAY = 1e-3
PATIENCE = 25


class MultiTaskNet(nn.Module):
    """2048 pieces -> shared body -> twelve heads, one per assay."""

    def __init__(self, n_in=F.FP_BITS, hidden=HIDDEN, n_tasks=len(F.TASKS),
                 dropout=DROPOUT, input_dropout=0.0):
        super().__init__()
        layers, prev = [], n_in
        if input_dropout:
            layers.append(nn.Dropout(input_dropout))
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(prev, n_tasks)

    def forward(self, x):
        return self.head(self.body(x))          # raw logits, one per assay


def masked_loss(logits, targets, mask, pos_weight):
    """
    Binary cross-entropy, with every unmeasured label multiplied by zero.

    `mask` is 1 where the lab measured something and 0 where it did not, so the
    blanks produce no gradient at all - the network is neither rewarded nor
    punished for whatever it guessed there.
    """
    per_cell = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none")
    return (per_cell * mask).sum() / mask.sum().clamp(min=1.0)


def per_task_auc(y_true, y_prob, mask):
    """ROC-AUC for each assay, using only the cells that were measured."""
    out = []
    for k in range(y_true.shape[1]):
        m = mask[:, k] > 0
        yt = y_true[m, k]
        if len(np.unique(yt)) < 2:
            out.append(np.nan)
        else:
            out.append(roc_auc_score(yt, y_prob[m, k]))
    return np.array(out)


DEFAULT_CONFIG = {"hidden": HIDDEN, "dropout": DROPOUT,
                  "input_dropout": INPUT_DROPOUT,
                  "lr": LR, "weight_decay": WEIGHT_DECAY}


def run_seed(seed, X, Y, M, i_tr, i_va, i_te, epochs, verbose=False,
             config=None):
    """Train one network from one random start. Returns its scores and weights."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_tr = torch.tensor(X[i_tr], device=DEVICE)
    y_tr = torch.tensor(Y[i_tr], device=DEVICE)
    m_tr = torch.tensor(M[i_tr], device=DEVICE)
    x_va = torch.tensor(X[i_va], device=DEVICE)
    x_te = torch.tensor(X[i_te], device=DEVICE)

    # one positive-class weight per assay, from the training pile only
    pos = (y_tr * m_tr).sum(0)
    neg = ((1 - y_tr) * m_tr).sum(0)
    pos_weight = (neg / pos.clamp(min=1.0)).clamp(1.0, 50.0).to(DEVICE)

    model = MultiTaskNet(n_in=X.shape[1], hidden=cfg["hidden"],
                         n_tasks=Y.shape[1], dropout=cfg["dropout"],
                         input_dropout=cfg["input_dropout"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           weight_decay=cfg["weight_decay"])

    best = {"valid": -1.0, "state": None, "epoch": 0}
    n = len(i_tr)

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(n, device=DEVICE)
        for start in range(0, n, BATCH):
            b = order[start:start + BATCH]
            opt.zero_grad()
            loss = masked_loss(model(x_tr[b]), y_tr[b], m_tr[b], pos_weight)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(model(x_va)).cpu().numpy()
        auc_va = float(np.nanmean(per_task_auc(Y[i_va], p_va, M[i_va])))

        if auc_va > best["valid"]:
            best = {"valid": auc_va, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}}
        if epoch - best["epoch"] >= PATIENCE:
            break
        if verbose and epoch % 10 == 0:
            print(f"    epoch {epoch:3d}  valid {auc_va:.3f}  "
                  f"(best {best['valid']:.3f})")

    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        p_va = torch.sigmoid(model(x_va)).cpu().numpy()
        p_te = torch.sigmoid(model(x_te)).cpu().numpy()

    return {
        "valid_per_task": per_task_auc(Y[i_va], p_va, M[i_va]),
        "test_per_task": per_task_auc(Y[i_te], p_te, M[i_te]),
        "best_epoch": best["epoch"],
        "state": best["state"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    args = ap.parse_args()

    df, i_tr, i_va, i_te, n_scaffolds = load_split()
    print(f"\n{len(df)} molecules, {n_scaffolds} scaffolds | device: {DEVICE}")
    print(f"train {len(i_tr)} | valid {len(i_va)} | test {len(i_te)}")

    print("\nturning molecules into numbers ...", flush=True)
    _, X, keep = F.featurize_frame(df)
    labels = df[F.TASKS].to_numpy(dtype=np.float32)

    M = (~np.isnan(labels)).astype(np.float32)     # 1 = measured, 0 = blank
    Y = np.nan_to_num(labels, nan=0.0)             # blanks are masked anyway

    measured_tr = int(M[i_tr].sum())
    print(f"  fingerprints {X.shape}")
    print(f"  {measured_tr} measured labels in the training pile, "
          f"all of them usable")

    results = []
    t0 = time.time()
    for seed in range(args.seeds):
        print(f"\nseed {seed}")
        r = run_seed(seed, X, Y, M, i_tr, i_va, i_te, args.epochs,
                     verbose=(seed == 0))
        v = float(np.nanmean(r["valid_per_task"]))
        t = float(np.nanmean(r["test_per_task"]))
        print(f"  stopped at epoch {r['best_epoch']}  "
              f"valid {v:.3f}  test {t:.3f}")
        results.append(r)

    valid_means = np.array([np.nanmean(r["valid_per_task"]) for r in results])
    test_means = np.array([np.nanmean(r["test_per_task"]) for r in results])

    print(f"\nacross {args.seeds} seeds ({time.time() - t0:.0f} s)")
    print(f"  valid  {valid_means.mean():.3f} +/- {valid_means.std():.3f}")
    print(f"  test   {test_means.mean():.3f} +/- {test_means.std():.3f}")

    # the model we keep is the one that did best on VALID, never on TEST
    best_i = int(np.argmax(valid_means))
    best = results[best_i]
    print(f"\nkeeping seed {best_i} (best on the validation pile)")

    per_task = {
        t: {"valid": float(best["valid_per_task"][k]),
            "test": float(best["test_per_task"][k])}
        for k, t in enumerate(F.TASKS)
    }
    summary = {
        "per_task": per_task,
        "mean_valid": float(valid_means[best_i]),
        "mean_test": float(test_means[best_i]),
        "seed_valid_mean": float(valid_means.mean()),
        "seed_valid_std": float(valid_means.std()),
        "seed_test_mean": float(test_means.mean()),
        "seed_test_std": float(test_means.std()),
        "seeds": args.seeds,
        "kept_seed": best_i,
        "architecture": [F.FP_BITS, *HIDDEN, len(F.TASKS)],
    }

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "neural_net.json").write_text(json.dumps(summary, indent=2))
    torch.save(best["state"], ROOT / "results" / "model.pt")
    print(f"\nwrote results/neural_net.json and results/model.pt")
    print("\nnow run:  python src/export_web.py")


if __name__ == "__main__":
    main()
