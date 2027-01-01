"""
The two models the neural network has to beat.

  python src/baselines.py

MODEL 1 - logistic regression on 12 measured properties
    One knob per property, added up and squeezed into a probability. Readable,
    fast, and the same family of model used in the two earlier projects in this
    portfolio. It cannot express combinations: greasiness counts the same amount
    whatever else is in the molecule.

MODEL 2 - random forest on 2048 structural pieces
    500 decision trees voting. Each tree sees a random slice of the molecules and
    may only ask about a random subset of the pieces, so their mistakes cancel
    out. Combinations come free, because a path down a tree is a combination.

    On molecular fingerprints at this dataset size, random forests are a
    genuinely hard opponent - they frequently beat graph neural networks in
    published benchmarks. This is the bar that matters.

Both are trained SEPARATELY FOR EACH ASSAY, and for each assay they can only use
molecules that were actually measured in it. Molecules with a missing label are
dropped. That limitation is the whole reason the neural network exists, so it is
counted and printed here.

Scores are reported on the validation pile (used to pick a winner) and on the
test pile (reported once, at the end).
"""
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import features as F
from split import load_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def fit_and_score(model, X, y, idx_tr, eval_idx):
    """
    Train once on the labelled rows of idx_tr, then score on each evaluation
    pile in eval_idx.

    Rows whose label for this assay is missing are dropped - a separate model
    per assay has no way to use them.
    """
    m_tr = ~np.isnan(y[idx_tr])
    X_tr, y_tr = X[idx_tr][m_tr], y[idx_tr][m_tr]
    if len(np.unique(y_tr)) < 2:
        return [np.nan] * len(eval_idx), int(m_tr.sum())

    model.fit(X_tr, y_tr)

    scores = []
    for idx_ev in eval_idx:
        m_ev = ~np.isnan(y[idx_ev])
        X_ev, y_ev = X[idx_ev][m_ev], y[idx_ev][m_ev]
        if len(np.unique(y_ev)) < 2:
            scores.append(np.nan)
        else:
            scores.append(roc_auc_score(y_ev, model.predict_proba(X_ev)[:, 1]))
    return scores, int(m_tr.sum())


def main():
    df, i_tr, i_va, i_te, n_scaffolds = load_split()
    print(f"\n{len(df)} molecules, {n_scaffolds} scaffolds")
    print(f"train {len(i_tr)} | valid {len(i_va)} | test {len(i_te)}")

    print("\nturning molecules into numbers ...", flush=True)
    desc, fps, keep = F.featurize_frame(df)
    assert len(keep) == len(df), "a molecule failed to parse after cleaning"
    labels = df[F.TASKS].to_numpy(dtype=np.float64)
    print(f"  descriptors {desc.shape} | fingerprints {fps.shape}")

    results = {"logistic_regression": {}, "random_forest": {}}
    dropped_total = 0

    print(f"\n{'assay':16} {'LR valid':>9} {'LR test':>8} "
          f"{'RF valid':>9} {'RF test':>8}  {'dropped':>8}")
    t0 = time.time()
    for k, task in enumerate(F.TASKS):
        y = labels[:, k]

        lr = Pipeline([("scale", StandardScaler()),
                       ("clf", LogisticRegression(max_iter=3000, random_state=SEED,
                                                  class_weight="balanced"))])
        (lr_va, lr_te), n_tr = fit_and_score(lr, desc, y, i_tr, (i_va, i_te))

        rf = RandomForestClassifier(n_estimators=500, random_state=SEED,
                                    n_jobs=-1, min_samples_leaf=2,
                                    class_weight="balanced_subsample")
        (rf_va, rf_te), _ = fit_and_score(rf, fps, y, i_tr, (i_va, i_te))

        dropped = len(i_tr) - n_tr
        dropped_total += dropped
        results["logistic_regression"][task] = {"valid": lr_va, "test": lr_te}
        results["random_forest"][task] = {"valid": rf_va, "test": rf_te}
        print(f"{task:16} {lr_va:9.3f} {lr_te:8.3f} {rf_va:9.3f} {rf_te:8.3f} "
              f"{dropped:8d}")

    summary = {}
    for name in results:
        summary[name] = {
            f"mean_{pile}": float(np.nanmean([results[name][t][pile]
                                              for t in F.TASKS]))
            for pile in ("valid", "test")
        }
    for name in results:
        results[name].update(summary[name])

    print(f"\n{'MEAN of 12':16} "
          f"{summary['logistic_regression']['mean_valid']:9.3f} "
          f"{summary['logistic_regression']['mean_test']:8.3f} "
          f"{summary['random_forest']['mean_valid']:9.3f} "
          f"{summary['random_forest']['mean_test']:8.3f}")

    print(f"\ntraining rows thrown away because the label was missing: "
          f"{dropped_total} across the 12 separate models")
    print(f"({time.time() - t0:.0f} seconds)")

    (ROOT / "results").mkdir(exist_ok=True)
    out = ROOT / "results" / "baselines.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")
    print("\nnow run:  python src/train_nn.py")


if __name__ == "__main__":
    main()
