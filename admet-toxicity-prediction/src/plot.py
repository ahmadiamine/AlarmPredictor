"""
Make the figures for the README.

  python src/plot.py

results/model_comparison.png   the four models, per assay and on average
results/single_vs_multi.png    what sharing and masking are worth
results/label_gaps.png         where the measurements are missing
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import features as F

ROOT = Path(__file__).resolve().parents[1]
INK = "#22201d"
COLORS = {"Logistic regression": "#9aa0a6", "Random forest": "#b3261e",
          "Neural net, single-task": "#c9a227", "Neural net, multi-task": "#1f6f4a"}


def load():
    """Read whatever results exist; figures for missing ones are skipped."""
    r = {}
    for key, fn in (("baselines", "baselines.json"), ("nn", "neural_net.json"),
                    ("svm", "single_vs_multi.json")):
        path = ROOT / "results" / fn
        r[key] = json.loads(path.read_text()) if path.exists() else None
        if r[key] is None:
            print(f"  (skipping figures that need {fn} - run the step that "
                  f"writes it)")
    return r


def comparison(r):
    tasks = F.TASKS
    series = {
        "Logistic regression": [r["baselines"]["logistic_regression"][t]["test"] for t in tasks],
        "Random forest": [r["baselines"]["random_forest"][t]["test"] for t in tasks],
        "Neural net, multi-task": [r["nn"]["per_task"][t]["test"] for t in tasks],
    }

    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=160)
    x = np.arange(len(tasks))
    width = 0.27
    for i, (name, vals) in enumerate(series.items()):
        ax.bar(x + (i - 1) * width, vals, width, label=name,
               color=COLORS[name], edgecolor="white", linewidth=0.6)

    ax.axhline(0.5, color=INK, lw=0.9, ls="--", zorder=0)
    ax.text(len(tasks) - 0.4, 0.508, "coin flip", fontsize=8, color=INK, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, rotation=40, ha="right", fontsize=9)
    ax.set_ylim(0.4, 0.95)
    ax.set_ylabel("ROC-AUC on unseen scaffolds", fontsize=10)
    ax.set_title("Twelve alarms, three models, chemistry none of them had seen",
                 fontsize=12.5, pad=12, weight="bold")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", alpha=0.13, lw=0.6)
    fig.tight_layout()
    out = ROOT / "results" / "model_comparison.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


def single_vs_multi(r):
    s, m = r["svm"]["single_task"], r["svm"]["multi_task"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=160)

    names = ["One network per alarm\n(blanks dropped)",
             "One shared network\n(blanks masked)"]
    vals = [s["test_mean"], m["test_mean"]]
    errs = [s["test_std"], m["test_std"]]
    bars = ax.barh(names, vals, xerr=errs, height=0.5,
                   color=[COLORS["Neural net, single-task"],
                          COLORS["Neural net, multi-task"]],
                   error_kw={"ecolor": INK, "capsize": 4, "lw": 1})
    for rect, v in zip(bars, vals):
        ax.text(v + 0.012, rect.get_y() + rect.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=11, weight="bold", color=INK)

    ax.set_xlim(0.5, 0.75)
    ax.axvline(0.5, color=INK, lw=0.8)
    ax.set_xlabel("ROC-AUC on unseen scaffolds, averaged over 12 alarms", fontsize=9.5)
    ax.set_title(f"Sharing and masking are worth {r['svm']['gain_test']:+.3f}",
                 fontsize=12.5, pad=10, weight="bold")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=9.5)
    ax.grid(axis="x", alpha=0.13, lw=0.6)
    fig.tight_layout()
    out = ROOT / "results" / "single_vs_multi.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


def label_gaps():
    df = pd.read_csv(ROOT / "data" / "tox21_clean.csv")
    m = df[F.TASKS].notna().to_numpy()
    sample = m[:260]

    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=160)
    ax.imshow(sample.T, aspect="auto", interpolation="nearest",
              cmap=matplotlib.colors.ListedColormap(["#f0ece3", "#1f6f4a"]))
    ax.set_yticks(range(len(F.TASKS)))
    ax.set_yticklabels(F.TASKS, fontsize=8.5)
    ax.set_xlabel("molecules (first 260 of 7,381)", fontsize=10)
    pct = 100 * (1 - m.mean())
    ax.set_title(f"{pct:.0f}% of the laboratory results were never measured",
                 fontsize=12.5, pad=12, weight="bold")
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.13, -0.02, "green = measured     pale = never tested",
             fontsize=9, color="#6b675f")
    fig.tight_layout()
    out = ROOT / "results" / "label_gaps.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    r = load()
    if r["baselines"] and r["nn"]:
        comparison(r)
    if r["svm"]:
        single_vs_multi(r)
    label_gaps()
