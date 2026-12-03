"""
Size-only robustness: every test digit resized by the same factor, one factor
at a time, for 300-subdemon models with density only / all four / no density.

    python size_test.py

Trained on clean digits; nothing is tuned on these results.
"""
import csv

import matplotlib.pyplot as plt  # backend is set by distortion_test
import numpy as np

import Pandemonium as P
from distortion_test import PICTURES, OUT, flat, warp

SCALES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4)
VARIANTS = {
    "only density": (["density"], "#f47230", "s"),
    "all four": (None, "#257de0", "o"),
    "without density": (["greater", "equal", "max"], "#00b894", "^"),
}
SEEDS = range(5)

if __name__ == "__main__":
    PICTURES.mkdir(parents=True, exist_ok=True)
    data = P.load_mnist()
    x, y = flat(data["train"][0]), data["train"][1]
    x_test, y_test = data["test"]
    n = len(x_test)
    zero = np.zeros(n)
    sets = {s: flat(x_test if s == 1.0 else
                    warp(x_test, zero, zero, np.full(n, s))) for s in SCALES}

    acc = {}  # variant -> (seeds, scales) in percent
    for name, (kinds, _, _) in VARIANTS.items():
        rows = []
        for seed in SEEDS:
            pool = P.SubdemonPool(300, seed=seed, kinds=kinds)
            cognitive = P.CognitiveDemons(pool.n, seed=seed)
            P.gradient_descent(cognitive, pool(x), y, seed=seed, verbose=False)
            rows.append([100 * P.score_weights(pool(sets[s]), y_test,
                                               cognitive.weights)[1]
                         for s in SCALES])
        acc[name] = np.array(rows)
        print("done:", name, flush=True)

    print(f"\n{'scale':>6s}" + "".join(f"{v:>18s}" for v in VARIANTS)
          + f"{'no-density lead':>18s}")
    for i, s in enumerate(SCALES):
        lead = acc["without density"][:, i] - acc["all four"][:, i]
        print(f"{s:6.1f}" + "".join(f"{acc[v][:, i].mean():18.2f}"
                                    for v in VARIANTS)
              + f"{lead.mean():12.2f} ({int((lead > 0).sum())}/5)")

    with open(OUT / "size_only.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "seed", "scale", "accuracy_percent"])
        for name, table in acc.items():
            for seed, row in zip(SEEDS, table):
                writer.writerows([name, seed, s, v]
                                 for s, v in zip(SCALES, row))

    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    for lo, hi, shade in ((0.5, 1.4, "#f2f2f2"), (0.7, 1.2, "#e4e4e4")):
        ax.axvspan(lo, hi, color=shade, zorder=0)
    ax.text(0.95, 12, "mild range", ha="center", color="#666666")
    ax.text(0.55, 12, "extreme", ha="center", color="#666666")
    for name, (_, color, marker) in VARIANTS.items():
        ax.errorbar(SCALES, acc[name].mean(0), yerr=acc[name].std(0),
                    color=color, marker=marker, markersize=7, linewidth=2,
                    capsize=3, label=name)
    ax.set_xticks(SCALES)
    ax.set_xlabel("size of the digit (1.0 = original)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Resizing only, 300 subdemons, trained on original size",
                 loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(PICTURES / "size_only.png")
