"""
Configuration study for the pandemonium: vary one thing at a time, measure
validation accuracy over several seeds, draw graphs, combine the winners.

    python experiments.py           # run everything (results/ folder)
    python experiments.py --plots   # only redraw graphs from the saved CSVs

Only the validation set is used to compare choices. The test set is never
loaded into a model here.
"""
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import Pandemonium as P

OUT = Path(__file__).parent / "results"
SEEDS = (0, 1, 2)

BASELINE = dict(n=300, kinds=None, sharpness=10.0, bell_width=0.1,
                max_side=14, lr=0.01, train_size=50_000, drop_frac=0.0)

# factor name -> (config key, values tried, axis label)
FACTORS = {
    "n_subdemons": ("n", [50, 100, 200, 300, 600, 1200, 2000],
                    "number of subdemons"),
    "kinds": ("kinds", [None,
                        ["density"], ["greater"], ["equal"], ["max"],
                        ["greater", "equal", "max"],
                        ["density", "equal", "max"],
                        ["density", "greater", "max"],
                        ["density", "greater", "equal"]],
              "subdemon kinds used"),
    "sharpness": ("sharpness", [2.0, 5.0, 10.0, 20.0, 40.0],
                  "sharpness of greater / max"),
    "bell_width": ("bell_width", [0.025, 0.05, 0.1, 0.2, 0.4],
                   "bell width of equal"),
    "rect_size": ("max_side", [6, 10, 14, 20, 28],
                  "largest rectangle side (pixels)"),
    "learning_rate": ("lr", [0.002, 0.005, 0.01, 0.02, 0.05],
                      "gradient descent learning rate"),
    "train_size": ("train_size", [1000, 5000, 20_000, 50_000],
                   "training images"),
    "selection": ("drop_frac", [0.0, 0.1, 0.2, 0.4],
                  "fraction dropped per generation"),
}
CATEGORICAL = {"kinds", "selection"}
# file-name order of the graphs, in the order to present them
PRESENT_ORDER = ["train_size", "n_subdemons", "kinds", "rect_size",
                 "sharpness", "bell_width", "learning_rate", "selection",
                 "importance"]
LOG_X = {"n_subdemons", "sharpness", "bell_width", "learning_rate",
         "train_size"}


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------
DATA = P.load_mnist()
X_TRAIN = DATA["train"][0].reshape(len(DATA["train"][0]), -1)
Y_TRAIN = DATA["train"][1]
X_VAL = DATA["val"][0].reshape(len(DATA["val"][0]), -1)
Y_VAL = DATA["val"][1]
_cache = {}


def run_one(config, seed):
    """Train one pandemonium; return (train_acc, val_acc, seconds)."""
    key = (json.dumps(config, sort_keys=True), seed)
    if key in _cache:
        return _cache[key]
    start = time.perf_counter()
    x, y = X_TRAIN[:config["train_size"]], Y_TRAIN[:config["train_size"]]
    pool = P.SubdemonPool(n=config["n"], seed=seed, kinds=config["kinds"],
                          sharpness=config["sharpness"],
                          bell_width=config["bell_width"],
                          max_side=config["max_side"])
    # smaller training sets get more epochs, so the number of weight
    # updates stays comparable (capped at 200)
    epochs = min(200, round(20 * 50_000 / len(y)))

    def train(cognitive, f, labels, n_epochs=epochs):
        P.gradient_descent(cognitive, f, labels, epochs=n_epochs,
                           lr=config["lr"], seed=seed, verbose=False)

    if config["drop_frac"] > 0:  # natural selection on the subdemons first
        cognitive = P.CognitiveDemons(pool.n, seed=seed)
        train(cognitive, pool(x), y)
        P.evolve(pool, cognitive, x, y, X_VAL, Y_VAL, generations=5,
                 drop_frac=config["drop_frac"],
                 train_fn=lambda c, f, t: train(c, f, t, 10),
                 score_fn=lambda f, t, w: -P.cross_entropy(f, t, w),
                 verbose=False)

    # final weights are always trained from scratch the same way, so runs
    # with and without selection differ only in their subdemons
    f_train, f_val = pool(x), pool(X_VAL)
    cognitive = P.CognitiveDemons(pool.n, seed=seed)
    train(cognitive, f_train, y)
    result = (P.score_weights(f_train, y, cognitive.weights)[1],
              P.score_weights(f_val, Y_VAL, cognitive.weights)[1],
              time.perf_counter() - start)
    _cache[key] = result
    return result


def label_of(factor, value):
    if factor == "kinds":
        if value is None:
            return "all four"
        if len(value) == 1:
            return f"only {value[0]}"
        missing = set(P.SubdemonPool.KINDS) - set(value)
        return f"without {missing.pop()}"
    if factor == "selection":
        return "no selection" if value == 0 else f"drop {value:.0%}"
    return f"{value:g}"


# --------------------------------------------------------------------------
# Studies
# --------------------------------------------------------------------------
def write_csv(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


SWEEP_HEADER = ["factor", "value", "label", "seed", "train_acc", "val_acc",
                "seconds"]


def run_sweeps():
    rows = []
    for factor, (key, values, _) in FACTORS.items():
        for value in values:
            accs = []
            for seed in SEEDS:
                config = {**BASELINE, key: value}
                tr, va, sec = run_one(config, seed)
                rows.append([factor, json.dumps(value), label_of(factor, value),
                             seed, tr, va, sec])
                accs.append(va)
            print(f"{factor:14s} {label_of(factor, value):16s} "
                  f"val {np.mean(accs):.4f} +- {np.std(accs):.4f}", flush=True)
            write_csv("sweeps.csv", SWEEP_HEADER, rows)


def run_combined():
    """Take the best value of every factor (by mean val) and try them all
    together. Factors can interact, so this must be measured, not assumed."""
    summary = summarize()
    best = dict(BASELINE)
    for factor, (key, _, _) in FACTORS.items():
        top = max(summary[factor], key=lambda r: r["mean"])
        best[key] = top["value"]
    print("\nbest value of each factor:", best, flush=True)
    rows = []
    for name, config in (("baseline", BASELINE), ("combined best", best)):
        for seed in SEEDS:
            tr, va, sec = run_one(config, seed)
            rows.append([name, seed, tr, va, sec, json.dumps(config)])
        accs = [r[3] for r in rows if r[0] == name]
        print(f"{name:14s} val {np.mean(accs):.4f} +- {np.std(accs):.4f}",
              flush=True)
    write_csv("combined.csv",
              ["config", "seed", "train_acc", "val_acc", "seconds", "settings"],
              rows)


def run_method_comparison():
    """Same 300 subdemons, accuracy against wall-clock time."""
    pool = P.SubdemonPool(n=300, seed=0)
    f_train, f_val = pool(X_TRAIN), pool(X_VAL)
    sub = np.random.default_rng(1).choice(len(Y_TRAIN), 5000, replace=False)
    rows = []

    def add(name, history):
        rows.extend([name, step, sec, tr, va] for step, sec, tr, va in history)
        print(f"{name:34s} val {history[-1][3]:.4f} in {history[-1][1]:.1f}s",
              flush=True)

    c = P.CognitiveDemons(300, seed=0)
    add("hill-climbing (5k images)", P.hill_climb(
        c, f_train[sub], Y_TRAIN[sub], f_val, Y_VAL, steps=40_000,
        margin_weight=5.0, log_every=2000))
    for name, idx in (("gradient descent (5k images)", sub),
                      ("gradient descent (50k images)", slice(None))):
        c = P.CognitiveDemons(300, seed=0)
        add(name, P.gradient_descent(
            c, f_train[idx], Y_TRAIN[idx], f_val, Y_VAL, epochs=20,
            log_every=1, verbose=False))
    write_csv("methods.csv",
              ["method", "step", "seconds", "train_acc", "val_acc"], rows)


# --------------------------------------------------------------------------
# Graphs
# --------------------------------------------------------------------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.figsize": (9, 5), "figure.dpi": 160, "font.size": 12,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titleweight": "bold",
})


def read_csv(name):
    with open(OUT / name, newline="") as f:
        return list(csv.DictReader(f))


def summarize():
    """factor -> list of {value, label, mean, std, seconds} in run order."""
    groups = {}
    for row in read_csv("sweeps.csv"):
        groups.setdefault(row["factor"], {}).setdefault(
            (row["value"], row["label"]), []).append(row)
    return {
        factor: [{
            "value": json.loads(value), "label": label,
            "mean": np.mean([float(r["val_acc"]) for r in rows]),
            "std": np.std([float(r["val_acc"]) for r in rows]),
            "seconds": np.mean([float(r["seconds"]) for r in rows]),
        } for (value, label), rows in values.items()]
        for factor, values in groups.items()
    }


def save(fig, name):
    fig.tight_layout()
    folder = OUT / ("1_learning_method" if name == "methods.png"
                    else "2_configuration_study")
    folder.mkdir(parents=True, exist_ok=True)
    stem = name.removesuffix(".png")
    if stem in PRESENT_ORDER:
        name = f"{PRESENT_ORDER.index(stem) + 1}_{name}"
    fig.savefig(folder / name)
    plt.close(fig)


def plot_factor(factor, results):
    axis_label = FACTORS[factor][2]
    mean = np.array([r["mean"] for r in results]) * 100
    std = np.array([r["std"] for r in results]) * 100
    best = int(np.argmax(mean))
    fig, ax = plt.subplots()
    if factor in CATEGORICAL:
        order = np.argsort(mean)
        pos = np.arange(len(order))
        ax.errorbar(mean[order], pos, xerr=std[order], fmt="o", color=BLUE,
                    markersize=9, linewidth=2, capsize=4)
        ax.set_yticks(pos, [results[i]["label"] for i in order])
        for p, i in zip(pos, order):
            ax.annotate(f"{mean[i]:.2f}%", (mean[i], p), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=10)
        ax.set_xlabel("validation accuracy (%)")
        ax.set_ylim(-0.6, len(order) - 0.3)
        ax.margins(x=0.1)
    else:
        x = [r["value"] for r in results]
        ax.errorbar(x, mean, yerr=std, marker="o", color=BLUE, markersize=8,
                    linewidth=2, capsize=4)
        if factor in LOG_X:
            ax.set_xscale("log")
        ax.set_xticks(x, [f"{v:g}" for v in x])
        ax.minorticks_off()
        ax.annotate(f"best: {x[best]:g} ({mean[best]:.2f}%)",
                    (x[best], mean[best]), xytext=(0, 12),
                    textcoords="offset points", ha="center", fontsize=11)
        ax.set_xlabel(axis_label)
        ax.set_ylabel("validation accuracy (%)")
        ax.margins(x=0.1, y=0.18)
    ax.set_title(f"Effect of {axis_label}")
    save(fig, f"{factor}.png")


def plot_importance(summary):
    spread = {f: (max(r["mean"] for r in rs) - min(r["mean"] for r in rs)) * 100
              for f, rs in summary.items()}
    names = sorted(spread, key=spread.get)
    fig, ax = plt.subplots()
    ax.barh([FACTORS[n][2] for n in names], [spread[n] for n in names],
            color=BLUE, height=0.6)
    for i, n in enumerate(names):
        ax.annotate(f"{spread[n]:.1f}", (spread[n], i), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=11)
    ax.set_xlabel("gap between best and worst setting tried "
                  "(accuracy points)")
    ax.set_title("Which choices matter most?")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.1)
    save(fig, "importance.png")


def plot_methods():
    series = {}
    for row in read_csv("methods.csv"):
        series.setdefault(row["method"], []).append(
            (float(row["seconds"]), float(row["val_acc"]) * 100))
    fig, ax = plt.subplots()
    for (name, points), color, marker in zip(
            series.items(), (BLUE, ORANGE, AQUA), ("o", "s", "^")):
        sec, acc = zip(*points)
        sec = np.maximum(sec, 0.005)  # the step-0 point, for the log axis
        ax.plot(sec, acc, color=color, marker=marker, markersize=5,
                linewidth=2, label=f"{name}: {acc[-1]:.1f}%")
    ax.set_xscale("log")
    ax.set_xlabel("training time in seconds (log scale)")
    ax.set_ylabel("validation accuracy (%)")
    ax.set_title("Hill-climbing vs gradient descent, same 300 subdemons")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "methods.png")


def make_plots():
    summary = summarize()
    for factor, results in summary.items():
        plot_factor(factor, results)
    plot_importance(summary)
    plot_methods()
    print("graphs written to", OUT)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if "--plots" not in sys.argv:
        run_method_comparison()
        run_sweeps()
        run_combined()
    make_plots()
