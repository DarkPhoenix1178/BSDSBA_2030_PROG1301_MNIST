"""
Robustness check: how does a pandemonium trained on clean MNIST cope with
rotated, sheared and resized digits?

    python distortion_test.py             # mild distortions
    python distortion_test.py --extreme   # much stronger ones

Makes distorted copies of the test set (saved to results/), then scores
(1) the final saved model and (2) 300-subdemon models restricted to certain
kinds, to see whether `density` depends on MNIST's uniform digit size.
This is a curiosity test: nothing is tuned on it.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import Pandemonium as P

OUT = Path(__file__).parent / "results"
PICTURES = OUT / "4_robustness"
SEEDS = range(5)
MAX_ROTATE = 15.0           # degrees, either way
MAX_SHEAR = 0.25            # horizontal slant, either way
SCALE_RANGE = (0.7, 1.2)    # 1.0 = original size
SUFFIX = ""                 # added to output file names
if "--extreme" in sys.argv:
    MAX_ROTATE, MAX_SHEAR, SCALE_RANGE = 45.0, 0.6, (0.5, 1.4)
    SUFFIX = "_extreme"


def warp(images, angle, shear, scale):
    """Apply one affine transform per image about the image centre.

    angle (radians), shear and scale are arrays of length N. Each output
    pixel looks up where it came from (inverse mapping) and blends the four
    nearest source pixels (bilinear). Outside the image counts as blank.
    """
    n, size, _ = images.shape
    c, s = np.cos(angle), np.sin(angle)
    rotate = np.array([[c, -s], [s, c]]).transpose(2, 0, 1)
    slant = np.tile(np.eye(2), (n, 1, 1))
    slant[:, 0, 1] = shear
    forward = rotate @ slant * scale[:, None, None]
    inverse = np.linalg.inv(forward)

    centre = (size - 1) / 2
    ys, xs = np.mgrid[0:size, 0:size]
    grid = np.stack([xs.ravel() - centre, ys.ravel() - centre])  # (2, 784)
    src = inverse @ grid + centre                                 # (N, 2, 784)

    # pad with a blank border so out-of-image lookups read zero
    padded = np.pad(images, ((0, 0), (1, 1), (1, 1)))
    sx = np.clip(src[:, 0] + 1, 0, size + 1 - 1e-6)
    sy = np.clip(src[:, 1] + 1, 0, size + 1 - 1e-6)
    x0, y0 = sx.astype(int), sy.astype(int)
    fx, fy = sx - x0, sy - y0
    i = np.arange(n)[:, None]
    out = (padded[i, y0, x0] * (1 - fx) * (1 - fy)
           + padded[i, y0, x0 + 1] * fx * (1 - fy)
           + padded[i, y0 + 1, x0] * (1 - fx) * fy
           + padded[i, y0 + 1, x0 + 1] * fx * fy)
    return out.reshape(n, size, size).astype(np.float32)


def make_sets(images, seed=123):
    """name -> distorted copy of `images` (labels are unchanged)."""
    rng = np.random.default_rng(seed)
    n = len(images)
    angle = np.radians(rng.uniform(-MAX_ROTATE, MAX_ROTATE, n))
    shear = rng.uniform(-MAX_SHEAR, MAX_SHEAR, n)
    scale = rng.uniform(*SCALE_RANGE, n)
    zero, one = np.zeros(n), np.ones(n)
    return {
        "clean": images,
        "rotated": warp(images, angle, zero, one),
        "sheared": warp(images, zero, shear, one),
        "resized": warp(images, zero, zero, scale),
        "all three": warp(images, angle, shear, scale),
    }


def preview(sets, labels, path, columns=10):
    fig, axes = plt.subplots(len(sets), columns,
                             figsize=(columns, len(sets) * 1.05), dpi=160)
    for row, (name, images) in zip(axes, sets.items()):
        for j, ax in enumerate(row):
            ax.imshow(images[j], cmap="gray_r", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(name, rotation=0, ha="right", va="center")
    fig.suptitle("The same test digits under each distortion")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def flat(images):
    return images.reshape(len(images), -1)


if __name__ == "__main__":
    PICTURES.mkdir(parents=True, exist_ok=True)
    data = P.load_mnist()
    x, y = flat(data["train"][0]), data["train"][1]
    x_test, y_test = data["test"]
    sets = make_sets(x_test)
    preview(sets, y_test, PICTURES / f"distortion_examples{SUFFIX}.png")
    np.savez_compressed(
        OUT / f"distorted_test{SUFFIX}.npz", labels=y_test,
        images=(sets["all three"] * 255).round().astype(np.uint8))

    names = list(sets)
    rows = []

    def record(model_name, seed, predict):
        for name in names:
            acc = P.accuracy(predict(name), y_test)
            rows.append([model_name, seed, name, acc])

    final = P.load_model()
    record("final model (2000, no density)", 0,
           lambda name: final.predict(sets[name]))

    variants = {
        "only density": ["density"],
        "only greater": ["greater"],
        "only equal": ["equal"],
        "only max": ["max"],
        "all four": None,
        "without density": ["greater", "equal", "max"],
    }
    for variant, kinds in variants.items():
        for seed in SEEDS:
            pool = P.SubdemonPool(300, seed=seed, kinds=kinds)
            cognitive = P.CognitiveDemons(pool.n, seed=seed)
            P.gradient_descent(cognitive, pool(x), y, seed=seed, verbose=False)
            record(variant, seed, lambda name: np.argmax(
                pool(flat(sets[name])) @ cognitive.weights, axis=1))
        print("done:", variant, flush=True)

    with open(OUT / f"distortion{SUFFIX}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "seed", "test_set", "accuracy"])
        writer.writerows(rows)

    models = ["final model (2000, no density)", *variants]
    table = {m: [100 * np.mean([r[3] for r in rows
                                if r[0] == m and r[2] == s]) for s in names]
             for m in models}
    print(f"\n{'accuracy %':32s}" + "".join(f"{s:>11s}" for s in names)
          + f"{'errors x':>10s}")
    for m in models:
        growth = (100 - table[m][-1]) / (100 - table[m][0])
        print(f"{m:32s}" + "".join(f"{v:11.2f}" for v in table[m])
              + f"{growth:10.1f}")

    # graph: one line per 300-subdemon variant that matters for the question
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    pos = np.arange(len(names))
    for m, color, marker in (
            ("only density", "#f47230", "s"),
            ("all four", "#257de0", "o"),
            ("without density", "#00b894", "^")):
        ax.plot(pos, table[m], color=color, marker=marker, markersize=8,
                linewidth=2, label=m)
    ax.set_xticks(pos, names)
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Trained on clean digits, tested on distorted ones "
                 "(300 subdemons)", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PICTURES / f"distortion{SUFFIX}.png")
