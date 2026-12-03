"""
Step 6: look inside the trained pandemonium.

Prints to the terminal and also saves pictures in results/3_model_inspection/:
analysis_report.png and trace_<image number>.png

    python final_model.py        # train once, writes pandemonium_model.json
    python analyze.py            # report + trace one right and one wrong digit
    python analyze.py 17         # trace validation image number 17
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Rectangle

from Pandemonium import accuracy, load_mnist, load_model


def confusion_matrix(labels, predictions, n=10):
    """Row = true digit, column = what the decision demon said."""
    m = np.zeros((n, n), dtype=int)
    np.add.at(m, (labels, predictions), 1)
    return m


def confidence(shrieks):
    """Selfridge's 'unequivocal' test: how far does the loudest demon
    outshine the next one? (gap divided by the spread of all ten shrieks,
    so it does not depend on the overall volume). Needs no labels."""
    top2 = np.sort(shrieks, axis=1)[:, -2:]
    return (top2[:, 1] - top2[:, 0]) / (shrieks.std(axis=1) + 1e-9)


def print_report(labels, shrieks):
    pred = shrieks.argmax(axis=1)
    print(f"validation accuracy: {accuracy(pred, labels):.4f}\n")

    m = confusion_matrix(labels, pred)
    print("confusion matrix (rows = true, columns = guessed)")
    print("     " + "".join(f"{d:5d}" for d in range(10)) + "   recall")
    for d in range(10):
        print(f"{d:3d} |" + "".join(f"{v:5d}" for v in m[d])
              + f"   {m[d, d] / m[d].sum():.3f}")
    wrong = m.copy()
    np.fill_diagonal(wrong, 0)
    print("most common mistakes:")
    for flat in np.argsort(wrong, axis=None)[::-1][:5]:
        t, g = np.unravel_index(flat, wrong.shape)
        print(f"  true {t} guessed {g}: {wrong[t, g]} times")

    print("\ndoes confidence predict correctness? (five equal groups)")
    conf = confidence(shrieks)
    for i, group in enumerate(np.array_split(np.argsort(conf), 5), 1):
        print(f"  group {i} (confidence {conf[group].min():.2f}-"
              f"{conf[group].max():.2f}): accuracy "
              f"{accuracy(pred[group], labels[group]):.3f}")


def draw(image, rects=()):
    """ASCII picture; rectangle corners are marked A, B, C."""
    grid = [["#" if v > 0.5 else "+" if v > 0.1 else "." for v in row]
            for row in image]
    for letter, (r0, r1, c0, c1) in zip("ABC", rects):
        for r in (r0, r1 - 1):
            for c in (c0, c1 - 1):
                grid[r][c] = letter
    return "\n".join("    " + "".join(row) for row in grid)


# --------------------------------------------------------------------------
# Pictures
# --------------------------------------------------------------------------
OUT = Path(__file__).parent / "results" / "3_model_inspection"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b8b8b8"
RECT_COLORS = ("#e5322d", "#008a17", "#6a4ce2")  # rectangles A, B, C
REDS = LinearSegmentedColormap.from_list(
    "reds", ["#ffffff", "#f59a7a", "#8f1d14"])


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print(f"\npicture saved: results/3_model_inspection/{name}")


def plot_report(labels, shrieks):
    """Confusion matrix and accuracy by confidence group."""
    pred = shrieks.argmax(axis=1)
    m = confusion_matrix(labels, pred)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13, 5.8), width_ratios=(1.15, 1),
        layout="constrained")

    # Colour only the mistakes, scaled to the largest mistake of THIS run,
    # so the correct counts on the diagonal don't wash them out.
    wrong = m.copy()
    np.fill_diagonal(wrong, 0)
    norm = PowerNorm(1.6, vmin=0, vmax=max(wrong.max(), 1))  # >1: favour big
    left.imshow(wrong, cmap=REDS, norm=norm)
    # outline the five largest mistake counts (ties are all included)
    counts = np.sort(wrong[wrong > 0])[::-1]
    cutoff = counts[min(4, len(counts) - 1)] if len(counts) else np.inf
    for (r, c), v in np.ndenumerate(m):
        correct, top = r == c, r != c and v >= cutoff
        if correct:  # neutral: not part of the mistake colour scale
            left.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1,
                                     color="#e4e6ea"))
        if top:
            left.add_patch(Rectangle((c - 0.45, r - 0.45), 0.9, 0.9,
                                     fill=False, edgecolor="#191919",
                                     linewidth=2))
        if v:
            dark = not correct and norm(v) > 0.45
            left.text(c, r, v, ha="center", va="center",
                      fontsize=11 if top else 8,
                      fontweight="bold" if top else "normal",
                      color="white" if dark else
                      "#666666" if correct else "#191919")
    left.set_xticks(range(10))
    left.set_yticks(range(10))
    left.set_xlabel("guessed digit")
    left.set_ylabel("true digit")
    left.set_title("Mistakes (darker = more common; boxed = top five)\n"
                   "grey diagonal = correct", loc="left", fontsize=11)

    groups = np.array_split(np.argsort(confidence(shrieks)), 5)
    acc = [100 * accuracy(pred[g], labels[g]) for g in groups]
    bars = right.bar(["least\nconfident", "2", "3", "4", "most\nconfident"],
                     acc, color=BLUE, width=0.65)
    right.bar_label(bars, fmt="%.1f%%", padding=3)
    right.set_ylim(0, 108)
    right.set_ylabel("accuracy (%)")
    right.set_title("Does confidence predict correctness?", loc="left")
    right.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"Validation accuracy {100 * accuracy(pred, labels):.2f}%",
                 fontweight="bold")
    save(fig, "analysis_report.png")


def leaf_rects(spec):
    """All rectangles a subdemon looks at (a conjugate has several parts)."""
    if spec[0] == "conj":
        return leaf_rects(spec[2]) + leaf_rects(spec[3])
    return list(spec[1])


def plot_trace(model, image, label, index, shrieks, win, other, share,
               output, top=4):
    """The digit, the ten shrieks, and the most influential subdemons with
    the places they look at."""
    ranked = np.argsort(share)
    fig = plt.figure(figsize=(13, 9.5), layout="constrained")
    grid = fig.add_gridspec(3, top, height_ratios=(1.25, 1, 1))

    ax = fig.add_subplot(grid[0, 0])
    ax.imshow(image, cmap="gray_r", vmin=0, vmax=1)
    ax.set_title(f"true {label}, guessed {win}", fontweight="bold")
    ax.axis("off")

    ax = fig.add_subplot(grid[0, 1:])
    colors = [BLUE if d == win else ORANGE if d == other else GREY
              for d in range(10)]
    ax.bar(range(10), shrieks, color=colors)
    ax.axhline(0, color="#191919", linewidth=0.8)
    ax.set_xticks(range(10))
    ax.set_title(f"Shrieks of the ten cognitive demons (blue = guess {win}, "
                 f"orange = {other})", loc="left")
    ax.spines[["top", "right"]].set_visible(False)

    rows = ((ranked[::-1][:top], win, BLUE), (ranked[:top], other, ORANGE))
    for row, (ids, digit, color) in enumerate(rows, 1):
        for col, i in enumerate(ids):
            spec = model.subdemons.specs[i]
            ax = fig.add_subplot(grid[row, col])
            ax.imshow(image, cmap="gray_r", vmin=0, vmax=1)
            for k, (r0, r1, c0, c1) in enumerate(leaf_rects(spec)):
                edge = RECT_COLORS[k % 3]
                ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0,
                                       fill=False, edgecolor=edge,
                                       linewidth=1.8))
                ax.text(c0, r0, "ABCDEFGHIJKLMNOPQRSTUVWX"[k], color=edge,
                        fontsize=10, fontweight="bold", va="top")
            kind = "conjugate" if spec[0] == "conj" else spec[0]
            ax.set_title(f"#{i} {kind}\nfavours {digit} by {abs(share[i]):.2f}"
                         f"  (output {output[i]:.2f})", fontsize=10,
                         color="#191919")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(color)
                spine.set_linewidth(3)

    fig.suptitle(f"Validation image {index}: top row of subdemons pushed "
                 f"toward {win} (blue frame), bottom row toward {other} "
                 f"(orange frame)")
    save(fig, f"trace_{index}.png")


def trace(model, image, label, index, top=5):
    """Why did the decision demon choose what it chose?

    The winner beats the runner-up by sum_i f_i * (w_i,win - w_i,other),
    so each subdemon's term is exactly its share of that lead.
    """
    flat = image.reshape(1, -1)
    f = model.subdemons(flat)[0]
    w = model.cognitive.weights
    shrieks = f @ w
    order = np.argsort(shrieks)[::-1]
    win = order[0]
    # compare with the runner-up if right, with the true digit if wrong
    other = order[1] if win == label else label
    share = f * (w[:, win] - w[:, other])
    assert np.isclose(share.sum(), shrieks[win] - shrieks[other])

    print(f"\n{'=' * 60}\nvalidation image {index}: true {label}, "
          f"guessed {win}  ({'RIGHT' if win == label else 'WRONG'})")
    print(draw(image))
    print("shrieks, loudest first: "
          + "  ".join(f"{d}:{shrieks[d]:.2f}" for d in order))
    print(f"confidence: {confidence(shrieks[None])[0]:.2f}")
    print(f"lead of {win} over {other}: {shrieks[win] - shrieks[other]:.2f}")

    ranked = np.argsort(share)
    for title, ids in ((f"pushed toward {win}", ranked[::-1][:top]),
                       (f"pushed toward {other}", ranked[:top])):
        print(f"\ntop subdemons that {title}:")
        for i in ids:
            print(f"  share {share[i]:+.2f}  output {f[i]:.2f}  "
                  f"{model.subdemons.describe(int(i))}")

    best = int(ranked[-1])
    spec = model.subdemons.specs[best]
    if spec[0] != "conj":
        print(f"\nwhere the strongest supporter (#{best}, {spec[0]}) looks:")
        print(draw(image, spec[1]))

    plot_trace(model, image, label, index, shrieks, win, other, share, f)


if __name__ == "__main__":
    model = load_model()
    x, y = load_mnist()["val"]
    shrieks = model.shrieks(x)
    pred = shrieks.argmax(axis=1)

    if len(sys.argv) > 1:
        i = int(sys.argv[1])
        trace(model, x[i], y[i], i)
    else:
        print_report(y, shrieks)
        plot_report(y, shrieks)
        for i in (int(np.argmax(pred == y)), int(np.argmax(pred != y))):
            trace(model, x[i], y[i], i)
