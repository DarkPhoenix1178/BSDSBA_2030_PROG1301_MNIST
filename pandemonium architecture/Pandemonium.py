"""
Pandemonium (Selfridge, 1959) classifier for MNIST.

Step 1: data loading, train/validation/test split, accuracy, and the
four-level demon skeleton from Fig. 3 of the paper:

    Decision demon            -> picks the loudest shriek
    Cognitive demons (x10)    -> one per digit, weighted sum of subdemons
    Computational subdemons   -> feature detectors (added in step 2)
    Data demons               -> the 784 raw pixels
"""
import json
import struct
import time
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parent.parent / "data"  # shared by all models


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_idx_images(path):
    """Read an IDX3 image file -> float array (N, 28, 28) scaled to 0..1.

    File layout: 16-byte header (magic, count, rows, cols as big-endian
    int32), then one unsigned byte per pixel.
    """
    with open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"{path} is not an IDX image file"
        pixels = np.frombuffer(f.read(), dtype=np.uint8)
    return pixels.reshape(n, rows, cols).astype(np.float32) / 255.0


def load_idx_labels(path):
    """Read an IDX1 label file -> int array (N,). 8-byte header."""
    with open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"{path} is not an IDX label file"
        return np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)


def load_mnist(val_size=10_000, seed=0):
    """Return dict with train / val / test splits.

    The 60k training set is split into train and validation. Validation is
    what we use to tune and to score hill-climbing; the 10k test set is
    touched only for the final result.
    """
    x = load_idx_images(DATA_DIR / "train-images.idx3-ubyte")
    y = load_idx_labels(DATA_DIR / "train-labels.idx1-ubyte")
    x_test = load_idx_images(DATA_DIR / "t10k-images.idx3-ubyte")
    y_test = load_idx_labels(DATA_DIR / "t10k-labels.idx1-ubyte")

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    val_idx, train_idx = idx[:val_size], idx[val_size:]
    return {
        "train": (x[train_idx], y[train_idx]),
        "val": (x[val_idx], y[val_idx]),
        "test": (x_test, y_test),
    }


def accuracy(predictions, labels):
    return float(np.mean(predictions == labels))


# --------------------------------------------------------------------------
# Demons (skeleton; subdemons arrive in step 2)
# --------------------------------------------------------------------------
class DataDemons:
    """Level 1: store the image and pass it on. Here: flatten to 784."""

    def __call__(self, images):
        return images.reshape(len(images), -1)


class CognitiveDemons:
    """Level 3: one demon per class, each a weighted sum of subdemon outputs.

    All 10 demons are stored as one matrix `weights` of shape
    (n_subdemons, 10); column k is demon k's lambda vector. Selfridge calls
    this whole matrix the vector Lambda. Feature weighting = searching for
    the best Lambda.
    """

    def __init__(self, n_subdemons, n_classes=10, seed=0):
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0, 0.1, size=(n_subdemons, n_classes))

    def shrieks(self, subdemon_outputs):
        """(N, n_subdemons) -> (N, n_classes): how loud each demon shouts."""
        return subdemon_outputs @ self.weights


def _or(p, q):
    return p + q - p * q  # continuous OR (probabilistic sum)


# The ten non-trivial binary functions of Table 1, as continuous analogues
# (AND = product, NOT x = 1 - x). a and b are arrays of values in 0..1.
CONJ_FUNCS = [
    ("A.B",       lambda a, b: a * b),
    ("AvB",       lambda a, b: _or(a, b)),
    ("A.~B",      lambda a, b: a * (1 - b)),
    ("Av~B",      lambda a, b: _or(a, 1 - b)),
    ("~A.~B",     lambda a, b: (1 - a) * (1 - b)),
    ("~Av~B",     lambda a, b: _or(1 - a, 1 - b)),
    ("~A.B",      lambda a, b: (1 - a) * b),
    ("~AvB",      lambda a, b: _or(1 - a, b)),
    ("A.B v ~A.~B", lambda a, b: _or(a * b, (1 - a) * (1 - b))),
    ("A.~B v ~A.B", lambda a, b: _or(a * (1 - b), (1 - a) * b)),
]
MAX_CONJ_DEPTH = 3


def spec_depth(spec):
    """0 for a plain subdemon, 1 + deepest parent for a conjugate."""
    if spec[0] == "conj":
        return 1 + max(spec_depth(spec[2]), spec_depth(spec[3]))
    return 0


class SubdemonPool:
    """Level 2: computational demons (feature detectors).

    Each subdemon is a small immutable description (a "spec"), either

      plain:     (kind, ((r0,r1,c0,c1), ...))   1-3 rectangles, kinds:
        density  rectangle A:   mean ink in A (how much is there?)
        greater  A, B:          sigmoid of (mean A - mean B)    ["A > B"]
        equal    A, B:          bell curve of (mean A - mean B) ["A = B"]
        max      A, B, C:       share of A in a softmax over A,B,C
      conjugate: ("conj", fn_index, spec_a, spec_b)
                 one of the ten Table-1 functions applied to two other
                 subdemons' outputs (they may themselves be conjugates).

    Every output is a graded value in 0..1. Because a subdemon is just
    data, step 5 can drop, copy, mutate and combine them freely.
    """

    KINDS = ("density", "greater", "equal", "max")
    ARITY = {"density": 1, "greater": 2, "equal": 2, "max": 3}

    def __init__(self, n=300, seed=0, image_size=28, min_side=3, max_side=14,
                 sharpness=10.0, bell_width=0.1, kinds=None):
        self.rng = np.random.default_rng(seed)
        self.size = image_size
        self.min_side, self.max_side = min_side, max_side
        self.sharpness = sharpness      # steepness of "greater"/"max"
        self.bell_width = bell_width    # width of "equal"
        self.specs = []
        kinds = self.KINDS if kinds is None else tuple(kinds)
        for i in range(n):
            self.add_random(kinds[i % len(kinds)])

    @property
    def n(self):
        return len(self.specs)

    # ---- creation and mutation -------------------------------------------
    def _random_rect(self):
        h, w = self.rng.integers(self.min_side, self.max_side + 1, size=2)
        r0 = self.rng.integers(0, self.size - h + 1)
        c0 = self.rng.integers(0, self.size - w + 1)
        return (int(r0), int(r0 + h), int(c0), int(c0 + w))

    def random_spec(self, kind):
        return (kind, tuple(self._random_rect()
                            for _ in range(self.ARITY[kind])))

    def add_random(self, kind):
        self.specs.append(self.random_spec(kind))

    def _jitter_rect(self, rect, shift=3):
        """Move each edge by up to +-shift pixels (reject if too small)."""
        r0, r1, c0, c1 = (int(v + self.rng.integers(-shift, shift + 1))
                          for v in rect)
        r0, c0 = max(0, r0), max(0, c0)
        r1, c1 = min(self.size, r1), min(self.size, c1)
        if r1 - r0 < self.min_side or c1 - c0 < self.min_side:
            return rect
        return (r0, r1, c0, c1)

    def mutate(self, spec):
        """Mutated fission: a slightly altered copy of `spec`."""
        if spec[0] == "conj":
            _, fn, a, b = spec
            r = self.rng.random()
            if r < 0.3:
                return ("conj", int(self.rng.integers(len(CONJ_FUNCS))), a, b)
            if r < 0.65:
                return ("conj", fn, self.mutate(a), b)
            return ("conj", fn, a, self.mutate(b))
        kind, rects = spec
        return (kind, tuple(self._jitter_rect(r) for r in rects))

    def conjugate(self, spec_a, spec_b):
        """Conjugation: combine two subdemons with a random Table-1 fn."""
        fn = int(self.rng.integers(len(CONJ_FUNCS)))
        return ("conj", fn, spec_a, spec_b)

    # ---- evaluation --------------------------------------------------------
    @staticmethod
    def _rect_mean(s, rect):
        r0, r1, c0, c1 = rect
        total = s[:, r1, c1] - s[:, r0, c1] - s[:, r1, c0] + s[:, r0, c0]
        return total / ((r1 - r0) * (c1 - c0))

    def _eval(self, spec, s):
        """Output of one subdemon on a batch, given integral images `s`."""
        if spec[0] == "conj":
            _, fn, a, b = spec
            return CONJ_FUNCS[fn][1](self._eval(a, s), self._eval(b, s))
        kind, rects = spec
        m = [self._rect_mean(s, r) for r in rects]
        if kind == "density":
            return m[0]
        if kind == "greater":
            return 1 / (1 + np.exp(-self.sharpness * (m[0] - m[1])))
        if kind == "equal":
            return np.exp(-(((m[0] - m[1]) / self.bell_width) ** 2))
        e = [np.exp(self.sharpness * v) for v in m]  # max
        return e[0] / (e[0] + e[1] + e[2])

    def evaluate(self, flat_images, specs=None, chunk=5000):
        """(N, 784) -> (N, len(specs)); defaults to the whole pool.

        Integral image S[r,c] = sum of pixels above-left of (r,c), so any
        rectangle sum = S[r1,c1] - S[r0,c1] - S[r1,c0] + S[r0,c0].
        """
        specs = self.specs if specs is None else specs
        imgs = flat_images.reshape(-1, self.size, self.size)
        out = np.empty((len(imgs), len(specs)))
        for start in range(0, len(imgs), chunk):
            batch = imgs[start:start + chunk]
            s = np.zeros((len(batch), self.size + 1, self.size + 1),
                         dtype=np.float32)
            s[:, 1:, 1:] = batch.cumsum(axis=1).cumsum(axis=2)
            for j, spec in enumerate(specs):
                out[start:start + chunk, j] = self._eval(spec, s)
        return out

    def __call__(self, flat_images):
        return self.evaluate(flat_images)

    def describe(self, i):
        """Human-readable description of subdemon i (for tracing)."""
        def text(spec):
            if spec[0] == "conj":
                return (f"({text(spec[2])}) {CONJ_FUNCS[spec[1]][0]} "
                        f"({text(spec[3])})")
            return f"{spec[0]}{list(spec[1])}"
        return f"#{i} {text(self.specs[i])}"


class DecisionDemon:
    """Level 4: pick the demon with the loudest shriek."""

    def __call__(self, shrieks):
        return np.argmax(shrieks, axis=1)


class Pandemonium:
    def __init__(self, subdemons, seed=0):
        self.data_demons = DataDemons()
        self.subdemons = subdemons  # callable: (N, 784) -> (N, n_subdemons)
        self.cognitive = CognitiveDemons(n_subdemons=subdemons.n, seed=seed)
        self.decision = DecisionDemon()

    def shrieks(self, images):
        data = self.data_demons(images)
        return self.cognitive.shrieks(self.subdemons(data))

    def predict(self, images):
        return self.decision(self.shrieks(images))


# --------------------------------------------------------------------------
# Feature weighting by hill-climbing (paper, Figs. 4-6)
# --------------------------------------------------------------------------
def score_weights(features, labels, weights, margin_weight=0.0):
    """The 'score' of Selfridge. Returns (score, accuracy).

    accuracy = fraction of images the decision demon gets right.
    score    = accuracy + margin_weight * smooth margin term. The margin
    term is, per image, how much louder the correct demon shrieks than the
    loudest wrong one, divided by the spread of that image's shrieks (so
    just scaling all weights up gains nothing) and squashed with tanh. It
    changes even when no prediction flips, which gives the climber a
    gradient to follow where plain accuracy is flat.

    `features` are cached subdemon outputs (N, n_subdemons).
    """
    shrieks = features @ weights
    acc = accuracy(np.argmax(shrieks, axis=1), labels)
    if margin_weight == 0.0:
        return acc, acc
    rows = np.arange(len(labels))
    correct = shrieks[rows, labels]
    shrieks[rows, labels] = -np.inf
    margin = correct - shrieks.max(axis=1)
    spread = np.where(np.isfinite(shrieks), shrieks, np.nan)
    spread = np.nanstd(spread, axis=1) + 1e-9
    return acc + margin_weight * float(np.mean(np.tanh(margin / spread))), acc


def hill_climb(cognitive, features, labels, val_features=None, val_labels=None,
               n_restarts=50, restart_scale=0.5, steps=5000, step_size=0.05,
               frac=0.05, margin_weight=0.0, log_every=500, seed=0):
    """Search the weight matrix Lambda for a high score.

    Phase 1 (Fig. 4): try `n_restarts` random weight matrices, keep the
    best. Phase 2 (Fig. 5): from there take small random steps (add a small
    random vector to a random `frac` of the weights); keep a step if the
    score does not drop, otherwise retrace it. Returns a history list of
    (step, seconds, train_accuracy, val_accuracy).
    """
    rng = np.random.default_rng(seed)
    shape = cognitive.weights.shape

    if n_restarts > 0:
        best_w, best, best_acc = cognitive.weights, -np.inf, 0.0
        for _ in range(n_restarts):
            w = rng.normal(0, restart_scale, size=shape)
            sc, ac = score_weights(features, labels, w, margin_weight)
            if sc > best:
                best_w, best, best_acc = w, sc, ac
        w, cur, cur_acc = best_w.copy(), best, best_acc
    else:  # continue from the current weights (used after each generation)
        w = cognitive.weights.copy()
        cur, cur_acc = score_weights(features, labels, w, margin_weight)

    def report(step):
        v = (score_weights(val_features, val_labels, w)[1]
             if val_features is not None else float("nan"))
        history.append((step, time.perf_counter() - start, cur_acc, v))
        print(f"step {step:6d}  train {cur_acc:.4f}  val {v:.4f}")

    history, start = [], time.perf_counter()
    report(0)
    for step in range(1, steps + 1):
        mask = rng.random(shape) < frac
        trial = w + mask * rng.normal(0, step_size, size=shape)
        sc, ac = score_weights(features, labels, trial, margin_weight)
        if sc >= cur:          # keep (ties allowed: walk along plateaus)
            w, cur, cur_acc = trial, sc, ac
        if step % log_every == 0:
            report(step)
    cognitive.weights = w
    return history


# --------------------------------------------------------------------------
# Feature weighting by gradient descent (comparison; not in the paper)
# --------------------------------------------------------------------------
def softmax(shrieks):
    """Turn shrieks into probabilities (each row sums to 1)."""
    e = np.exp(shrieks - shrieks.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(features, labels, weights):
    """Smooth error: -log(probability given to the true digit), averaged."""
    p = softmax(features @ weights)
    return float(-np.mean(np.log(p[np.arange(len(labels)), labels] + 1e-12)))


def gradient_descent(cognitive, features, labels, val_features=None,
                     val_labels=None, epochs=20, batch_size=128, lr=0.01,
                     seed=0, log_every=5, verbose=True):
    """Find Lambda by following the slope of the cross-entropy error.

    Same demons and same weighted sum as before; only the search differs.
    For each mini-batch the gradient is
        features.T @ (probabilities - correct_answers) / batch_size
    and the weights move against it. Step sizes are adapted per weight
    (the "Adam" rule). One epoch = one pass over the training images.
    Returns a history list of (epoch, seconds, train_acc, val_acc).
    """
    rng = np.random.default_rng(seed)
    w = cognitive.weights.copy()
    m, v, t = np.zeros_like(w), np.zeros_like(w), 0
    history, start = [], time.perf_counter()
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(labels))
        # shrink the step size smoothly so the search settles at the bottom
        step = lr * 0.5 * (1 + np.cos(np.pi * (epoch - 1) / epochs))
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            f = features[idx]
            error = softmax(f @ w)
            error[np.arange(len(idx)), labels[idx]] -= 1
            grad = f.T @ error / len(idx)

            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad ** 2
            w -= step * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        if epoch % log_every == 0 or epoch == epochs:
            seconds = time.perf_counter() - start
            train_acc = score_weights(features, labels, w)[1]
            val_acc = (score_weights(val_features, val_labels, w)[1]
                       if val_features is not None else float("nan"))
            history.append((epoch, seconds, train_acc, val_acc))
            if verbose:
                print(f"epoch {epoch:4d}  train {train_acc:.4f}  "
                      f"val {val_acc:.4f}  ({seconds:.1f}s)")
    cognitive.weights = w
    return history


# --------------------------------------------------------------------------
# Subdemon selection (paper: "mutated fission" and "conjugation")
# --------------------------------------------------------------------------
def subdemon_worth(weights, features):
    """Worth of each subdemon = how much it can sway the decisions.

    Paper: W_i = sum_j |lambda_i^j|. I additionally multiply by the
    subdemon's output spread (std over images): the paper's raw weight sum
    ignores that some detectors only ever output a near-constant value,
    which can't influence a decision however big its weights are.
    """
    return np.abs(weights).sum(axis=1) * features.std(axis=0)


def evolve(pool, cognitive, x_sub, y_sub, x_val, y_val, generations=5,
           steps=8000, drop_frac=0.2, conj_frac=0.5, margin_weight=5.0,
           train_fn=None, score_fn=None, verbose=True):
    """Natural selection on the subdemons.

    Each generation: rank by worth, drop the worst `drop_frac`, refill with
    mutated copies (fission) and conjugates of survivors (parents picked
    in proportion to worth), give newcomers zero weight, then hill-climb
    again. The generation is kept only if the score did not get worse;
    otherwise it is rolled back.
    """
    if train_fn is None:  # default: continue hill-climbing
        def train_fn(cog, f, y):
            hill_climb(cog, f, y, n_restarts=0, steps=steps,
                       margin_weight=margin_weight, log_every=steps + 1)
    if score_fn is None:  # higher is better
        def score_fn(f, y, w):
            return score_weights(f, y, w, margin_weight)[0]
    f_sub, f_val = pool(x_sub), pool(x_val)
    rng = pool.rng
    for gen in range(1, generations + 1):
        before = score_fn(f_sub, y_sub, cognitive.weights)
        saved = (list(pool.specs), f_sub, f_val, cognitive.weights)

        worth = subdemon_worth(cognitive.weights, f_sub)
        n_drop = int(pool.n * drop_frac)
        order = np.argsort(worth)
        keep = np.sort(order[n_drop:])
        p = worth[keep] + 1e-12
        p = p / p.sum()

        new_specs, n_conj = [], 0
        for _ in range(n_drop):
            spec = None
            if rng.random() < conj_frac:
                a, b = rng.choice(keep, size=2, replace=False, p=p)
                spec = pool.conjugate(pool.specs[a], pool.specs[b])
                if spec_depth(spec) > MAX_CONJ_DEPTH:
                    spec = None
                else:
                    n_conj += 1
            if spec is None:
                spec = pool.mutate(pool.specs[rng.choice(keep, p=p)])
            new_specs.append(spec)

        pool.specs = [pool.specs[i] for i in keep] + new_specs
        f_sub = np.hstack([f_sub[:, keep], pool.evaluate(x_sub, new_specs)])
        f_val = np.hstack([f_val[:, keep], pool.evaluate(x_val, new_specs)])
        cognitive.weights = np.vstack(
            [cognitive.weights[keep], np.zeros((n_drop, cognitive.weights.shape[1]))])

        train_fn(cognitive, f_sub, y_sub)
        after = score_fn(f_sub, y_sub, cognitive.weights)
        acc = score_weights(f_sub, y_sub, cognitive.weights)[1]
        val_acc = score_weights(f_val, y_val, cognitive.weights)[1]
        kept = after >= before
        if verbose:
            print(f"gen {gen}: dropped {n_drop}, added {n_drop - n_conj} fission + "
              f"{n_conj} conjugate | score {before:.4f} -> {after:.4f} | "
              f"train acc {acc:.4f} val acc {val_acc:.4f} | "
              f"{'KEPT' if kept else 'rolled back'}")
        if not kept:
            pool.specs, f_sub, f_val, cognitive.weights = saved
    return f_sub, f_val


# --------------------------------------------------------------------------
# Saving / loading a trained pandemonium (so analysis needs no retraining)
# --------------------------------------------------------------------------
MODEL_PATH = Path(__file__).parent / "pandemonium_model.json"


def save_model(model, path=MODEL_PATH):
    with open(path, "w") as f:
        json.dump({"specs": model.subdemons.specs,
                   "sharpness": model.subdemons.sharpness,
                   "bell_width": model.subdemons.bell_width,
                   "weights": model.cognitive.weights.tolist()}, f)


def load_model(path=MODEL_PATH):
    with open(path) as f:
        saved = json.load(f)
    pool = SubdemonPool(n=0, sharpness=saved.get("sharpness", 10.0),
                        bell_width=saved.get("bell_width", 0.1))
    pool.specs = saved["specs"]  # JSON lists work the same as tuples here
    model = Pandemonium(pool)
    model.cognitive.weights = np.array(saved["weights"])
    return model


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------
if __name__ == "__main__":
    data = load_mnist()
    x_train, y_train = data["train"]
    x_val, y_val = data["val"]

    pool = SubdemonPool(n=300, seed=0)
    model = Pandemonium(pool)

    rng = np.random.default_rng(1)
    sub = rng.choice(len(x_train), 5000, replace=False)
    x_sub, y_sub = x_train[sub].reshape(5000, -1), y_train[sub]
    x_val_flat = x_val.reshape(len(x_val), -1)

    print("--- feature weighting (hill-climb) ---")
    f_sub, f_val = pool(x_sub), pool(x_val_flat)
    hill_climb(model.cognitive, f_sub, y_sub, f_val, y_val,
               steps=20_000, margin_weight=5.0, log_every=10_000)
    print(f"val accuracy after weighting: "
          f"{accuracy(model.predict(x_val), y_val):.4f}")

    print("--- subdemon selection ---")
    evolve(pool, model.cognitive, x_sub, y_sub, x_val_flat, y_val,
           generations=5, steps=8000)
    print(f"final val accuracy: {accuracy(model.predict(x_val), y_val):.4f}")
    n_conj = sum(sp[0] == "conj" for sp in pool.specs)
    print(f"{n_conj} of {pool.n} subdemons are conjugates")
    path = MODEL_PATH.with_name("pandemonium_hillclimb.json")
    save_model(model, path)
    print(f"saved to {path.name}")
