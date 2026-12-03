"""
Train the best configuration found by experiments.py, save it, and score it
on the test set.

    python final_model.py                # train, save, score
    python final_model.py --score-only   # just score the saved model

Scores are printed and also written to results/final_model_scores.txt.

The settings were chosen on the validation set only. The test score is the
final, reported number: do not tune anything in response to it.
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import Pandemonium as P

SEED = 0  # fixed in advance, not picked for its score
SETTINGS = dict(n=2000, kinds=["greater", "equal", "max"], sharpness=20.0,
                bell_width=0.2, max_side=10)
LEARNING_RATE = 0.05
EPOCHS = 20
GENERATIONS, DROP_FRAC = 5, 0.4
RESULTS = Path(__file__).parent / "results" / "final_model_scores.txt"


def train(cognitive, features, labels, epochs=EPOCHS):
    P.gradient_descent(cognitive, features, labels, epochs=epochs,
                       lr=LEARNING_RATE, seed=SEED, verbose=False)


def train_and_save(x, y, x_val, y_val):
    pool = P.SubdemonPool(seed=SEED, **SETTINGS)
    cognitive = P.CognitiveDemons(pool.n, seed=SEED)
    train(cognitive, pool(x), y)
    P.evolve(pool, cognitive, x, y, x_val, y_val, generations=GENERATIONS,
             drop_frac=DROP_FRAC,
             train_fn=lambda c, f, t: train(c, f, t, 10),
             score_fn=lambda f, t, w: -P.cross_entropy(f, t, w))

    model = P.Pandemonium(pool)
    model.cognitive = P.CognitiveDemons(pool.n, seed=SEED)
    train(model.cognitive, pool(x), y)
    P.save_model(model)


def score_and_record(sets):
    """Score the model as reloaded from disk, so the saved file is what is
    verified; print the scores and write them to RESULTS."""
    model = P.load_model()
    saved_at = datetime.fromtimestamp(P.MODEL_PATH.stat().st_mtime)
    lines = [f"Final pandemonium model (saved {saved_at:%Y-%m-%d %H:%M})",
             f"{model.subdemons.n} subdemons, settings {SETTINGS}",
             f"gradient descent lr {LEARNING_RATE}, {EPOCHS} epochs; "
             f"{GENERATIONS} generations dropping {DROP_FRAC:.0%}; seed {SEED}",
             ""]
    for name, (images, labels) in sets:
        predictions = model.predict(images)
        wrong = int(np.sum(predictions != labels))
        lines.append(f"{name:5s} accuracy {P.accuracy(predictions, labels):.4f}"
                     f"  ({wrong} of {len(labels)} wrong)")
    report = "\n".join(lines) + "\n"
    print(report, end="")
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(report)
    print(f"written to results/{RESULTS.name}")


if __name__ == "__main__":
    data = P.load_mnist()
    flat = {k: (x.reshape(len(x), -1), y) for k, (x, y) in data.items()}
    if "--score-only" not in sys.argv:
        train_and_save(*flat["train"], *flat["val"])
    score_and_record(flat.items())
