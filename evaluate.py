"""Task accuracy of Fold.

python evaluate.py runs/safety data/safety/val.jsonl data/safety/test.jsonl
"""
import sys
from collections import defaultdict

import numpy as np

from fold import Fold
from fold.combine import Confidence, choose, fit_threshold, regenerate
from train import load_rows

BETAS = (0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 100)


def decide(fold, rows, size=16):
    return [u.cpu().numpy() for i in range(0, len(rows), size) for u in fold.decide_batch(rows[i:i + size])]


def choice(fold, val, test):
    """Rows with the LM-head signal m(o) of every option. Without m, the decision head decides alone."""
    def accuracy(u, rows, beta):
        return np.mean([choose(x, r.get("m", 0), beta) == r["label"] for x, r in zip(u, rows)])
    u = decide(fold, val)
    beta = max(BETAS, key=lambda b: accuracy(u, val, b))
    return accuracy(decide(fold, test), test, beta)


def verification(fold, val, test):
    """One row per answer with its item id and its LM-head confidence l. The greedy answer of an item comes first."""
    def signals(rows):
        z = np.array([u[1] - u[0] for u in decide(fold, rows)])
        return z, np.array([r["l"] for r in rows]), np.array([r["label"] for r in rows])

    def by_item(rows, *arrays):
        items = defaultdict(list)
        for i, r in enumerate(rows):
            items[r["item"]].append(i)
        return [[a[i] for i in items.values()] for a in arrays]

    z, l, y = signals(val)
    confidence = Confidence(z, l, y)
    kappa = fit_threshold(*by_item(val, confidence(z, l), y))
    z, l, y = signals(test)
    return np.mean([a[regenerate(c, kappa)] for c, a in zip(*by_item(test, confidence(z, l), y))])


if __name__ == "__main__":
    path, val, test = sys.argv[1:]
    val, test = load_rows(val), load_rows(test)
    evaluate = verification if "item" in test[0] else choice
    print(f"task accuracy {100 * evaluate(Fold(path), val, test):.1f}")
