"""Task accuracy of Fold on one domain.   python evaluate.py --domain drive

choice:       the head picks an option (eq. 9), accuracy = share of items whose chosen option is the gold one.
verification: every item has K+1 writer answers (greedy first, then samples) with their correctness; Fold keeps the
              greedy answer unless P(correct) < tau, then takes the next sample (eq. 8, regeneration). tau and the
              combination are fitted on the validation split, accuracy is reported on the full test split."""
import argparse
import numpy as np
from datasets import load_dataset

from fold import Fold
from fold.combine import Verifier, choose, fit_tau, regenerate

DATA, MODELS = "ahmedheakl/fold-data", "ahmedheakl/fold"


def scores(fold, rows):
    return [fold.decide(r["state"], r["question"], r["options"], r["images"]).cpu().numpy() for r in rows]


def choice(fold, val, test, betas=(0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 100)):
    """eq. 9 with the specialist's option scores s(o) (indicator of its answer or its log-probabilities); beta on validation."""
    acc = lambda u, rows, b: np.mean([choose(x, r["writer_scores"], b) == r["label"] for x, r in zip(u, rows)])
    uv, ut = scores(fold, val), scores(fold, test)
    beta = max(betas, key=lambda b: acc(uv, val, b))
    return acc(ut, test, 0.0), acc(ut, test, beta)


def verification(fold, val, test, k_max=4):
    def table(rows):  # rows hold one candidate each, grouped by item in candidate order
        z = [x[1] - x[0] for x in scores(fold, rows)]
        items = {}
        for r, zi in zip(rows, z):
            items.setdefault(r["item"], []).append((zi, r["writer_mean_prob"], r["label"]))
        return [np.array(v) for v in items.values()]
    V, T = table(val), table(test)
    ver = Verifier().fit(np.concatenate([v[:, 0] for v in V]), np.concatenate([v[:, 1] for v in V]),
                         np.concatenate([v[:, 2] for v in V]))
    conf = lambda items: [ver(v[:, 0], v[:, 1]) for v in items]
    tau = fit_tau(conf(V), [v[:, 2] for v in V], k_max)
    greedy = np.mean([v[0, 2] for v in T])
    fold_acc = np.mean([v[regenerate(c, tau, k_max), 2] for v, c in zip(T, conf(T))])
    return greedy, fold_acc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True)
    p.add_argument("--k", type=int, default=4)
    a = p.parse_args()
    fold = Fold(MODELS, a.domain)
    val, test = (load_dataset(DATA, a.domain, split=s) for s in ("validation", "test"))
    if fold.cfg["kind"] == "choice":
        head, full = choice(fold, val, test)
        print(f"{a.domain} head {100 * head:.1f} full {100 * full:.1f}")
    else:
        greedy, acc = verification(fold, val, test, a.k)
        print(f"{a.domain} specialist {100 * greedy:.1f} fold {100 * acc:.1f}")
