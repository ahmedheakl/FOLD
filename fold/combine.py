"""Final answers from the two heads: eqs. (8)-(10) of the paper and regeneration of low-confidence answers."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def writer_signals(token_logprobs, p_yes=None):
    lp = np.asarray(token_logprobs, dtype=float)
    return {"mean": float(np.exp(lp.mean())), "min": float(np.exp(lp.min())), "yes": p_yes}


class Verifier:
    """P(y is correct) = sigmoid(a z + b logit l + c), fitted on validation items (eq. 8)."""

    def __init__(self, signal="mean"):
        self.signal, self.lr = signal, make_pipeline(StandardScaler(), LogisticRegression(C=1.0))

    def features(self, z, l):
        return np.c_[z, logit(np.asarray(l, dtype=float))]

    def fit(self, z, l, correct):
        self.lr.fit(self.features(z, l), correct)
        return self

    def __call__(self, z, l):
        return self.lr.predict_proba(self.features(z, l))[:, 1]


def choose(u, s, beta):
    """argmax_o u(o) + beta s(o) (eq. 9); u, s are [n] arrays."""
    return int(np.argmax(np.asarray(u) + beta * np.asarray(s)))


def select(z, mean_logprob, votes, b1, b2):
    """Among N candidates: argmax_i z_i + b1 log l_mean_i + b2 log v_i (eq. 10)."""
    return int(np.argmax(np.asarray(z) + b1 * np.asarray(mean_logprob) + b2 * np.log(votes)))


def regenerate(confidence, tau, k_max):
    """Index of the returned candidate: the first of y0, y1, ..., yK with confidence >= tau, else the most confident."""
    c = np.asarray(confidence[:k_max + 1])
    hit = np.flatnonzero(c >= tau)
    return int(hit[0]) if len(hit) else int(np.argmax(c))


def fit_tau(confidence, correct, k_max):
    """tau maximising validation accuracy of `regenerate`; confidence and correct are [items, K+1]."""
    grid = np.unique(np.quantile(np.asarray(confidence)[:, 0], np.linspace(0, 1, 101)))
    acc = [np.mean([cor[regenerate(c, t, k_max)] for c, cor in zip(confidence, correct)]) for t in grid]
    return float(grid[int(np.argmax(acc))])
