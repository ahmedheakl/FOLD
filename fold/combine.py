"""Merge the LM head with the decision head. All weights are fitted on validation data."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def choose(u, m, beta):
    """Multiple choice. The option with the largest u(o) + beta m(o)."""
    return int(np.argmax(u + beta * np.asarray(m)))


def select(z, logp, share, b1, b2):
    """Candidate selection. The candidate with the largest z + b1 log l_mean + b2 log rho."""
    return int(np.argmax(z + b1 * np.asarray(logp) + b2 * np.log(share)))


class Confidence:
    """Looped verification. c(y) = sigmoid(g0 + g1 z(y) + g2 logit l(y))."""

    def __init__(self, z, l, correct):
        self.fit = make_pipeline(StandardScaler(), LogisticRegression()).fit(self.features(z, l), correct)

    def __call__(self, z, l):
        return self.fit.predict_proba(self.features(z, l))[:, 1]

    @staticmethod
    def features(z, l):
        l = np.clip(l, 1e-6, 1 - 1e-6)
        return np.c_[z, np.log(l / (1 - l))]


def regenerate(c, kappa):
    """Index of the first answer whose confidence reaches kappa, otherwise of the most confident answer."""
    ok = np.flatnonzero(np.asarray(c) >= kappa)
    return int(ok[0]) if len(ok) else int(np.argmax(c))


def fit_threshold(c, correct):
    """The kappa with the highest accuracy after regeneration. c and correct hold one array per item."""
    grid = np.unique(np.quantile([x[0] for x in c], np.linspace(0, 1, 101)))
    return max(grid, key=lambda k: np.mean([y[regenerate(x, k)] for x, y in zip(c, correct)]))
