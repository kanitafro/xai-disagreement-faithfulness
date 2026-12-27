"""Faithfulness measures for per-instance feature attributions.

An explanation is *faithful* if removing a feature changes the model's
prediction about as much as the explanation says. For one instance x we:

1. "remove" each feature j in turn and measure the real change in the model
   output:  effect_j = f(x) - E[ f(x with x_j replaced) ]
2. score the explanation by the correlation between its attributions and these
   real effects (higher = more faithful).

The only difference between the measures below is HOW feature j is replaced:

- marginal   : with values of feature j from other rows, ignoring the other
               features (the simple measure from our pilot). With correlated
               features this creates unrealistic rows ("off-manifold").
- gaussian   : with values drawn from the exact conditional distribution
               p(x_j | x_rest). Only possible when the data are Gaussian with a
               known mean and covariance, i.e. our synthetic data.
- knn        : with values of feature j taken from the k rows that are most
               similar on the other features. An approximation of the
               conditional distribution that also works on real data (HELOC).

`f` is any function that maps an (n, d) array to an (n,) array, e.g.
`lambda X: model.predict_proba(X)[:, 1]`. Attributions must explain the same
output as `f` (the same scale: probability OR log-odds).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------------------
# Effects of removing each feature (one instance)
# ---------------------------------------------------------------------------
def _effects_from_replacements(f, x, replacements):
    """replacements[j] is an (m, ) array of values to put into feature j."""
    d = len(x)
    rows, owner = [], []
    for j in range(d):
        block = np.tile(x, (len(replacements[j]), 1))
        block[:, j] = replacements[j]
        rows.append(block)
        owner.append(np.full(len(block), j))
    X_all = np.vstack(rows)
    owner = np.concatenate(owner)
    preds = np.asarray(f(X_all), dtype=float)
    fx = float(np.asarray(f(x[None, :]), dtype=float)[0])
    return np.array([fx - preds[owner == j].mean() for j in range(d)])


def marginal_effects(f, x, background, n_samples=50, rng=None):
    """Replace feature j with values of feature j from random background rows.

    With n_samples=None the column mean is used instead (exactly the pilot's
    "replace with the average" measure).
    """
    background = np.asarray(background, dtype=float)
    x = np.asarray(x, dtype=float)
    if n_samples is None:
        reps = [np.array([background[:, j].mean()]) for j in range(len(x))]
    else:
        rng = np.random.default_rng(rng)
        idx = rng.integers(0, len(background), size=n_samples)
        reps = [background[idx, j] for j in range(len(x))]
    return _effects_from_replacements(f, x, reps)


def gaussian_conditional_effects(f, x, mean, cov, n_samples=50, rng=None):
    """Replace feature j with draws from the exact Gaussian p(x_j | x_rest).

    For x ~ N(mean, cov):
        E[x_j | x_rest]   = mean_j + S_jr S_rr^-1 (x_rest - mean_rest)
        Var[x_j | x_rest] = S_jj  - S_jr S_rr^-1 S_rj
    """
    rng = np.random.default_rng(rng)
    x = np.asarray(x, dtype=float)
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    d = len(x)
    reps = []
    for j in range(d):
        rest = [i for i in range(d) if i != j]
        S_jr = cov[j, rest]
        S_rr_inv = np.linalg.inv(cov[np.ix_(rest, rest)])
        w = S_jr @ S_rr_inv
        mu = mean[j] + w @ (x[rest] - mean[rest])
        var = max(cov[j, j] - w @ S_jr, 0.0)
        reps.append(rng.normal(mu, np.sqrt(var), size=n_samples))
    return _effects_from_replacements(f, x, reps)


class KNNConditionalSampler:
    """Approximate p(x_j | x_rest) with the k most similar reference rows.

    Fit once on reference data (e.g. the training set), then call `effects`
    for every instance. Features are standardised before measuring distance.
    """

    def __init__(self, X_ref, k=30):
        self.X_ref = np.asarray(X_ref, dtype=float)
        self.k = min(k, len(self.X_ref))
        self.mu = self.X_ref.mean(0)
        self.sd = self.X_ref.std(0)
        self.sd[self.sd == 0] = 1.0
        Z = (self.X_ref - self.mu) / self.sd
        d = Z.shape[1]
        self._nn = []
        for j in range(d):
            rest = [i for i in range(d) if i != j]
            self._nn.append((rest, NearestNeighbors(n_neighbors=self.k).fit(Z[:, rest])))

    def effects(self, f, x, n_samples=50, rng=None):
        rng = np.random.default_rng(rng)
        x = np.asarray(x, dtype=float)
        z = (x - self.mu) / self.sd
        reps = []
        for j, (rest, nn) in enumerate(self._nn):
            _, idx = nn.kneighbors(z[rest][None, :])
            pick = rng.choice(idx[0], size=n_samples, replace=True)
            reps.append(self.X_ref[pick, j])
        return _effects_from_replacements(f, x, reps)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def faithfulness_score(attributions, effects, method="pearson"):
    """Correlation between an explanation and the real effects.

    Returns NaN when either vector is constant (correlation undefined);
    the evaluation step should count and drop these, not silently set them to 0.
    """
    a = np.asarray(attributions, dtype=float)
    e = np.asarray(effects, dtype=float)
    if np.std(a) < 1e-12 or np.std(e) < 1e-12:
        return float("nan")
    if method == "pearson":
        return float(pearsonr(a, e)[0])
    if method == "spearman":
        return float(spearmanr(a, e)[0])
    raise ValueError("method must be 'pearson' or 'spearman'")


def faithfulness_for_dataset(f, X_explain, attributions, measure, *, method="pearson",
                             n_samples=50, seed=0, background=None, mean=None, cov=None,
                             knn_sampler=None):
    """Faithfulness score for every row of X_explain.

    measure: "marginal" (needs background), "gaussian" (needs mean, cov)
             or "knn" (needs a fitted KNNConditionalSampler).
    Returns (scores, effects) with shapes (n,) and (n, d).
    """
    X_explain = np.asarray(X_explain, dtype=float)
    attributions = np.asarray(attributions, dtype=float)
    if attributions.shape != X_explain.shape:
        raise ValueError("attributions must have the same shape as X_explain")
    rng = np.random.default_rng(seed)
    effects = np.zeros_like(X_explain)
    for i, x in enumerate(X_explain):
        r = rng.integers(2**31)
        if measure == "marginal":
            effects[i] = marginal_effects(f, x, background, n_samples, r)
        elif measure == "gaussian":
            effects[i] = gaussian_conditional_effects(f, x, mean, cov, n_samples, r)
        elif measure == "knn":
            effects[i] = knn_sampler.effects(f, x, n_samples, r)
        else:
            raise ValueError("measure must be 'marginal', 'gaussian' or 'knn'")
    scores = np.array([faithfulness_score(a, e, method) for a, e in zip(attributions, effects)])
    return scores, effects
