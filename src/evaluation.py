"""Evaluation: does a warning signal find the unreliable explanations?

Every applicant (row) has
  - a faithfulness score from faithfulness.py (higher = more faithful), and
  - one or more *warning signals*, oriented so that HIGHER = MORE SUSPICIOUS:
      disagreement between LIME and SHAP, low model confidence, distance to the
      training data, LIME seed noise, local nonlinearity.

The questions this module answers:
  RQ2  How well does each signal find the unfaithful explanations (AUROC), and
       does disagreement add anything beyond the other signals (delta AUROC,
       cross-fitted so a combined score is never scored on its own training data)?
  RQ3  When LIME and SHAP agree, are they right more often than when they
       disagree?
  Practice  If a bank reviews the X% most suspicious explanations, what share of
       the wrong ones does it catch (review curve)?

Uncertainty: the bootstrap resamples applicants *within each split* (stratified
by split), because with only 4 confirmatory splits a bootstrap over splits is
unreliable. Every function also works without splits (one group).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Labels and signals
# ---------------------------------------------------------------------------
def low_faithfulness_label(scores, quantile=0.25):
    """1 for the least faithful `quantile` share of explanations, else 0.

    NaN scores (correlation undefined, see faithfulness_score) get NaN, so they
    are dropped later rather than silently counted as faithful or unfaithful.
    Ties at the cut-off are all labelled 1, so the share can be slightly above
    `quantile`; report the realised share.
    """
    s = np.asarray(scores, dtype=float)
    out = np.full(s.shape, np.nan)
    ok = ~np.isnan(s)
    if ok.sum() == 0:
        return out
    cut = np.quantile(s[ok], quantile)
    out[ok] = (s[ok] <= cut).astype(float)
    return out


def confidence_signal(prob):
    """Low confidence as a warning signal: higher when p is closer to 0.5.

    Pass *calibrated* probabilities (e.g. an isotonic map fitted on a validation
    fold); the explainers still explain the raw model.
    """
    p = np.asarray(prob, dtype=float)
    return -np.abs(p - 0.5)


def _clean(*arrays):
    """Drop rows where any array is NaN; return the cleaned arrays."""
    arrays = [np.asarray(a, dtype=float) for a in arrays]
    mask = np.ones(len(arrays[0]), dtype=bool)
    for a in arrays:
        mask &= ~np.isnan(a) if a.ndim == 1 else ~np.isnan(a).any(axis=1)
    return [a[mask] for a in arrays], mask


# ---------------------------------------------------------------------------
# AUROC and bootstrap
# ---------------------------------------------------------------------------
def auroc(signal, label):
    """AUROC of a signal for finding label == 1 (NaN rows dropped).

    0.5 = no better than chance, 1.0 = finds every unfaithful explanation first.
    Returns NaN if only one class is present.
    """
    (s, y), _ = _clean(signal, label)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def _interval(values, alpha):
    """Percentile interval; NaN if no bootstrap sample was usable (e.g. too few
    unfaithful explanations), so the caller sees it instead of a crash."""
    if len(values) == 0:
        return float("nan"), float("nan")
    low, high = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def _boot_indices(groups, rng):
    """One bootstrap sample: resample rows with replacement within each group."""
    idx = []
    for g in np.unique(groups):
        rows = np.flatnonzero(groups == g)
        idx.append(rng.choice(rows, size=len(rows), replace=True))
    return np.concatenate(idx)


def bootstrap_auroc(signal, label, groups=None, n_boot=2000, seed=0, alpha=0.05):
    """AUROC with a percentile bootstrap CI, stratified by group (split).

    Returns dict(auroc, low, high, n).
    """
    (s, y), mask = _clean(signal, label)
    g = np.zeros(len(s)) if groups is None else np.asarray(groups)[mask]
    rng = np.random.default_rng(seed)
    point = auroc(s, y)
    boots = []
    for _ in range(n_boot):
        i = _boot_indices(g, rng)
        if len(np.unique(y[i])) == 2:
            boots.append(roc_auc_score(y[i], s[i]))
    low, high = _interval(boots, alpha)
    return {"auroc": point, "low": low, "high": high, "n": int(len(s)),
            "n_boot_used": len(boots)}


def paired_bootstrap_delta(signal_a, signal_b, label, groups=None, n_boot=2000, seed=0,
                           alpha=0.05):
    """AUROC(b) - AUROC(a) on the same applicants, with a paired bootstrap CI.

    `p_one_sided` is the bootstrap share of samples where b is NOT better than
    a (delta <= 0): small values mean b is reliably better.
    """
    (a, b, y), mask = _clean(signal_a, signal_b, label)
    g = np.zeros(len(y)) if groups is None else np.asarray(groups)[mask]
    rng = np.random.default_rng(seed)
    point = auroc(b, y) - auroc(a, y)
    deltas = []
    for _ in range(n_boot):
        i = _boot_indices(g, rng)
        if len(np.unique(y[i])) == 2:
            deltas.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    deltas = np.asarray(deltas)
    low, high = _interval(deltas, alpha)
    p = float(np.mean(deltas <= 0)) if len(deltas) else float("nan")
    return {"delta": float(point), "low": low, "high": high,
            "p_one_sided": p, "n": int(len(y)), "n_boot_used": len(deltas)}


# ---------------------------------------------------------------------------
# RQ2: does disagreement add anything beyond the baselines? (cross-fitted)
# ---------------------------------------------------------------------------
def cross_fitted_scores(features, label, n_folds=5, seed=0):
    """Out-of-fold scores from a logistic regression on `features`.

    Each row's score comes from a model fitted on the OTHER folds, so a combined
    signal is never evaluated on its own training data (no optimism).
    """
    (X, y), mask = _clean(features, label)
    out = np.full(len(mask), np.nan)
    scores = np.zeros(len(y))
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for train, test in folds.split(X, y):
        scaler = StandardScaler().fit(X[train])
        clf = LogisticRegression(max_iter=1000).fit(scaler.transform(X[train]), y[train])
        scores[test] = clf.predict_proba(scaler.transform(X[test]))[:, 1]
    out[mask] = scores
    return out


def added_value_of_disagreement(baselines, disagreement, label, groups=None, n_folds=5,
                                n_boot=2000, seed=0):
    """RQ2 primary test: delta AUROC of (baselines + disagreement) vs baselines alone.

    baselines: (n, k) array of baseline signals (confidence, distance, ...).
    Both combined scores are cross-fitted on the same folds, then compared with a
    paired bootstrap stratified by split.

    Limitation to report: the bootstrap resamples applicants but does not refit
    the combining model, so the interval ignores fitting noise and is slightly
    too narrow. With ~2000 applicants and a few signals this effect is small.
    """
    base = np.asarray(baselines, dtype=float)
    if base.ndim == 1:
        base = base[:, None]
    full = np.column_stack([base, np.asarray(disagreement, dtype=float)])
    s_base = cross_fitted_scores(base, label, n_folds, seed)
    s_full = cross_fitted_scores(full, label, n_folds, seed)
    return paired_bootstrap_delta(s_base, s_full, label, groups, n_boot, seed)


def holm(pvalues):
    """Holm-adjusted p-values (same order as given)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ---------------------------------------------------------------------------
# Practice: the human-review curve
# ---------------------------------------------------------------------------
def review_curve(signal, label, rates=(0.05, 0.10, 0.20, 0.30, 0.50)):
    """Share of unfaithful explanations caught when the top `rate` most
    suspicious applicants are sent to human review.

    A random choice catches `rate` of them on average; a useful signal catches more.

    Ties: disagreement is often discrete (a top-4 overlap is 0..4), so many rows
    share a value. Rows tied at the review cut-off are counted by their expected
    share (as if the tie were broken at random), never by row order, which
    would otherwise make a useless signal look useful.
    """
    (s, y), _ = _clean(signal, label)
    total = y.sum()
    out = {}
    for r in rates:
        k = int(np.ceil(r * len(s)))
        if total == 0 or k == 0:
            out[r] = float("nan") if total == 0 else 0.0
            continue
        cut = np.sort(s)[::-1][k - 1]           # value of the k-th most suspicious row
        above = s > cut
        tied = s == cut
        slots = k - above.sum()                 # review slots left for tied rows
        caught = y[above].sum() + slots * y[tied].mean()
        out[r] = float(caught / total)
    return out


# ---------------------------------------------------------------------------
# RQ3: is agreement reassuring?
# ---------------------------------------------------------------------------
def top_k_overlap(a, b, k=4):
    """Number of shared features among the top-k of two attribution vectors
    (by value, so pass contributions towards denial for applicant reasons)."""
    a, b = np.asarray(a), np.asarray(b)
    return len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k]))


def wrong_top_k(explanation, truth, k=4, min_missed=2):
    """True if the explanation's top-k misses at least `min_missed` of the true top-k."""
    return (k - top_k_overlap(explanation, truth, k)) >= min_missed


def agreement_reassurance(agree, wrong, groups=None, n_boot=2000, seed=0, alpha=0.05):
    """RQ3 primary comparison.

    agree: 1 if LIME and SHAP agree (e.g. top-4 overlap >= 3), else 0.
    wrong: 1 if the *deployed* explanation (SHAP, the primary target) is wrong
           against the realistic truth, else 0. Use the same explainer for every
           row, so agreeing and disagreeing rows are compared on the same thing.

    Returns the wrong-rate among agreeing and among disagreeing explanations and
    their difference (disagreeing minus agreeing) with a bootstrap CI.
    Agreement is reassuring only if the difference is clearly above 0.
    """
    (a, w), mask = _clean(agree, wrong)
    g = np.zeros(len(a)) if groups is None else np.asarray(groups)[mask]
    rng = np.random.default_rng(seed)

    def rates(i):
        ag, dis = w[i][a[i] == 1], w[i][a[i] == 0]
        if len(ag) == 0 or len(dis) == 0:
            return np.nan, np.nan
        return ag.mean(), dis.mean()

    r_ag, r_dis = rates(np.arange(len(a)))
    diffs = []
    for _ in range(n_boot):
        ra, rd = rates(_boot_indices(g, rng))
        if not np.isnan(ra):
            diffs.append(rd - ra)
    low, high = _interval(diffs, alpha)
    return {"wrong_if_agree": float(r_ag), "wrong_if_disagree": float(r_dis),
            "difference": float(r_dis - r_ag), "low": float(low), "high": float(high),
            "n_agree": int((a == 1).sum()), "n_disagree": int((a == 0).sum())}
