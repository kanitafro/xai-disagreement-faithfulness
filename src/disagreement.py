"""Per-applicant disagreement between two explanations.

Every measure is oriented so that HIGHER = MORE DISAGREEMENT, ready to use as a
warning signal in evaluation.py.

  - topk_disagreement : how many of the top-k reasons differ (0..k).
                         With by="denial", reasons are the k largest POSITIVE
                         contributions towards the Bad outcome, i.e. what a
                         denied applicant would be told (Regulation B: up to 4).
  - rank_disagreement : 1 - Spearman correlation of the two attribution vectors.
  - sign_flips        : share of the union of both top-k lists where the two
                         explanations disagree on the direction of the effect.
  - seed_noise        : disagreement between two LIME runs with different seeds
                         (a baseline signal: LIME disagreeing with itself).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def top_k(attr, k=4, by="abs"):
    """Indices of the top-k features.

    by="abs": largest |contribution| (overall importance).
    by="denial": largest positive contributions towards Bad (reasons for a denial);
        fewer than k are returned if fewer than k features push towards Bad.
    """
    attr = np.asarray(attr, dtype=float)
    if by == "abs":
        return list(np.argsort(-np.abs(attr), kind="stable")[:k])
    if by == "denial":
        order = np.argsort(-attr, kind="stable")
        return [j for j in order[:k] if attr[j] > 0]
    raise ValueError("by must be 'abs' or 'denial'")


def topk_disagreement(a, b, k=4, by="abs"):
    """Number of top-k reasons that differ between two explanations (0 = same).

    With by="denial" an applicant can have fewer than k reasons (fewer features
    push towards Bad), so the count is taken against the longer of the two
    reason lists, not against k: identical explanations always give 0.
    """
    ta, tb = top_k(a, k, by), top_k(b, k, by)
    return max(len(ta), len(tb)) - len(set(ta) & set(tb))


def rank_disagreement(a, b):
    """1 - Spearman rank correlation (0 = same ranking, 2 = reversed).
    NaN if either vector is constant."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(1.0 - spearmanr(a, b)[0])


def sign_flips(a, b, k=4):
    """Share of the union of both top-k (by |value|) where the signs differ."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    union = sorted(set(top_k(a, k)) | set(top_k(b, k)))
    return float(np.mean(np.sign(a[union]) != np.sign(b[union])))


def disagreement_table(A, B, k=4):
    """All measures for every row of two (n, d) attribution arrays.

    Returns a dict of (n,) arrays, keys: topk_abs, topk_denial, rank, sign.
    """
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    if A.shape != B.shape:
        raise ValueError("A and B must have the same shape")
    return {
        "topk_abs": np.array([topk_disagreement(a, b, k, "abs") for a, b in zip(A, B)], float),
        "topk_denial": np.array([topk_disagreement(a, b, k, "denial") for a, b in zip(A, B)],
                                float),
        "rank": np.array([rank_disagreement(a, b) for a, b in zip(A, B)]),
        "sign": np.array([sign_flips(a, b, k) for a, b in zip(A, B)]),
    }


def seed_noise(lime_run_1, lime_run_2):
    """LIME seed noise per row: rank disagreement between two LIME runs that
    differ only in their random seed."""
    return np.array([rank_disagreement(a, b) for a, b in
                     zip(np.asarray(lime_run_1, float), np.asarray(lime_run_2, float))])


def distance_to_training(X_train, X_explain, k=10):
    """Mean distance to the k nearest training rows (standardised features):
    the 'unusual applicant' baseline signal."""
    from sklearn.neighbors import NearestNeighbors

    X_train = np.asarray(X_train, dtype=float)
    mu, sd = X_train.mean(0), X_train.std(0)
    sd[sd == 0] = 1.0
    nn = NearestNeighbors(n_neighbors=k).fit((X_train - mu) / sd)
    dist, _ = nn.kneighbors((np.asarray(X_explain, dtype=float) - mu) / sd)
    return dist.mean(axis=1)
