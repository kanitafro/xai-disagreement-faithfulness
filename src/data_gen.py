"""
Synthetic data generator grounded in OpenXAI's SynthGauss.

Feature generation: official OpenXAI generate_gaussians class
(Agarwal et al., NeurIPS 2022). Covariance is overridden to a controlled
correlation matrix rho.

Label generation: project-specific additive and pairwise-interaction rules.
"""

import numpy as np
from openxai_dgp_synthetic import generate_gaussians

def make_covariance(d: int, rho: float) -> np.ndarray:
    """Equicorrelated covariance matrix with off-diagonal rho."""
    cov = np.full((d, d), rho, dtype=float)
    np.fill_diagonal(cov, 1.0)
    return cov


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _threshold_for_balanced_labels(probs, size=1000):
    """Find threshold giving ~50/50 split, mirroring SynthGauss behaviour."""
    thresholds = np.linspace(0.0, 1.0, size)
    best_t, best_diff = 0.5, np.inf
    for t in thresholds:
        y = (probs > t).astype(int)
        diff = abs(0.5 - y.mean())
        if diff < best_diff:
            best_t, best_diff = t, diff
    return best_t


def generate_synthetic_dataset(
    rho: float,
    interaction_type: str = "additive",
    seed: int = 0,
    n_samples_per_cluster: int = 500,
    d: int = 8,
    gamma: float = 0.5,
    interaction_pairs=None,
):
    """
    Returns dict with keys: X_train, y_train, X_test, y_test, and meta.

    interaction_type: "additive" or "pairwise"
    """
    if interaction_type not in {"additive", "pairwise"}:
        raise ValueError("interaction_type must be 'additive' or 'pairwise'")

    cov = make_covariance(d, rho)

    # Official SynthGauss feature generation.
    # n_clusters=1 and distance_to_center=0 give a single Gaussian with
    # covariance cov, which is exactly the controlled-correlation regime.
    gen = generate_gaussians(
        n_samples=n_samples_per_cluster,
        dimensions=d,
        n_clusters=1,
        distance_to_center=0.0,
        test_size=0.25,
        upper_weight=1.0,
        lower_weight=-1.0,
        seed=seed,
        correlation_matrix=cov,
        sparsity=0.5,
    )
    var_dict, _, _ = gen.dgp_vars()

    X = var_dict["data"]
    w_eff = var_dict["masked_weights"]  # shape (n, d), cluster-masked weights

    # Compute logits with the requested interaction structure.
    logits = X @ w_eff[0]  # additive base

    if interaction_type == "pairwise":
        if interaction_pairs is None:
            interaction_pairs = [(0, 1), (2, 3)]
        for i, j in interaction_pairs:
            logits = logits + gamma * X[:, i] * X[:, j]

    probs = _sigmoid(logits)
    threshold = _threshold_for_balanced_labels(probs)
    y = (probs > threshold).astype(int)

    # Use SynthGauss's train/test split indices by re-running the split logic.
    n_total = X.shape[0]
    n_test = int(n_total * 0.25)
    rng = np.random.RandomState(seed)
    test_idx = rng.choice(n_total, n_test, replace=False)
    train_mask = np.ones(n_total, dtype=bool)
    train_mask[test_idx] = False

    return {
        "X_train": X[train_mask],
        "y_train": y[train_mask],
        "X_test": X[test_idx],
        "y_test": y[test_idx],
        "meta": {
            "rho": rho,
            "interaction_type": interaction_type,
            "d": d,
            "gamma": gamma if interaction_type == "pairwise" else None,
            "interaction_pairs": interaction_pairs if interaction_type == "pairwise" else None,
            "seed": seed,
            "threshold": threshold,
        },
    }