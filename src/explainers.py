"""LIME and SHAP wrappers, plus the EBM ground truth.

All functions return an (n, d) array of per-feature contributions for the rows
of X_explain, in the column order of the data, on the SAME output scale:
  - probability of Bad for LIME, interventional TreeSHAP and PermutationSHAP;
  - log-odds for the EBM truth, SHAP on the EBM, and the path-dependent TreeSHAP
    pair (shap supports probability output only for interventional TreeSHAP).

Settings (agreed in WEEK1.md and the plan):
  - LIME: discretize_continuous=False, 2000 samples, library defaults otherwise
    (sample_around_instance=False, default kernel width), fixed seed per run.
    Slopes are turned into contributions: coef_j * (x_j - mean_j) / scale_j.
  - SHAP: the same background rows (100 training rows) for every explainer.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# LIME
# ---------------------------------------------------------------------------
def lime_contributions(f, X_train, X_explain, seed=0, num_samples=2000,
                       sample_around_instance=False, kernel_width=None, return_scores=False):
    """LIME contributions for every row of X_explain.

    f: maps an (m, d) array to an (m,) array (e.g. models.proba_fn(model)).
    return_scores=True also returns LIME's surrogate R^2 per row (the local
    nonlinearity baseline) from the same runs, so LIME is not run twice.
    """
    from lime.lime_tabular import LimeTabularExplainer

    X_train = np.asarray(X_train, dtype=float)
    X_explain = np.asarray(X_explain, dtype=float)
    d = X_train.shape[1]
    explainer = LimeTabularExplainer(
        X_train, mode="regression", discretize_continuous=False,
        sample_around_instance=sample_around_instance, kernel_width=kernel_width,
        feature_selection="none", random_state=seed)
    mean, scale = explainer.scaler.mean_, explainer.scaler.scale_
    out = np.zeros_like(X_explain)
    scores = np.zeros(len(X_explain))
    for i, x in enumerate(X_explain):
        exp = explainer.explain_instance(x, f, num_features=d, num_samples=num_samples)
        coef = np.zeros(d)
        for j, w in exp.as_map()[1]:
            coef[j] = w
        out[i] = coef * (x - mean) / scale
        scores[i] = exp.score
    return (out, scores) if return_scores else out


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------
def background_rows(X_train, n=100, seed=0):
    """The shared background: the same n training rows for every SHAP explainer."""
    X_train = np.asarray(X_train, dtype=float)
    rng = np.random.default_rng(seed)
    return X_train[rng.choice(len(X_train), size=min(n, len(X_train)), replace=False)]


def shap_tree(model, background, X_explain, perturbation="interventional"):
    """TreeSHAP for the GBT.

    perturbation="interventional": probability output, with the shared background.
    perturbation="tree_path_dependent": log-odds output, no background (uses the
        trees' own cover); compare it with shap_tree_interventional_logodds.
    """
    import shap

    X_explain = np.asarray(X_explain, dtype=float)
    if perturbation == "interventional":
        ex = shap.TreeExplainer(model, data=np.asarray(background, dtype=float),
                                feature_perturbation="interventional",
                                model_output="probability")
    elif perturbation == "tree_path_dependent":
        ex = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent",
                                model_output="raw")
    else:
        raise ValueError("perturbation must be 'interventional' or 'tree_path_dependent'")
    return np.asarray(ex.shap_values(X_explain))


def shap_tree_interventional_logodds(model, background, X_explain):
    """Interventional TreeSHAP on the log-odds scale: the partner of the
    path-dependent variant in the second explainer pair."""
    import shap

    ex = shap.TreeExplainer(model, data=np.asarray(background, dtype=float),
                            feature_perturbation="interventional", model_output="raw")
    return np.asarray(ex.shap_values(np.asarray(X_explain, dtype=float)))


def shap_permutation(f, background, X_explain, max_evals=3000, seed=0):
    """Model-agnostic SHAP (PermutationExplainer) on any output f.

    Used for LR (probability) and the EBM (log-odds). For an additive model it is
    exact with any permutation, so on the EBM it should match ebm_contributions.
    """
    import shap

    X_explain = np.asarray(X_explain, dtype=float)
    d = X_explain.shape[1]
    masker = shap.maskers.Independent(np.asarray(background, dtype=float),
                                      max_samples=len(background))
    ex = shap.PermutationExplainer(f, masker, seed=seed)
    return np.asarray(ex(X_explain, max_evals=max(max_evals, 2 * d + 1), silent=True).values)


# ---------------------------------------------------------------------------
# Ground truth: EBM
# ---------------------------------------------------------------------------
def ebm_contributions(ebm, X_explain, background):
    """Exact per-feature contributions of an EBM with interactions=0, on the
    log-odds scale, centred on the shared background:

        truth_j(x) = g_j(x_j) - mean over background rows of g_j

    This equals interventional SHAP of the EBM by construction, so it scores
    LIME's error and SHAP's estimation error (not SHAP's definition).
    """
    terms = getattr(ebm, "term_features_", None)
    if terms is None or any(len(t) != 1 for t in terms):
        raise ValueError("ebm_contributions needs an EBM fitted with interactions=0")
    order = [t[0] for t in terms]
    X_explain = np.asarray(X_explain, dtype=float)
    g = np.asarray(ebm.eval_terms(X_explain))
    g_bg = np.asarray(ebm.eval_terms(np.asarray(background, dtype=float))).mean(axis=0)
    out = np.zeros((len(X_explain), X_explain.shape[1]))
    out[:, order] = g - g_bg
    return out
