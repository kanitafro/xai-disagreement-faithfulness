"""The three models and the calibration map for the confidence baseline.

  - LR : logistic regression on standardised features (linear baseline).
  - GBT: scikit-learn GradientBoostingClassifier (supported by shap's TreeExplainer,
         both interventional and path-dependent).
  - EBM: ExplainableBoostingClassifier with interactions=0, so the model is a
         sum of one curve per feature on the logit scale. Its exact per-feature
         contributions are the ground truth (see explainers.ebm_contributions).

Every model exposes predict_proba; `proba_fn(model)` returns f(X) = P(Bad | X),
the output that LIME, SHAP and the faithfulness measure all explain.

Hyperparameters are fixed defaults here; tune them by cross-validation on the
exploration split (split 1) before any explanation run, then freeze them in the
pre-registration.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEFAULTS = {
    "lr": {"C": 1.0, "max_iter": 2000},
    "gbt": {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8},
    "ebm": {"interactions": 0, "outer_bags": 8},
}


def train_model(kind, X, y, seed=0, **params):
    """Fit one model. kind: "lr", "gbt" or "ebm"."""
    p = {**DEFAULTS[kind], **params}
    if kind == "lr":
        model = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, **p))
    elif kind == "gbt":
        model = GradientBoostingClassifier(random_state=seed, **p)
    elif kind == "ebm":
        from interpret.glassbox import ExplainableBoostingClassifier
        model = ExplainableBoostingClassifier(random_state=seed, **p)
    else:
        raise ValueError("kind must be 'lr', 'gbt' or 'ebm'")
    return model.fit(X, y)


def proba_fn(model):
    """f(X) = P(Bad | X) as a 1-D array: the output every explainer explains."""
    return lambda X: model.predict_proba(np.asarray(X, dtype=float))[:, 1]


def logit_fn(model):
    """log-odds of Bad; used for the EBM (where its truth is exact) and for the
    path-dependent TreeSHAP pair."""
    def f(X):
        p = np.clip(model.predict_proba(np.asarray(X, dtype=float))[:, 1], 1e-12, 1 - 1e-12)
        return np.log(p / (1 - p))
    return f


def test_auc(model, X, y):
    """Test AUC; around 0.8 is typical on HELOC, much lower means a bug."""
    return float(roc_auc_score(y, proba_fn(model)(X)))


class Calibrator:
    """Isotonic map from raw P(Bad) to calibrated P(Bad), fitted on validation rows.

    Only the confidence baseline uses calibrated probabilities; explainers keep
    explaining the raw model (TreeSHAP cannot explain a calibration wrapper).
    """

    def fit(self, model, X_val, y_val):
        self.iso_ = IsotonicRegression(out_of_bounds="clip").fit(proba_fn(model)(X_val), y_val)
        self.model_ = model
        return self

    def predict(self, X):
        return self.iso_.predict(proba_fn(self.model_)(X))


def expected_calibration_error(prob, y, n_bins=10):
    """ECE: average gap between predicted and observed rates over equal-width bins."""
    prob, y = np.asarray(prob, dtype=float), np.asarray(y, dtype=float)
    bins = np.clip((prob * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(prob[m].mean() - y[m].mean())
    return float(ece)
