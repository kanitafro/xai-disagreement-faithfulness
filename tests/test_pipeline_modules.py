"""Tests for real_data, models, explainers and disagreement.

Each test uses a case where the right answer is known in advance.
"""
import numpy as np
import pandas as pd
import pytest

from src import disagreement as D
from src import explainers as E
from src import models as M
from src import real_data as R

rng = np.random.default_rng(0)


# ---------------------------------------------------------------- data ----
def fake_heloc(n=1000, d=5, seed=0):
    """HELOC-shaped frame: numeric features with some missing values and a
    Bad/Good target that depends on the first two features."""
    r = np.random.default_rng(seed)
    X = pd.DataFrame(r.normal(size=(n, d)), columns=[f"f{j}" for j in range(d)])
    X.loc[r.random(n) < 0.10, "f2"] = np.nan          # 10% missing -> gets a flag
    X.loc[r.random(n) < 0.02, "f3"] = np.nan          # 2% missing  -> no flag
    logit = 1.5 * X["f0"].fillna(0) - 1.0 * X["f1"].fillna(0)
    y = np.where(r.random(n) < 1 / (1 + np.exp(-logit)), "Bad", "Good")
    return X.assign(RiskPerformance=y)


def test_target_is_bad_equals_one_and_codes_become_missing():
    df = pd.DataFrame({"a": [1, -7, 3, -9], "RiskPerformance": ["Bad", "Good", "bad", "Good"]})
    X, y = R.split_target(df)
    assert list(y) == [1, 0, 1, 0]
    assert X["a"].isna().sum() == 2


def test_preprocessor_imputes_median_and_flags_only_common_missingness():
    X, _ = R.split_target(fake_heloc())
    prep = R.Preprocessor().fit(X)
    Z = prep.transform(X)
    assert prep.indicator_cols_ == ["f2"]
    assert not np.isnan(Z).any()
    assert Z.shape[1] == X.shape[1] + 1
    assert set(np.unique(Z[:, -1])) <= {0.0, 1.0}


def test_splits_have_disjoint_test_folds_and_no_leakage():
    X, y = R.split_target(fake_heloc(n=1500))
    splits = R.make_splits(X, y, n_explain=200, seed=0)
    assert [s.number for s in splits] == [1, 2, 3, 4, 5] and splits[0].exploratory
    all_test = np.concatenate([s.test_index for s in splits])
    assert len(all_test) == len(set(all_test))          # every applicant tested once
    s = splits[0]
    assert len(s.X_test) == 200 and s.X_train.shape[1] == s.X_test.shape[1]


# -------------------------------------------------------------- models ----
@pytest.fixture(scope="module")
def data():
    X, y = R.split_target(fake_heloc(n=1500))
    return R.make_splits(X, y, n_explain=40, seed=0)[0]


@pytest.mark.parametrize("kind", ["lr", "gbt", "ebm"])
def test_models_learn_the_signal(data, kind):
    m = M.train_model(kind, data.X_train, data.y_train, seed=0)
    assert M.test_auc(m, data.X_val, data.y_val) > 0.7
    p = M.proba_fn(m)(data.X_test)
    assert p.shape == (len(data.X_test),) and (0 <= p).all() and (p <= 1).all()


def test_calibration_does_not_hurt_and_ece_is_small(data):
    m = M.train_model("gbt", data.X_train, data.y_train)
    cal = M.Calibrator().fit(m, data.X_val, data.y_val)
    p = cal.predict(data.X_val)
    assert M.expected_calibration_error(p, data.y_val) < 0.1


# ---------------------------------------------------------- explainers ----
def test_ebm_truth_adds_up_to_logit_minus_background_mean(data):
    ebm = M.train_model("ebm", data.X_train, data.y_train)
    bg = E.background_rows(data.X_train, 100)
    truth = E.ebm_contributions(ebm, data.X_test, bg)
    f = M.logit_fn(ebm)
    lhs = truth.sum(axis=1)
    rhs = f(data.X_test) - f(bg).mean()
    assert np.allclose(lhs, rhs, atol=1e-4)


def test_permutation_shap_on_ebm_logit_equals_the_truth(data):
    """For an additive model, SHAP is exact: this is the implementation check
    for the ground truth (it holds by construction, so it is not evidence)."""
    ebm = M.train_model("ebm", data.X_train, data.y_train)
    bg = E.background_rows(data.X_train, 50)
    X = data.X_test[:10]
    truth = E.ebm_contributions(ebm, X, bg)
    sv = E.shap_permutation(M.logit_fn(ebm), bg, X, max_evals=500)
    assert np.allclose(sv, truth, atol=1e-3)


def test_tree_shap_interventional_adds_up(data):
    m = M.train_model("gbt", data.X_train, data.y_train)
    bg = E.background_rows(data.X_train, 100)
    sv = E.shap_tree(m, bg, data.X_test[:10])
    f = M.proba_fn(m)
    assert np.allclose(sv.sum(1), f(data.X_test[:10]) - f(bg).mean(), atol=1e-4)
    pd_ = E.shap_tree(m, bg, data.X_test[:10], "tree_path_dependent")
    lo = E.shap_tree_interventional_logodds(m, bg, data.X_test[:10])
    assert pd_.shape == lo.shape == sv.shape


def test_lime_recovers_a_linear_model():
    """On a linear f, LIME's contributions equal the true ones up to noise."""
    X = rng.normal(size=(2000, 4))
    w = np.array([2.0, -1.0, 0.5, 0.0])
    f = lambda Z: Z @ w
    x = X[:5]
    lime = E.lime_contributions(f, X, x, seed=0, num_samples=2000)
    true = w * (x - X.mean(0))
    assert np.corrcoef(lime.ravel(), true.ravel())[0, 1] > 0.99


def test_lime_seed_changes_result_only_slightly():
    X = rng.normal(size=(1000, 4))
    f = lambda Z: np.tanh(Z[:, 0]) + Z[:, 1] ** 2
    a = E.lime_contributions(f, X, X[:3], seed=1, num_samples=2000)
    b = E.lime_contributions(f, X, X[:3], seed=2, num_samples=2000)
    assert not np.allclose(a, b) and np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.8


# -------------------------------------------------------- disagreement ----
def test_identical_explanations_do_not_disagree():
    a = np.array([0.5, -0.2, 0.1, 0.3, -0.4])
    t = D.disagreement_table(a[None], a[None])
    assert t["topk_abs"][0] == 0 and t["topk_denial"][0] == 0
    assert t["rank"][0] == pytest.approx(0) and t["sign"][0] == 0


def test_denial_reasons_use_only_features_pushing_towards_bad():
    a = np.array([0.4, 0.3, -0.9, 0.2, 0.1, -0.5])
    assert D.top_k(a, 4, "denial") == [0, 1, 3, 4]
    assert D.top_k(a, 4, "abs") == [2, 5, 0, 1]


def test_disagreement_measures_on_a_known_case():
    a = np.array([4.0, 3.0, 2.0, 1.0, 0.0, -1.0])
    b = -a                                           # fully reversed
    assert D.rank_disagreement(a, b) == pytest.approx(2.0)
    assert D.sign_flips(a, b) == 1.0
    c = np.array([0.0, 0.0, 2.0, 1.0, 4.0, 3.0])     # top-4 by value: 4,5,2,3
    assert D.topk_disagreement(a, c, 4, "denial") == 2


def test_distance_to_training_is_larger_for_outliers():
    X = rng.normal(size=(500, 3))
    d = D.distance_to_training(X, np.array([[0, 0, 0], [8, 8, 8]], float))
    assert d[1] > 3 * d[0]
