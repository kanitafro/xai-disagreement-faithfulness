import numpy as np

from src.faithfulness import (KNNConditionalSampler, faithfulness_for_dataset, faithfulness_score,
                              gaussian_conditional_effects, marginal_effects)

D = 4
BETA = np.array([2.0, -1.0, 0.5, 0.0])  # feature 3 is never used by the model


def linear_f(X):
    return np.asarray(X) @ BETA


def gaussian_data(rho, n=3000, seed=0):
    cov = np.full((D, D), rho) + (1 - rho) * np.eye(D)
    X = np.random.default_rng(seed).multivariate_normal(np.zeros(D), cov, size=n)
    return X, np.zeros(D), cov


def test_unused_feature_has_zero_effect():
    X, mean, cov = gaussian_data(0.6)
    x = X[0]
    sampler = KNNConditionalSampler(X, k=30)
    for effects in (marginal_effects(linear_f, x, X, rng=0),
                    gaussian_conditional_effects(linear_f, x, mean, cov, rng=0),
                    sampler.effects(linear_f, x, rng=0)):
        assert abs(effects[3]) < 1e-9


def test_mean_replacement_matches_formula_for_linear_model():
    # removing feature j of a linear model with its mean changes f by beta_j * (x_j - mean_j)
    X, _, _ = gaussian_data(0.0)
    x = X[1]
    effects = marginal_effects(linear_f, x, X, n_samples=None)
    np.testing.assert_allclose(effects, BETA * (x - X.mean(0)), atol=1e-9)


def test_exact_attributions_are_perfectly_faithful():
    X, _, _ = gaussian_data(0.0)
    attributions = BETA * (X[:20] - X.mean(0))
    scores, _ = faithfulness_for_dataset(linear_f, X[:20], attributions, "marginal",
                                         background=X, n_samples=None)
    assert np.all(scores > 0.999)


def test_without_correlation_conditional_equals_marginal():
    X, mean, cov = gaussian_data(0.0)
    x = X[2]
    a = marginal_effects(linear_f, x, X, n_samples=4000, rng=0)
    b = gaussian_conditional_effects(linear_f, x, mean, cov, n_samples=4000, rng=0)
    np.testing.assert_allclose(a, b, atol=0.15)


def test_with_correlation_conditional_effects_are_smaller():
    # when x0 is predictable from the other features, a realistic replacement of x0
    # stays close to x0, so removing it changes the prediction less than a marginal one
    X, mean, cov = gaussian_data(0.9)
    xs = X[:200]
    marg = np.array([marginal_effects(linear_f, x, X, rng=i)[0] for i, x in enumerate(xs)])
    cond = np.array([gaussian_conditional_effects(linear_f, x, mean, cov, rng=i)[0] for i, x in enumerate(xs)])
    assert np.mean(np.abs(cond)) < 0.6 * np.mean(np.abs(marg))


def test_knn_approximates_gaussian_conditional():
    X, mean, cov = gaussian_data(0.9, n=5000)
    sampler = KNNConditionalSampler(X, k=50)
    xs = X[:100]
    g = np.array([gaussian_conditional_effects(linear_f, x, mean, cov, n_samples=200, rng=i) for i, x in enumerate(xs)])
    k = np.array([sampler.effects(linear_f, x, n_samples=200, rng=i) for i, x in enumerate(xs)])
    # the two realistic measures should agree well across instances for the main feature
    assert np.corrcoef(g[:, 0], k[:, 0])[0, 1] > 0.8


def test_score_edge_cases():
    assert faithfulness_score([1, 2, 3], [2, 4, 6]) > 0.999
    assert np.isnan(faithfulness_score([1, 1, 1], [1, 2, 3]))
