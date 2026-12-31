import numpy as np

from src.evaluation import (added_value_of_disagreement, agreement_reassurance, auroc,
                            bootstrap_auroc, confidence_signal, cross_fitted_scores, holm,
                            low_faithfulness_label, paired_bootstrap_delta, review_curve,
                            top_k_overlap, wrong_top_k)

rng = np.random.default_rng(0)


def test_label_marks_least_faithful_quarter_and_keeps_nan():
    scores = np.array([0.9, 0.8, 0.1, 0.7, np.nan, 0.6, 0.2, 0.95])
    y = low_faithfulness_label(scores, 0.25)
    assert np.isnan(y[4])
    assert y[2] == 1 and y[6] == 1 and y[0] == 0


def test_auroc_perfect_random_and_inverted():
    y = np.r_[np.zeros(500), np.ones(500)]
    assert auroc(y, y) == 1.0
    assert auroc(-y, y) == 0.0
    assert abs(auroc(rng.normal(size=1000), y) - 0.5) < 0.06


def test_confidence_signal_is_highest_at_half():
    s = confidence_signal([0.5, 0.6, 0.9, 0.1])
    assert s[0] > s[1] > s[2] and s[2] == s[3]


def test_bootstrap_ci_contains_point_and_works_with_groups():
    n = 600
    y = rng.integers(0, 2, n).astype(float)
    s = y + rng.normal(scale=1.0, size=n)
    groups = np.repeat([1, 2, 3], n // 3)
    r = bootstrap_auroc(s, y, groups, n_boot=300)
    assert r["low"] <= r["auroc"] <= r["high"]
    assert r["auroc"] > 0.7


def test_paired_delta_detects_better_signal():
    n = 800
    y = rng.integers(0, 2, n).astype(float)
    weak = y + rng.normal(scale=3.0, size=n)
    strong = y + rng.normal(scale=0.5, size=n)
    r = paired_bootstrap_delta(weak, strong, y, n_boot=300)
    assert r["delta"] > 0 and r["low"] > 0 and r["p_one_sided"] < 0.05


def test_cross_fitting_gives_no_gain_from_pure_noise():
    """Adding a useless signal must not look helpful (no in-sample optimism)."""
    n = 1000
    y = rng.integers(0, 2, n).astype(float)
    base = (y + rng.normal(scale=1.5, size=n))[:, None]
    noise = rng.normal(size=n)
    r = added_value_of_disagreement(base, noise, y, n_boot=300)
    assert r["low"] < 0 < r["high"] or abs(r["delta"]) < 0.02


def test_added_value_found_when_disagreement_is_informative():
    n = 1000
    y = rng.integers(0, 2, n).astype(float)
    base = (y + rng.normal(scale=2.0, size=n))[:, None]
    disagreement = y + rng.normal(scale=0.7, size=n)
    r = added_value_of_disagreement(base, disagreement, y, n_boot=300)
    assert r["delta"] > 0.05 and r["low"] > 0


def test_cross_fitted_scores_keep_nan_rows_out():
    X = rng.normal(size=(200, 2))
    y = (X[:, 0] > 0).astype(float)
    y[5] = np.nan
    s = cross_fitted_scores(X, y)
    assert np.isnan(s[5]) and not np.isnan(s[np.arange(200) != 5]).any()


def test_holm_matches_hand_calculation():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_review_curve_perfect_signal_and_random_baseline():
    y = np.r_[np.ones(100), np.zeros(300)]
    perfect = review_curve(y, y, rates=(0.25, 0.5))
    assert perfect[0.25] == 1.0
    rand = review_curve(rng.normal(size=400), y, rates=(0.5,))
    assert 0.35 < rand[0.5] < 0.65


def test_review_curve_ties_do_not_reward_row_order():
    """A useless discrete signal must catch about `rate`, even if the wrong
    explanations happen to come first in the data."""
    y = (rng.random(4000) < 0.25).astype(float)
    s = rng.integers(0, 5, 4000).astype(float)
    order = np.argsort(-y, kind="stable")
    r = review_curve(s[order], y[order], rates=(0.1, 0.2))
    assert abs(r[0.1] - 0.1) < 0.04 and abs(r[0.2] - 0.2) < 0.04


def test_top_k_overlap_and_wrong_top_k():
    truth = np.array([5, 4, 3, 2, 1, 0])
    same = truth.copy()
    off = np.array([0, 0, 3, 2, 5, 4])
    assert top_k_overlap(same, truth) == 4
    assert top_k_overlap(off, truth) == 2
    assert not wrong_top_k(same, truth)
    assert wrong_top_k(off, truth)


def test_agreement_not_reassuring_when_error_rates_equal():
    n = 2000
    agree = rng.integers(0, 2, n).astype(float)
    wrong = rng.integers(0, 2, n).astype(float)
    r = agreement_reassurance(agree, wrong, n_boot=300)
    assert r["low"] < 0 < r["high"]


def test_agreement_reassuring_when_agreeing_ones_are_right():
    n = 2000
    agree = rng.integers(0, 2, n).astype(float)
    wrong = np.where(agree == 1, rng.random(n) < 0.1, rng.random(n) < 0.5).astype(float)
    r = agreement_reassurance(agree, wrong, n_boot=300)
    assert r["difference"] > 0.3 and r["low"] > 0
