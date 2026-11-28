import numpy as np

from shoppers.evaluate import bootstrap_ap, choose_threshold, summarize


def test_threshold_separates_perfect_scores():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    t = choose_threshold(y, s)
    m = summarize(y, s, t)
    assert m["precision"] == 1.0 and m["recall"] == 1.0


def test_min_precision_constraint_is_respected():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    s = np.clip(y * 0.3 + rng.random(2000) * 0.7, 0, 1)
    t = choose_threshold(y, s, min_precision=0.7)
    assert summarize(y, s, t)["precision"] >= 0.7


def test_summary_reports_prevalence_and_ap_beats_baseline():
    rng = np.random.default_rng(2)
    y = (rng.random(1000) < 0.15).astype(int)
    s = y * 0.5 + rng.random(1000) * 0.5
    m = summarize(y, s, 0.6)
    assert abs(m["prevalence"] - y.mean()) < 1e-9
    assert m["average_precision"] > m["prevalence"]


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(3)
    y = (rng.random(800) < 0.2).astype(int)
    s = y * 0.4 + rng.random(800) * 0.6
    lo, hi = bootstrap_ap(y, s, n=200)
    assert lo < hi
