import numpy as np

from darcy_regularity.stats import crossing, hypotheses, paired_gap, small_seed_bootstrap


def test_bootstrap_is_centred_and_deterministic():
    v = np.random.default_rng(0).normal(1, 0.1, (3, 200))
    a, b = small_seed_bootstrap(v, draws=2000), small_seed_bootstrap(v, draws=2000)
    assert np.array_equal(a, b) and abs(a.mean() - v.mean()) < 0.01


def test_crossing_interpolates_in_log_length():
    gaps = np.array([-1.0, -1.0, 1.0, 1.0, 1.0])[:, None]
    assert np.isclose(crossing(gaps)[0], np.sqrt(0.2 * 0.1))
    assert np.isnan(crossing(-np.ones((5, 1)))[0])


def test_hypotheses_detect_a_planted_reversal():
    rng = np.random.default_rng(1)
    errors = rng.normal(0.01, 0.001, (2, 5, 3, 3, 200))
    errors[:, :, 0] += np.linspace(-0.005, 0.005, 5)[None, :, None, None]
    out = hypotheses(errors)
    assert out["H1"]["supported"] and out["H1"]["slope"] < 0


def test_paired_gap_sign():
    a, b = np.full((3, 50), 2.0), np.full((3, 50), 1.0)
    assert paired_gap(a, b)["delta"] == 1.0
