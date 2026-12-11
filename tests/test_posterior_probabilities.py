"""Tests for posterior-averaged pairwise win probabilities."""

import math

import numpy as np
import pytest
from scipy.special import expit

from choix import posterior_probabilities, probabilities
from choix.utils import _expected_sigmoid_gaussian

rng = np.random.default_rng(20261210)


def _reference_prob(mean_diff, var_diff):
    """High-precision reference via ``mpmath`` (quadrature in the z variable)."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 50
    sd = math.sqrt(var_diff)
    if sd == 0.0:
        return float(expit(mean_diff))
    mu = mp.mpf(mean_diff)
    s = mp.mpf(sd)
    dens = lambda z: 1 / (1 + mp.e ** (-(mu + s * z))) * mp.e ** (-z * z / 2) / mp.sqrt(2 * mp.pi)
    return float(mp.quad(dens, [-mp.inf, 0, mp.inf]))


def test_posterior_probabilities_sum_to_one():
    """The two items' probabilities form a distribution."""
    mean = np.array([1.2, -0.3, 0.4])
    cov = np.array([[0.5, 0.1, 0.0], [0.1, 0.7, 0.2], [0.0, 0.2, 0.9]])
    probs = posterior_probabilities([0, 2], mean, cov)
    assert np.sum(probs) == pytest.approx(1.0, abs=1e-14)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)


def test_swap_items_gives_complementary_probabilities():
    """Exchanging the two items yields complementary probabilities."""
    for _ in range(200):
        var_a = rng.uniform(0.0, 20.0)
        var_b = rng.uniform(0.0, 20.0)
        cov_ab = rng.uniform(-1.0, 1.0) * math.sqrt(var_a * var_b)
        cov = np.array([[var_a, cov_ab], [cov_ab, var_b]])
        mean = np.array([rng.uniform(-10.0, 10.0), 0.0])
        p_ab = posterior_probabilities([0, 1], mean, cov)[0]
        p_ba = posterior_probabilities([1, 0], mean, cov)[0]
        assert p_ab + p_ba == pytest.approx(1.0, abs=1e-14)


def test_common_offset_does_not_change_probability():
    """Adding a common constant to both strengths leaves the win rate intact."""
    mean = np.array([1.7, -0.4])
    cov = np.array([[1.3, 0.6], [0.6, 0.9]])
    base = posterior_probabilities([0, 1], mean, cov)[0]
    for offset in [1e-6, 0.1, 1.0, 10.0, 100.0, 1e4]:
        shifted = mean + offset
        assert posterior_probabilities([0, 1], shifted, cov)[0] == pytest.approx(base, abs=1e-12)


def test_shared_random_offset_does_not_change_probability():
    """A variance added equally to both items cancels in the difference."""
    mean = np.array([0.8, -0.2])
    base_cov = np.array([[0.7, 0.1], [0.1, 0.5]])
    base = posterior_probabilities([0, 1], mean, base_cov)[0]
    for extra in [0.0, 1e-6, 0.1, 1.0, 100.0, 1e4]:
        cov = base_cov + extra * np.ones((2, 2))
        assert posterior_probabilities([0, 1], mean, cov)[0] == pytest.approx(base, abs=1e-12)


def test_zero_uncertainty_recovers_point_prediction():
    """Without uncertainty the posterior mean reduces to the plug-in value."""
    for _ in range(100):
        diff = rng.uniform(-10.0, 10.0)
        mean = np.array([diff, 0.0])
        cov = np.zeros((2, 2))
        prob = posterior_probabilities([0, 1], mean, cov)[0]
        assert prob == pytest.approx(float(expit(diff)), abs=1e-15)


def test_perfect_correlation_recovers_point_prediction():
    """A perfectly correlated posterior has zero difference variance."""
    mean = np.array([0.7, -0.1])
    cov = np.array([[2.0, 2.0], [2.0, 2.0]])
    prob = posterior_probabilities([0, 1], mean, cov)[0]
    assert prob == pytest.approx(float(expit(0.8)), abs=1e-15)


def test_uncertainty_lowers_the_win_rate():
    """With a symmetric posterior, averaging shrinks the probability toward 1/2."""
    diff = 1.1472048439049751  # plug-in probability ~ 0.759
    mean = np.array([diff, 0.0])
    plug_in = float(expit(diff))
    assert plug_in == pytest.approx(0.759, abs=1e-9)
    for diff_sd in [0.5, 0.8, 1.0, 1.2, 1.5]:
        # Two independent items, so the difference variance is 2 * item variance.
        item_var = diff_sd**2 / 2.0
        cov = np.diag([item_var, item_var])
        prob = posterior_probabilities([0, 1], mean, cov)[0]
        assert prob < plug_in
        assert abs(prob - 0.5) < abs(plug_in - 0.5)
    # A difference standard deviation around 1.13 reproduces the reported ~0.715.
    diff_sd = 1.1273862462526738
    item_var = diff_sd**2 / 2.0
    cov = np.diag([item_var, item_var])
    assert posterior_probabilities([0, 1], mean, cov)[0] == pytest.approx(0.715, abs=1e-3)


def test_reported_example_shifts_rate():
    """The scenario in the report: 0.759 plug-in drops to roughly 0.715."""
    diff = 1.1472048439049751
    mean = np.array([diff, 0.0])
    # Difference standard deviation of ~1.13.
    cov = np.array([[0.635, 0.0], [0.0, 0.635]])
    prob = posterior_probabilities([0, 1], mean, cov)[0]
    assert prob == pytest.approx(0.715, abs=2e-3)


@pytest.mark.parametrize("var_diff", [0.0, 1e-8, 1e-4, 0.01, 0.25, 1.0, 4.0, 25.0, 64.0, 400.0])
@pytest.mark.parametrize("mean_diff", [-50.0, -10.0, -3.0, -1.0, 0.0, 1.0, 3.0, 10.0, 50.0])
def test_accuracy_against_high_precision_reference(mean_diff, var_diff):
    """The numeric error stays far below the 1e-7 absolute target."""
    got = _expected_sigmoid_gaussian(mean_diff, var_diff)
    expected = _reference_prob(mean_diff, var_diff)
    assert got == pytest.approx(expected, abs=1e-9)


def test_large_variance_stays_valid():
    """Even extreme but valid uncertainty returns a legal probability."""
    mean = np.array([1.0, 0.0])
    for sd in [10.0, 100.0, 1e3, 1e4, 1e6, 1e8]:
        cov = np.diag([sd**2, sd**2])
        prob = posterior_probabilities([0, 1], mean, cov)[0]
        assert 0.0 <= prob <= 1.0
        assert abs(prob - 0.5) < 0.5


def test_highly_correlated_covariance_returns_valid_probability():
    """A near-singular but valid covariance still yields a legal probability."""
    base_var = 4.0
    mean = np.array([1.0, 0.0])
    for eps in [1e-12, 1e-9, 1e-6, 1e-3]:
        cov = np.array([[base_var, base_var - eps], [base_var - eps, base_var]])
        probs = posterior_probabilities([0, 1], mean, cov)
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
        assert np.sum(probs) == pytest.approx(1.0, abs=1e-14)
        # var_diff = 2 * eps, so the probability is very close to the plug-in.
        assert probs[0] == pytest.approx(float(expit(1.0)), abs=1e-3)


def test_negative_variance_raises():
    """A covariance that makes the difference variance materially negative raises."""
    mean = np.array([0.0, 0.0])
    cov = np.array([[1.0, 3.0], [3.0, 1.0]])  # non-PSD, var_diff = -4
    with pytest.raises(ValueError):
        posterior_probabilities([0, 1], mean, cov)


def test_one_dimensional_covariance_is_accepted():
    """Marginal variances may be given as a 1-D array."""
    mean = np.array([1.0, 0.0, -2.0])
    var = np.array([0.5, 0.3, 0.1])
    probs = posterior_probabilities([0, 2], mean, var)
    cov = np.diag(var)
    ref = posterior_probabilities([0, 2], mean, cov)
    assert np.allclose(probs, ref)


def test_probabilities_legacy_interface_unchanged():
    """Without a covariance, ``probabilities`` keeps its old behaviour."""
    params = np.log([1, 2, 3, 4])
    assert np.allclose(probabilities([0, 2, 3], params), [1 / 8, 3 / 8, 4 / 8])
    assert np.allclose(probabilities([1, 0], params), [2 / 3, 1 / 3])


def test_probabilities_with_covariance_delegates():
    """Passing ``cov`` switches ``probabilities`` to the posterior average."""
    mean = np.array([1.0, 0.0])
    cov = np.diag([0.5, 0.5])
    got = probabilities([0, 1], mean, cov)
    ref = posterior_probabilities([0, 1], mean, cov)
    assert np.allclose(got, ref)


def test_posterior_accepts_mean_cov_tuple():
    """The ``(mean, cov)`` pair returned by ``ep_pairwise`` can be passed directly."""
    mean = np.array([1.0, 0.0])
    cov = np.diag([0.5, 0.5])
    via_pair = posterior_probabilities([0, 1], (mean, cov))
    via_args = posterior_probabilities([0, 1], mean, cov)
    assert np.allclose(via_pair, via_args)


def test_posterior_requires_two_items():
    """The posterior predictor is defined for pairs of items."""
    mean = np.zeros(3)
    with pytest.raises(ValueError):
        posterior_probabilities([0, 1, 2], mean, np.eye(3))
