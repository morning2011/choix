"""Tests for likelihood of rankings with ordered tie groups."""

import itertools
import math
import time

import numpy as np
import pytest

from choix import (
    log_likelihood_ranking_ties,
    log_likelihood_rankings,
    log_likelihood_rankings_ties,
    log_likelihood_rankings_with_ties,
    log_likelihood_tied_ranking,
    log_likelihood_tied_rankings,
    log_likelihood_ties,
)
from choix.utils import _log_tie_group_log_prob

rng = np.random.default_rng(20261210)


def _bruteforce_tied_loglik(groups, params):
    """Reference log-likelihood by enumerating every within-group expansion.

    This is the straightforward definition of the tie event probability:
    sum the Plackett--Luce probability of all compatible strict rankings.
    Only used for small groups, where the permutation count is manageable.
    """
    expansions = [list(itertools.permutations(group)) for group in groups]
    total_prob = 0.0
    for combo in itertools.product(*expansions):
        ranking = tuple(item for perm in combo for item in perm)
        prob = 1.0
        for t, winner in enumerate(ranking[:-1]):
            denominator = math.fsum(math.exp(float(params[j])) for j in ranking[t:])
            prob *= math.exp(float(params[winner])) / denominator
        total_prob += prob
    return math.log(total_prob)


def _mpmath_tied_loglik(groups, params, dps=60):
    """High-precision reference via the inclusion-exclusion block formula."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = dps

    def block_log_prob(theta, context_weight):
        k = len(theta)
        weights = [mp.exp(mp.mpf(float(t))) for t in theta]
        total = mp.mpf("0")
        for mask in range(1 << k):
            weight_sum = mp.mpf("0")
            cardinality = 0
            for i in range(k):
                if mask & (1 << i):
                    weight_sum += weights[i]
                    cardinality += 1
            if context_weight == 0:
                term = mp.mpf(1) if mask == 0 else mp.mpf(0)
            else:
                term = context_weight / (context_weight + weight_sum)
            total += (-1) ** cardinality * term
        return mp.log(total)

    loglik = mp.mpf("0")
    context = mp.mpf(0)
    for group in reversed(groups):
        theta = [float(params[i]) for i in group]
        loglik += block_log_prob(theta, context)
        context += mp.fsum(mp.exp(mp.mpf(float(params[i]))) for i in group)
    return float(loglik)


def test_hand_computed_equal_weights():
    params = np.zeros(4)
    # A singleton top group and a tied bottom pair: P(item 0 first) = 1/3.
    assert pytest.approx(-math.log(3), abs=1e-12) == log_likelihood_rankings_ties(
        (((0,), (1, 2)),), params
    )
    # Singleton top, tied middle pair, singleton bottom over 4 items:
    # 1/4 * 1/3 = 1/12.
    assert pytest.approx(-math.log(12), abs=1e-12) == log_likelihood_rankings_ties(
        (((0,), (1, 2), (3,)),), params
    )
    # Two tied pairs over four equal-weight items: 4 expansions each with
    # probability 1/24 -> event probability 1/6.
    assert pytest.approx(-math.log(6), abs=1e-12) == log_likelihood_rankings_ties(
        (((0, 1), (2, 3)),), params
    )
    # A single group containing every observed item is the union of all
    # strict rankings over those items, which has probability 1.
    full_group = (0, 1, 2, 3)
    full_ranking = (full_group,)
    full_data = (full_ranking,)
    assert log_likelihood_rankings_ties(full_data, params) == pytest.approx(0.0, abs=1e-12)
    assert log_likelihood_tied_ranking(full_ranking, params) == pytest.approx(0.0, abs=1e-12)
    # A flat ranking passed to the singular entry point is a strict ranking.
    assert log_likelihood_tied_ranking((0, 1, 2, 3), params) == pytest.approx(
        -math.log(24), abs=1e-12
    )
    # A single tied pair over its own two items is likewise vacuous.
    pair_data = (((0, 1),),)
    assert log_likelihood_rankings_ties(pair_data, np.zeros(2)) == pytest.approx(0.0, abs=1e-12)
    # A bare flat strict ranking (without the outer data sequence) is
    # accepted as one strict observation.
    assert log_likelihood_rankings_ties((0, 1, 2, 3), params) == pytest.approx(
        -math.log(24), abs=1e-12
    )


def test_matches_bruteforce_expansions():
    for _ in range(120):
        n_items = int(rng.integers(2, 8))
        params = rng.uniform(-3.0, 3.0, size=n_items)
        items = list(range(n_items))
        rng.shuffle(items)
        n_groups = int(rng.integers(1, n_items + 1))
        cuts = sorted(rng.choice(range(1, n_items), size=n_groups - 1, replace=False))
        groups = []
        start = 0
        for cut in list(cuts) + [n_items]:
            groups.append(tuple(items[start:cut]))
            start = cut
        got = log_likelihood_rankings_ties((groups,), params)
        expected = _bruteforce_tied_loglik(groups, params)
        assert abs(got - expected) <= 1e-10, (groups, params, got, expected)


def test_within_group_order_invariance():
    params = rng.uniform(-2.0, 2.0, size=8)
    data = (
        ((0, 1, 2), (3, 4)),
        ((5,), (0, 2, 7, 6)),
        ((1, 3), (4, 5, 6), (7,)),
    )
    reference = log_likelihood_rankings_ties(data, params)
    shuffled = (
        ((2, 0, 1), (4, 3)),
        ((5,), (7, 2, 0, 6)),
        ((3, 1), (6, 5, 4), (7,)),
    )
    assert log_likelihood_rankings_ties(shuffled, params) == pytest.approx(reference, abs=1e-14)


def test_shift_of_reference_zero_invariant():
    params = rng.uniform(-5.0, 5.0, size=7)
    data = (((0, 1), (2, 3, 4)), ((5,), (6, 0)))
    reference = log_likelihood_rankings_ties(data, params)
    for shift in (-100.0, -1.0, 0.0, 3.5, 100.0):
        shifted = log_likelihood_rankings_ties(data, params + shift)
        assert shifted == pytest.approx(reference, abs=1e-10)


def test_strict_rankings_compatible_with_existing_interface():
    for _ in range(60):
        n_items = int(rng.integers(2, 12))
        params = rng.uniform(-5.0, 5.0, size=n_items)
        size = int(rng.integers(2, n_items + 1))
        ranking = tuple(rng.choice(n_items, size=size, replace=False))
        # New function with explicit singleton groups.
        nested = tuple((item,) for item in ranking)
        got_new = log_likelihood_rankings_ties((nested,), params)
        # Existing strict-ranking function, unchanged path.
        got_old = log_likelihood_rankings((ranking,), params)
        assert got_new == pytest.approx(got_old, abs=1e-12)
        # The existing function should also understand tie-group data by
        # dispatching to the tie-aware implementation.
        got_dispatch = log_likelihood_rankings((nested,), params)
        assert got_dispatch == pytest.approx(got_old, abs=1e-12)
    # A flat strict ranking passed directly to the tie function is accepted.
    params = np.log(np.linspace(1.0, 2.0, num=4))
    flat_ranking = (0, 1, 2, 3)
    flat_data = (flat_ranking,)
    assert log_likelihood_rankings_ties((flat_ranking,), params) == pytest.approx(
        log_likelihood_rankings(flat_data, params), abs=1e-14
    )


def test_input_representation_flexibility():
    params = np.log(np.linspace(1.0, 4.0, num=5))
    canonical = (((0, 1), (2,), (3, 4)),)
    expected = log_likelihood_rankings_ties(canonical, params)
    variants = [
        [[[0, 1], [2], [3, 4]]],
        [([0, 1], (2,), [3, 4])],
        [(frozenset({0, 1}), {2}, frozenset({3, 4}))],
        [[np.array([0, 1]), np.array([2]), np.array([3, 4])]],
        (((0, 1), (2,), (3, 4)),),
    ]
    for variant in variants:
        assert log_likelihood_rankings_ties(variant, params) == pytest.approx(expected, abs=1e-15)


def test_alias_functions_are_identical():
    params = rng.uniform(-2.0, 2.0, size=6)
    data = (((0, 1), (2, 3)), ((4,), (5, 0)))
    expected = log_likelihood_rankings_ties(data, params)
    assert log_likelihood_tied_rankings(data, params) == expected
    assert log_likelihood_rankings_with_ties(data, params) == expected
    assert log_likelihood_ties(data, params) == expected
    # Singular entry point computes one event and matches the data-level
    # function on a one-observation dataset.
    one_ranking = ((0, 1), (2, 3))
    expected_one = log_likelihood_rankings_ties((one_ranking,), params)
    assert log_likelihood_tied_ranking(one_ranking, params) == pytest.approx(
        expected_one, abs=1e-15
    )
    assert log_likelihood_ranking_ties(one_ranking, params) == pytest.approx(
        expected_one, abs=1e-15
    )


def test_multiple_observations_and_empty_data():
    params = rng.uniform(-2.0, 2.0, size=5)
    d1 = (((0, 1), (2,)),)
    d2 = (((3, 4),), ((0, 2),))
    expected = log_likelihood_rankings_ties(d1, params) + log_likelihood_rankings_ties(d2, params)
    assert log_likelihood_rankings_ties(d1 + d2, params) == pytest.approx(expected, abs=1e-14)
    assert log_likelihood_rankings_ties((), params) == 0.0
    # A generator of rankings is accepted as well.
    assert log_likelihood_rankings_ties(iter(d1 + d2), params) == pytest.approx(expected, abs=1e-14)
    # Parameters may be passed as a plain list.
    assert log_likelihood_rankings_ties(d1 + d2, params.tolist()) == pytest.approx(
        expected, abs=1e-14
    )


def test_invalid_groups_raise():
    params = np.zeros(3)
    with pytest.raises(ValueError):
        # A ranking containing an empty tie group.
        log_likelihood_rankings_ties([((),)], params)
    with pytest.raises(ValueError):
        # An empty ranking (no groups at all).
        log_likelihood_rankings_ties([()], params)
    with pytest.raises(TypeError):
        # A non-integer block.
        log_likelihood_rankings_ties([("ab",)], params)


def test_twelve_item_group_matches_high_precision_reference():
    # Fixed, deterministic case: a 12-item tie group with log-weights
    # log(1), ..., log(12), followed by one item of weight 100 (so the
    # aggregate context weight c = 100). The reference value was computed
    # with mpmath at 60 decimal digits via the inclusion-exclusion formula.
    params = np.array([math.log(i) for i in range(1, 13)] + [math.log(100.0)])
    ranking = (tuple(range(12)), (12,))
    got = log_likelihood_rankings_ties((ranking,), params)
    expected = -19.305154693008845
    assert abs(got - expected) <= 1e-10
    assert abs(got - expected) < 1e-12


def test_twelve_item_group_accuracy_vs_mpmath():
    pytest.importorskip("mpmath")
    for trial in range(5):
        params = rng.uniform(-3.0, 3.0, size=15)
        groups = (
            tuple(range(12)),
            (12, 13),
            (14,),
        )
        got = log_likelihood_rankings_ties((groups,), params)
        expected = _mpmath_tied_loglik(groups, params)
        assert abs(got - expected) <= 1e-10, (got, expected, abs(got - expected))


def test_twelve_item_group_is_fast_and_does_not_enumerate_permutations():
    params = np.log(np.arange(1, 13, dtype=float))
    theta = params
    # Direct block call with a non-trivial context.
    start = time.perf_counter()
    value = _log_tie_group_log_prob(list(theta), math.log(42.0))
    elapsed = time.perf_counter() - start
    assert math.isfinite(value)
    # O(k * 2**k) work for k=12 is a few milliseconds; a 12! enumeration
    # would take far longer. Keep a generous bound for slow CI machines.
    assert elapsed < 1.0
    # The full public call with a 12-item group must also be quick.
    ranking = (tuple(range(12)),)
    start = time.perf_counter()
    log_likelihood_rankings_ties((ranking,), np.concatenate([params, [0.0]]))
    assert time.perf_counter() - start < 1.0


def test_accuracy_target_on_random_cases_vs_bruteforce():
    """The documented 1e-10 absolute error target on representative inputs."""
    max_error = 0.0
    for _ in range(40):
        n_items = int(rng.integers(3, 9))
        params = rng.uniform(-4.0, 4.0, size=n_items)
        group_size = int(rng.integers(1, 4))
        tie_group = tuple(rng.choice(n_items, size=group_size, replace=False))
        used = set(tie_group)
        remaining = [i for i in range(n_items) if i not in used]
        # The tie group comes first; every remaining item is a singleton
        # later group, giving non-trivial aggregate contexts.
        all_groups = (tie_group,) + tuple((i,) for i in remaining)
        got = log_likelihood_rankings_ties((all_groups,), params)
        expected = _bruteforce_tied_loglik(all_groups, params)
        max_error = max(max_error, abs(got - expected))
    assert max_error < 1e-10
