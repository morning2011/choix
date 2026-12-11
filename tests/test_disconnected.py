"""Tests for fitting disconnected comparison records.

The comparison graph of a dataset can have several connected components
(independent competition groups), as well as items that never appear in any
record. The requirements verified here are:

* each identifiable component yields within-group choice probabilities equal
  to a standalone fit of that component (absolute error <= 1e-8);
* adding other independent groups or renumbering items does not change a
  group's conclusions;
* items without comparison evidence, and one-way/separated components for
  which the unregularized MLE is infinite, raise a clear ``ValueError``
  (``UnidentifiableComparisonError``);
* regularized fits (``alpha > 0``) remain well-defined on such data.
"""

import numpy as np
import pytest

import choix
from choix import UnidentifiableComparisonError, connected_components

# The tolerance mandated by the task statement.
PROB_ATOL = 1e-8

RNG = np.random.RandomState(402)


def _group(theta, n_per_pair=60, seed=0):
    """Build a well-identified pairwise group from finite log-strengths."""
    rng = np.random.RandomState(seed)
    theta = np.asarray(theta, dtype=float)
    k = len(theta)
    data = []
    for i in range(k):
        for j in range(i + 1, k):
            p_i = 1.0 / (1.0 + np.exp(-(theta[i] - theta[j])))
            for _ in range(n_per_pair):
                data.append((i, j) if rng.rand() < p_i else (j, i))
    return tuple(data)


# Two independent, well-identified groups with three items each.
GROUP_A = _group([0.0, 1.1, -0.6], seed=11)
GROUP_B_LOCAL = _group([0.4, -0.9, 0.2], seed=22)
GROUP_B = tuple((w + 3, loser + 3) for w, loser in GROUP_B_LOCAL)
MERGED = GROUP_A + GROUP_B
N_ITEMS = 6

# A healthy second group plus a one-way (separated) first group.
SEPARATED_A = ((0, 1), (0, 1), (0, 2), (1, 2), (0, 2), (1, 2))
SEPARATED_MERGED = SEPARATED_A + GROUP_B


def _probs(items, params):
    return choix.probabilities(list(items), params)


def test_connected_components_pairwise():
    """Components are the two groups; unused items are singleton components."""
    assert connected_components(N_ITEMS, MERGED, "pairwise") == ((0, 1, 2), (3, 4, 5))
    with_isolated = MERGED
    assert connected_components(7, with_isolated, "pairwise") == (
        (0, 1, 2),
        (3, 4, 5),
        (6,),
    )


def test_connected_components_rankings_and_top1():
    rankings = ((0, 1, 2), (1, 2, 0), (3, 4))
    assert connected_components(5, rankings, "rankings") == ((0, 1, 2), (3, 4))
    top1 = ((0, (1, 2)), (1, (0, 2)), (3, (4,)))
    assert connected_components(5, top1, "top1") == ((0, 1, 2), (3, 4))


@pytest.mark.parametrize(
    "merged_fun,local_fun",
    [
        (
            lambda: choix.mm_pairwise(N_ITEMS, MERGED, tol=1e-12),
            lambda: (
                choix.mm_pairwise(3, GROUP_A, tol=1e-12),
                choix.mm_pairwise(3, GROUP_B_LOCAL, tol=1e-12),
            ),
        ),
        (
            lambda: choix.ilsr_pairwise(N_ITEMS, MERGED, tol=1e-12, max_iter=2000),
            lambda: (
                choix.ilsr_pairwise(3, GROUP_A, tol=1e-12, max_iter=2000),
                choix.ilsr_pairwise(3, GROUP_B_LOCAL, tol=1e-12, max_iter=2000),
            ),
        ),
        (
            lambda: choix.lsr_pairwise(N_ITEMS, MERGED),
            lambda: (
                choix.lsr_pairwise(3, GROUP_A),
                choix.lsr_pairwise(3, GROUP_B_LOCAL),
            ),
        ),
        (
            lambda: choix.rank_centrality(N_ITEMS, MERGED),
            lambda: (
                choix.rank_centrality(3, GROUP_A),
                choix.rank_centrality(3, GROUP_B_LOCAL),
            ),
        ),
        (
            lambda: choix.opt_pairwise(N_ITEMS, MERGED, alpha=0.0, method="Newton-CG", tol=1e-12),
            lambda: (
                choix.opt_pairwise(3, GROUP_A, alpha=0.0, method="Newton-CG", tol=1e-12),
                choix.opt_pairwise(3, GROUP_B_LOCAL, alpha=0.0, method="Newton-CG", tol=1e-12),
            ),
        ),
        (
            lambda: choix.opt_pairwise(N_ITEMS, MERGED, alpha=0.0, method="BFGS", tol=1e-12),
            lambda: (
                choix.opt_pairwise(3, GROUP_A, alpha=0.0, method="BFGS", tol=1e-12),
                choix.opt_pairwise(3, GROUP_B_LOCAL, alpha=0.0, method="BFGS", tol=1e-12),
            ),
        ),
    ],
    ids=["mm", "ilsr", "lsr", "rank_centrality", "opt_newtoncg", "opt_bfgs"],
)
def test_disconnected_groups_match_independent_fits(merged_fun, local_fun):
    """Each group's within-group probabilities equal its standalone fit."""
    params = merged_fun()
    params_a, params_b = local_fun()
    err_a = np.max(np.abs(_probs([0, 1, 2], params) - _probs([0, 1, 2], params_a)))
    err_b = np.max(np.abs(_probs([3, 4, 5], params) - _probs([0, 1, 2], params_b)))
    assert err_a <= PROB_ATOL, err_a
    assert err_b <= PROB_ATOL, err_b
    assert np.all(np.isfinite(params))


def test_delegation_is_bit_exact_for_mm():
    """Component delegation calls the same routine on the same sub-data."""
    merged = choix.mm_pairwise(N_ITEMS, MERGED, tol=1e-10)
    alone_a = choix.mm_pairwise(3, GROUP_A, tol=1e-10)
    alone_b = choix.mm_pairwise(3, GROUP_B_LOCAL, tol=1e-10)
    np.testing.assert_array_equal(merged[:3], alone_a)
    np.testing.assert_array_equal(merged[3:], alone_b)


def test_adding_another_group_does_not_change_original_group():
    """Fitting A alone vs A+B+C merged gives the same A probabilities."""
    group_c = tuple((w + 6, loser + 6) for w, loser in _group([0.2, -0.3, 0.5], seed=33))
    params_a = choix.mm_pairwise(3, GROUP_A, tol=1e-12)
    params_all = choix.mm_pairwise(9, MERGED + group_c, tol=1e-12)
    assert np.allclose(
        _probs([0, 1, 2], params_all),
        _probs([0, 1, 2], params_a),
        atol=PROB_ATOL,
        rtol=0,
    )


def test_renumbering_is_invariant():
    """An arbitrary relabeling of items preserves group conclusions."""
    old_to_new = {0: 4, 1: 2, 2: 0, 3: 5, 4: 1, 5: 3}
    permuted = tuple((old_to_new[w], old_to_new[loser]) for w, loser in MERGED)
    params_perm = choix.mm_pairwise(N_ITEMS, permuted, tol=1e-12)

    params_a = choix.mm_pairwise(3, GROUP_A, tol=1e-12)
    a_new = [old_to_new[i] for i in (0, 1, 2)]
    assert np.allclose(
        _probs(a_new, params_perm),
        _probs([0, 1, 2], params_a),
        atol=PROB_ATOL,
        rtol=0,
    )

    params_b = choix.mm_pairwise(3, GROUP_B_LOCAL, tol=1e-12)
    b_new = [old_to_new[i] for i in (3, 4, 5)]
    # The standalone B fit uses local labels 0,1,2 in the original group order.
    b_sorted = sorted(b_new)
    contig = {g: k for k, g in enumerate(b_sorted)}
    b_perm_local = tuple(
        (contig[old_to_new[3 + w]], contig[old_to_new[3 + loser]]) for w, loser in GROUP_B_LOCAL
    )
    params_b_perm = choix.mm_pairwise(3, b_perm_local, tol=1e-12)
    assert np.allclose(
        _probs(b_new, params_perm),
        _probs([contig[g] for g in b_new], params_b_perm),
        atol=PROB_ATOL,
        rtol=0,
    )
    # And the original-label independent fit agrees after aligning order.
    assert np.allclose(
        _probs(b_new, params_perm),
        # params_b is indexed by original local order (old group items 3,4,5).
        _probs([0, 1, 2], params_b),
        atol=PROB_ATOL,
        rtol=0,
    )


@pytest.mark.parametrize(
    "fitter",
    [
        lambda: choix.mm_pairwise(7, MERGED),
        lambda: choix.ilsr_pairwise(7, MERGED),
        lambda: choix.lsr_pairwise(7, MERGED),
        lambda: choix.rank_centrality(7, MERGED),
        lambda: choix.opt_pairwise(7, MERGED, alpha=0.0),
    ],
    ids=["mm", "ilsr", "lsr", "rc", "opt"],
)
def test_isolated_item_raises_clear_error(fitter):
    """An unused item must not yield fabricated strengths; explain why."""
    with pytest.raises(UnidentifiableComparisonError) as excinfo:
        fitter()
    assert isinstance(excinfo.value, ValueError)
    message = str(excinfo.value)
    assert "6" in message
    assert "no comparison evidence" in message.lower()


def test_empty_data_raises():
    """No records at all: every item is an unidentified singleton."""
    with pytest.raises(UnidentifiableComparisonError, match="\\[0, 1, 2\\]"):
        choix.mm_pairwise(3, ())


@pytest.mark.parametrize(
    "fitter",
    [
        lambda: choix.mm_pairwise(6, SEPARATED_MERGED),
        lambda: choix.ilsr_pairwise(6, SEPARATED_MERGED),
        lambda: choix.opt_pairwise(6, SEPARATED_MERGED, alpha=0.0),
    ],
    ids=["mm", "ilsr", "opt"],
)
def test_one_way_component_raises_clear_error(fitter):
    """A transitive/separated component has no finite ML estimate."""
    with pytest.raises(UnidentifiableComparisonError) as excinfo:
        fitter()
    message = str(excinfo.value)
    assert "strongly connected" in message or "one-way" in message


def test_cycle_component_is_finite():
    """A directed cycle (both directions across cuts) is identifiable."""
    cycle = ((0, 1), (1, 2), (2, 0))
    params = choix.mm_pairwise(3, cycle, tol=1e-10)
    assert np.all(np.isfinite(params))
    assert np.allclose(_probs([0, 1, 2], params), [1 / 3, 1 / 3, 1 / 3], atol=1e-6)


def test_regularized_fit_handles_isolated_and_separated():
    """alpha > 0 provides a proper MAP estimate even without identifiability."""
    params = choix.mm_pairwise(7, MERGED, alpha=0.5, max_iter=20000)
    assert np.all(np.isfinite(params))
    assert params[6] == pytest.approx(0.0, abs=1e-12)

    params_opt = choix.opt_pairwise(6, SEPARATED_MERGED, alpha=1e-5)
    assert params_opt[0] > params_opt[1] > params_opt[2]

    mean, cov = choix.ep_pairwise(7, MERGED, alpha=1 / 8)
    assert np.all(np.isfinite(mean))
    assert np.all(np.isfinite(cov))
    # The posterior is block-diagonal across independent groups.
    assert np.allclose(cov[:3, 3:6], 0.0)
    assert np.allclose(cov[6, 0:6], 0.0)
    assert np.isclose(cov[6, 6], 8.0)


def test_disconnected_rankings_match_independent():
    rankings_a = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1))
    rankings_b_local = ((0, 1), (1, 0), (0, 1))
    rankings_b = tuple(tuple(i + 3 for i in r) for r in rankings_b_local)
    merged_rankings = rankings_a + rankings_b

    for merged_fn, local_fn in [
        (
            lambda: choix.mm_rankings(5, merged_rankings, tol=1e-12),
            lambda: choix.mm_rankings(3, rankings_a, tol=1e-12),
        ),
        (
            lambda: choix.ilsr_rankings(5, merged_rankings, tol=1e-12),
            lambda: choix.ilsr_rankings(3, rankings_a, tol=1e-12),
        ),
        (
            lambda: choix.opt_rankings(5, merged_rankings, alpha=0.0, tol=1e-12),
            lambda: choix.opt_rankings(3, rankings_a, alpha=0.0, tol=1e-12),
        ),
    ]:
        params = merged_fn()
        ref = local_fn()
        err = np.max(np.abs(_probs([0, 1, 2], params) - _probs([0, 1, 2], ref)))
        assert err <= PROB_ATOL, err

    with pytest.raises(UnidentifiableComparisonError):
        choix.mm_rankings(6, merged_rankings)
    with pytest.raises(UnidentifiableComparisonError):
        choix.mm_rankings(3, ((0, 1, 2), (0, 1, 2)))


def test_disconnected_top1_match_independent():
    top1_a = (
        (0, (1, 2)),
        (1, (0, 2)),
        (2, (0, 1)),
        (0, (2, 1)),
    )
    top1_b_local = ((0, (1,)), (1, (0,)), (0, (1,)))
    top1_b = tuple((w + 3, tuple(i + 3 for i in losers)) for w, losers in top1_b_local)
    merged_top1 = top1_a + top1_b

    params = choix.mm_top1(5, merged_top1, tol=1e-12)
    ref = choix.mm_top1(3, top1_a, tol=1e-12)
    assert np.max(np.abs(_probs([0, 1, 2], params) - _probs([0, 1, 2], ref))) <= PROB_ATOL

    params = choix.opt_top1(5, merged_top1, alpha=0.0, tol=1e-12)
    ref = choix.opt_top1(3, top1_a, alpha=0.0, tol=1e-12)
    assert np.max(np.abs(_probs([0, 1, 2], params) - _probs([0, 1, 2], ref))) <= PROB_ATOL

    with pytest.raises(UnidentifiableComparisonError):
        choix.mm_top1(6, merged_top1)


def test_disconnected_dense_matrix():
    comp_mat = np.zeros((7, 7), dtype=float)
    for winner, loser in MERGED:
        comp_mat[winner, loser] += 1.0
    with pytest.raises(UnidentifiableComparisonError):
        choix.ilsr_pairwise_dense(comp_mat)

    mat = comp_mat[:6, :6]
    params = choix.ilsr_pairwise_dense(mat, tol=1e-12)
    ref_a = choix.ilsr_pairwise_dense(mat[:3, :3], tol=1e-12)
    ref_b = choix.ilsr_pairwise_dense(mat[3:6, 3:6], tol=1e-12)
    assert np.max(np.abs(_probs([0, 1, 2], params) - _probs([0, 1, 2], ref_a))) <= PROB_ATOL
    assert np.max(np.abs(_probs([3, 4, 5], params) - _probs([0, 1, 2], ref_b))) <= PROB_ATOL

    params_lsr = choix.lsr_pairwise_dense(mat)
    ref_lsr = choix.lsr_pairwise_dense(mat[:3, :3])
    assert np.max(np.abs(_probs([0, 1, 2], params_lsr) - _probs([0, 1, 2], ref_lsr))) <= PROB_ATOL


def test_initial_params_sliced_per_component():
    """Global initial parameters are sliced and aligned with local indices."""
    init = RNG.randn(N_ITEMS)
    merged = choix.mm_pairwise(N_ITEMS, MERGED, initial_params=init, tol=1e-12)
    ref_a = choix.mm_pairwise(3, GROUP_A, initial_params=init[:3], tol=1e-12)
    # Component B's sorted global items are 3,4,5 -> local order 0,1,2.
    ref_b = choix.mm_pairwise(3, GROUP_B_LOCAL, initial_params=init[3:], tol=1e-12)
    assert np.allclose(merged[:3], ref_a, atol=1e-10)
    assert np.allclose(merged[3:], ref_b, atol=1e-10)


def test_package_exports():
    assert choix.connected_components is connected_components
    assert choix.UnidentifiableComparisonError is UnidentifiableComparisonError
    assert issubclass(UnidentifiableComparisonError, ValueError)


def test_error_carries_structured_diagnostics():
    """The raised error reports which components are isolated/separated."""
    # Item 6 is isolated; group SEPARATED_A (items 0..2) is one-way.
    data = SEPARATED_A + GROUP_B
    try:
        choix.mm_pairwise(7, data)
    except UnidentifiableComparisonError as exc:
        assert exc.data_kind == "pairwise"
        assert exc.separated == ((0, 1, 2),)
        assert exc.isolated == ((6,),)
    else:  # pragma: no cover - the call must raise
        raise AssertionError("expected UnidentifiableComparisonError")
