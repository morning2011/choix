import math
import random
import warnings
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import scipy.linalg as spl
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from scipy.stats import kendalltau, rankdata

from .typing import PairwiseData, RankingData, TiedRanking, TiedRankingData, Top1Data

SQRT2 = math.sqrt(2.0)
SQRT2PI = math.sqrt(2.0 * math.pi)


def log_transform(weights: ArrayLike) -> NDArray[np.float64]:
    """Transform weights into centered log-scale parameters."""
    params = np.log(weights)
    return params - params.mean()


def exp_transform(params: ArrayLike) -> NDArray[np.float64]:
    """Transform parameters into exp-scale weights."""
    params = np.asarray(params)
    weights = np.exp(params - np.mean(params))
    return (len(weights) / weights.sum()) * weights


def softmax(xs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Stable implementation of the softmax function."""
    ys = xs - np.max(xs)
    exps = np.exp(ys)
    return exps / exps.sum(axis=0)


def normal_cdf(x: float) -> float:
    """Normal cumulative density function."""
    # If X ~ N(0,1), returns P(X < x).
    return math.erfc(-x / SQRT2) / 2.0


def normal_pdf(x: float) -> float:
    """Normal probability density function."""
    return math.exp(-x * x / 2.0) / SQRT2PI


def inv_posdef(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Stable inverse of a positive definite matrix."""
    # See:
    # - http://www.seas.ucla.edu/~vandenbe/103/lectures/chol.pdf
    # - http://scicomp.stackexchange.com/questions/3188
    chol = np.linalg.cholesky(mat)
    ident = np.eye(mat.shape[0])
    res = solve_triangular(chol, ident, lower=True, overwrite_b=True)
    return np.transpose(res).dot(res)


def footrule_dist(
    params1: NDArray[np.float64],
    params2: NDArray[np.float64] | None = None,
) -> float:
    r"""Compute Spearman's footrule distance between two models.

    This function computes Spearman's footrule distance between the rankings
    induced by two parameter vectors. Let :math:`\sigma_i` be the rank of item
    ``i`` in the model described by ``params1``, and :math:`\tau_i` be its rank
    in the model described by ``params2``. Spearman's footrule distance is
    defined by

    .. math::

      \sum_{i=1}^N | \sigma_i - \tau_i |

    By convention, items with the lowest parameters are ranked first (i.e.,
    sorted using the natural order).

    If the argument ``params2`` is ``None``, the second model is assumed to
    rank the items by their index: item ``0`` has rank 1, item ``1`` has rank
    2, etc.

    Parameters
    ----------
    params1 : array_like
        Parameters of the first model.
    params2 : array_like, optional
        Parameters of the second model.

    Returns
    -------
    dist : float
        Spearman's footrule distance.
    """
    assert params2 is None or len(params1) == len(params2)
    ranks1 = rankdata(params1, method="average")
    if params2 is None:
        ranks2 = np.arange(1, len(params1) + 1, dtype=float)
    else:
        ranks2 = rankdata(params2, method="average")
    return np.sum(np.abs(ranks1 - ranks2))


def kendalltau_dist(
    params1: NDArray[np.float64],
    params2: NDArray[np.float64] | None = None,
) -> float:
    r"""Compute the Kendall tau distance between two models.

    This function computes the Kendall tau distance between the rankings
    induced by two parameter vectors. Let :math:`\sigma_i` be the rank of item
    ``i`` in the model described by ``params1``, and :math:`\tau_i` be its rank
    in the model described by ``params2``. The Kendall tau distance is defined
    as the number of pairwise disagreements between the two rankings, i.e.,

    .. math::

      \sum_{i=1}^N \sum_{j=1}^N
        \mathbf{1} \{ \sigma_i > \sigma_j \wedge \tau_i < \tau_j \}

    By convention, items with the lowest parameters are ranked first (i.e.,
    sorted using the natural order).

    If the argument ``params2`` is ``None``, the second model is assumed to
    rank the items by their index: item ``0`` has rank 1, item ``1`` has rank
    2, etc.

    If some values are equal within a parameter vector, all items are given a
    distinct rank, corresponding to the order in which the values occur.

    Parameters
    ----------
    params1 : array_like
        Parameters of the first model.
    params2 : array_like, optional
        Parameters of the second model.

    Returns
    -------
    dist : float
        Kendall tau distance.
    """
    assert params2 is None or len(params1) == len(params2)
    ranks1 = rankdata(params1, method="ordinal")
    if params2 is None:
        ranks2 = np.arange(1, len(params1) + 1, dtype=float)
    else:
        ranks2 = rankdata(params2, method="ordinal")
    tau, _ = kendalltau(ranks1, ranks2)
    n_items = len(params1)
    n_pairs = n_items * (n_items - 1) / 2
    return round((n_pairs - n_pairs * cast(float, tau)) / 2)


def rmse(params1: NDArray[np.float64], params2: NDArray[np.float64]) -> float:
    r"""Compute the root-mean-squared error between two models.

    Parameters
    ----------
    params1 : array_like
        Parameters of the first model.
    params2 : array_like
        Parameters of the second model.

    Returns
    -------
    error : float
        Root-mean-squared error.
    """
    assert len(params1) == len(params2)
    params1 = np.asarray(params1) - np.mean(params1)
    params2 = np.asarray(params2) - np.mean(params2)
    sqrt_n = math.sqrt(len(params1))
    return float(np.linalg.norm(params1 - params2, ord=2) / sqrt_n)


def log_likelihood_pairwise(data: PairwiseData, params: NDArray[np.float64]) -> float:
    """Compute the log-likelihood of model parameters."""
    loglik = 0
    for winner, loser in data:
        loglik -= np.logaddexp(0, -(params[winner] - params[loser]))
    return loglik


def log_likelihood_rankings(data: RankingData, params: NDArray[np.float64]) -> float:
    """Compute the log-likelihood of model parameters."""
    params = np.asarray(params)
    if _rankings_contain_tie_groups(data):
        # The data use ordered tie groups; delegate to the dedicated
        # implementation. Plain, strictly-ordered rankings keep the exact
        # code path below (and therefore the exact same numerical result).
        return log_likelihood_rankings_ties(cast(TiedRankingData, data), params)
    loglik: float = 0.0
    for ranking in data:
        for i, winner in enumerate(ranking[:-1]):
            loglik -= logsumexp(params.take(ranking[i:]) - params[winner])  # pyright: ignore[reportOperatorIssue]
    return loglik


def _is_item_id(value: Any) -> bool:
    """Return whether ``value`` is a single item identifier (an integer)."""
    return isinstance(value, (int, np.integer))


def _ranking_has_tie_groups(ranking: Any) -> bool:
    """Return whether a ranking is expressed as a sequence of tie groups.

    A strict ranking is a flat sequence of integer item identifiers. A
    ranking with ties is a sequence of blocks, where each block is itself a
    sequence of item identifiers (a tie group); a bare integer block is
    interpreted as a singleton group.
    """
    for block in ranking:
        if not _is_item_id(block):
            return True
    return False


def _rankings_contain_tie_groups(data: Any) -> bool:
    """Return whether any ranking in ``data`` uses tie groups."""
    try:
        return any(_ranking_has_tie_groups(ranking) for ranking in data)
    except TypeError:
        # ``data`` is not a sequence of rankings; let the regular code path
        # raise the appropriate error.
        return False


def _normalize_tied_ranking(ranking: Any) -> tuple[tuple[int, ...], ...]:
    """Normalize a tied ranking into an ordered tuple of tie groups.

    The accepted representations are all equivalent at runtime:

    - a nested sequence of groups, e.g. ``((0, 1), (2,), (3, 4))`` or
      ``[[0, 1], [2], {3, 4}]``;
    - a flat strict ranking ``(0, 1, 2)``, interpreted as the sequence of
      singleton groups ``((0,), (1,), (2,))``.

    The order of items *within* a group is irrelevant and is preserved only
    for deterministic iteration.
    """
    groups: list[tuple[int, ...]] = []
    for block in ranking:
        if _is_item_id(block):
            groups.append((int(block),))
        elif isinstance(block, (str, bytes)):
            raise TypeError(
                "tie groups must be sequences of integer item identifiers, "
                f"got a {type(block).__name__} block: {block!r}"
            )
        else:
            group = tuple(int(item) for item in block)
            if len(group) == 0:
                raise ValueError("tie groups must contain at least one item")
            groups.append(group)
    if len(groups) == 0:
        raise ValueError("a ranking must contain at least one group")
    return tuple(groups)


def _logaddexp_scalar(a: float, b: float) -> float:
    """Stable evaluation of ``log(exp(a) + exp(b))`` for Python floats."""
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a < b:
        a, b = b, a
    # ``b - a <= 0``; ``exp`` underflows gracefully for very large gaps.
    return a + math.log1p(math.exp(b - a))


def _log_tie_group_log_prob(log_weights: Sequence[float], log_context: float) -> float:
    r"""Log-probability of a single ordered tie group.

    Let :math:`G` be a tie group of size :math:`k`, with log-weights
    :math:`\theta_i` and weights :math:`w_i = e^{\theta_i}`. The items in
    :math:`G` are the next block of the ranking, and the later groups have
    a total weight :math:`c` (``log_context = log c``; use ``-inf`` when
    there are no later groups).

    The event is the union of all :math:`k!` internal orderings, so its
    probability is

    .. math::

       B(G; c) =
         \sum_{\pi \in \mathrm{Perm}(G)}
         \prod_{t=1}^{k}
         \frac{w_{\pi_t}}
              {c + \sum_{u=t}^{k} w_{\pi_u}}.

    A subset dynamic program computes this sum without enumerating
    permutations. For a subset :math:`S \subseteq G`, let ``f(S)`` be the
    probability of completing the block when the items in ``S`` remain to be
    selected:

    .. math::

       f(\varnothing) = 1,\qquad
       f(S) = \sum_{i \in S}
         \frac{w_i}{c + \sum_{j \in S} w_j}\, f(S \setminus \{i\}).

    The recurrence is evaluated in log space with log-sum-exp, so it is
    numerically stable and costs :math:`O(k\,2^k)` time and :math:`O(2^k)`
    memory -- independent of the :math:`k!` permutations.
    """
    theta = [float(w) for w in log_weights]
    k = len(theta)
    n_masks = 1 << k
    # log(sum_{i in mask} exp(theta_i)) for every subset mask.
    log_weight_sum: list[float] = [-math.inf] * n_masks
    # log f(mask); log f(0) = 0.
    log_prob: list[float] = [-math.inf] * n_masks
    log_prob[0] = 0.0
    for mask in range(1, n_masks):
        lowest_bit = mask & -mask
        i = lowest_bit.bit_length() - 1
        previous = mask ^ lowest_bit
        log_weight_sum[mask] = _logaddexp_scalar(theta[i], log_weight_sum[previous])
        # log(c + sum_{j in mask} w_j), common denominator for all
        # transitions out of this state.
        log_denominator = _logaddexp_scalar(log_context, log_weight_sum[mask])
        accumulated = -math.inf
        bits = mask
        while bits:
            bit = bits & -bits
            j = bit.bit_length() - 1
            submask = mask ^ bit
            # log( w_j / (c + W(mask)) * f(mask without j) )
            term = theta[j] - log_denominator + log_prob[submask]
            accumulated = _logaddexp_scalar(accumulated, term)
            bits ^= bit
        log_prob[mask] = accumulated
    return log_prob[n_masks - 1]


def _log_likelihood_tied_ranking(ranking: Any, params_arr: NDArray[np.float64]) -> float:
    """Log-probability of a single tied ranking (one ordered group sequence)."""
    groups = _normalize_tied_ranking(ranking)
    contributions: list[float] = []
    # Log-weight of all items in groups strictly after the current one.
    log_context = -math.inf
    for group in reversed(groups):
        log_weights = [float(params_arr[item]) for item in group]
        contributions.append(_log_tie_group_log_prob(log_weights, log_context))
        # The current group becomes part of the context for the preceding groups.
        group_log_weight = -math.inf
        for theta in log_weights:
            group_log_weight = _logaddexp_scalar(group_log_weight, theta)
        log_context = _logaddexp_scalar(log_context, group_log_weight)
    return math.fsum(contributions)


def _coerce_tied_ranking_data(data: Any) -> tuple[Any, ...]:
    """Normalize the outer ``data`` argument to a tuple of rankings.

    The library convention is ``data`` = sequence of observations. As a
    convenience, a single *flat* strict ranking (a sequence of integer item
    identifiers) passed without the outer wrapping sequence is accepted and
    treated as one observation. A single grouped ranking such as
    ``((0, 1), (2,))`` is ambiguous with a sequence of two strict rankings
    and is therefore interpreted as data (use
    :func:`log_likelihood_tied_ranking` for a single grouped event).
    """
    if isinstance(data, (str, bytes)):
        raise TypeError("data must be a sequence of rankings, not a string")
    try:
        items = tuple(data)
    except TypeError as exc:
        raise TypeError("data must be a sequence of tied rankings") from exc
    if items and _is_item_id(items[0]):
        # ``data`` is a bare flat ranking, e.g. ``(0, 1, 2)``.
        return (items,)
    return items


def log_likelihood_rankings_ties(data: TiedRankingData, params: ArrayLike) -> float:
    r"""Compute the log-likelihood of rankings with ordered tie groups.

    This is the tie-aware counterpart of :func:`log_likelihood_rankings`.
    Each observation is an *ordered* sequence of tie groups: within a group
    the items are tied (no ordering relation), while groups are strictly
    ordered from most-preferred to least-preferred. For example::

        data = [((0, 1), (2,), (3, 4))]

    represents one observation in which items ``0`` and ``1`` occupy the
    first two positions in either order, item ``2`` is third, and items
    ``3`` and ``4`` occupy the last two positions in either order. Groups
    may contain any number of items -- a group of 12 items is handled in
    :math:`O(12 \cdot 2^{12})` operations, without enumerating the
    :math:`12!` internal permutations.

    Under the Plackett--Luce model, the probability of a tied ranking is the
    total probability of all strict rankings compatible with the group
    order (i.e. all orderings of the items inside each group). The returned
    value is the logarithm of this event probability, summed over all
    observations. It is invariant to the order in which items are listed
    within a group and to adding a constant to every parameter (which only
    changes the reference zero of the preference scale). When every group is
    a singleton, the result is identical to
    :func:`log_likelihood_rankings`.

    A flat strict ranking such as ``(0, 1, 2)`` (passed as a single
    observation or wrapped in the data sequence) is accepted and is treated
    as the sequence of singleton groups ``((0,), (1,), (2,))``.

    Parameters
    ----------
    data :
        Sequence of tied rankings. Each tied ranking is a sequence of
        groups, and each group is a sequence of integer item identifiers.
        Item identifiers follow the same convention as elsewhere in
        ``choix`` (consecutive integers from ``0`` to ``n_items - 1``).
    params : array_like
        Model parameters on the log scale :math:`\theta` (the exponential of
        the weights).

    Returns
    -------
    loglik : float
        Total log-probability of the observed tied-ranking events.
    """
    params_arr = np.asarray(params, dtype=np.float64)
    return math.fsum(
        _log_likelihood_tied_ranking(ranking, params_arr)
        for ranking in _coerce_tied_ranking_data(data)
    )


def log_likelihood_tied_ranking(ranking: TiedRanking, params: ArrayLike) -> float:
    r"""Log-probability of a single ranking with ordered tie groups.

    This is the one-observation counterpart of
    :func:`log_likelihood_rankings_ties`: ``ranking`` is a sequence of tie
    groups, e.g. ``((0, 1), (2,), (3, 4))``. See
    :func:`log_likelihood_rankings_ties` for the model and numerical
    details.
    """
    params_arr = np.asarray(params, dtype=np.float64)
    return _log_likelihood_tied_ranking(ranking, params_arr)


# Descriptive aliases for the tied-ranking likelihood.
log_likelihood_tied_rankings = log_likelihood_rankings_ties
log_likelihood_rankings_with_ties = log_likelihood_rankings_ties
log_likelihood_ties = log_likelihood_rankings_ties
log_likelihood_ranking_ties = log_likelihood_tied_ranking


def log_likelihood_top1(data: Top1Data, params: NDArray[np.float64]) -> float:
    """Compute the log-likelihood of model parameters."""
    loglik: float = 0.0
    params = np.asarray(params)
    for winner, losers in data:
        idx = np.append(winner, losers)
        loglik -= logsumexp(params.take(idx) - params[winner])  # pyright: ignore[reportOperatorIssue]
    return loglik


def log_likelihood_network(
    digraph: Any,
    traffic_in: Sequence,
    traffic_out: Sequence,
    params: NDArray[np.float64],
    weight: str | None = None,
) -> float:
    """
    Compute the log-likelihood of model parameters.

    If ``weight`` is not ``None``, the log-likelihood is correct only up to a
    constant (independent of the parameters).
    """
    loglik: float = 0.0
    for i in range(len(traffic_in)):
        loglik += traffic_in[i] * params[i]
        if digraph.out_degree(i) > 0:
            neighbors = list(digraph.successors(i))
            if weight is None:
                loglik -= traffic_out[i] * logsumexp(params.take(neighbors))
            else:
                weights = [digraph[i][j][weight] for j in neighbors]
                loglik -= traffic_out[i] * logsumexp(params.take(neighbors), b=weights)
    return loglik


def statdist(generator: ArrayLike) -> NDArray[np.float64]:
    """Compute the stationary distribution of a Markov chain.

    Parameters
    ----------
    generator : array_like
        Infinitesimal generator matrix of the Markov chain.

    Returns
    -------
    dist : numpy.ndarray
        The unnormalized stationary distribution of the Markov chain.

    Raises
    ------
    ValueError
        If the Markov chain does not have a unique stationary distribution.
    """
    generator = np.asarray(generator)
    n = generator.shape[0]
    with warnings.catch_warnings():
        # The LU decomposition raises a warning when the generator matrix is
        # singular (which it, by construction, is!).
        warnings.filterwarnings("ignore")
        lu, piv = spl.lu_factor(generator.T, check_finite=False)
    # The last row contains 0's only.
    left = lu[:-1, :-1]
    right = -lu[:-1, -1]
    # Solves system `left * x = right`. Assumes that `left` is
    # upper-triangular (ignores lower triangle).
    try:
        res = spl.solve_triangular(left, right, check_finite=False)
    except:  # noqa: E722
        # Ideally we would like to catch `spl.LinAlgError` only, but there seems
        # to be a bug in scipy, in the code that raises the LinAlgError (!!).
        raise ValueError(
            "stationary distribution could not be computed. "
            "Perhaps the Markov chain has more than one absorbing class?"
        )
    res = np.append(res, 1.0)
    return (n / res.sum()) * res


def generate_params(
    n_items: int, interval: float = 5.0, ordered: bool = False
) -> NDArray[np.float64]:
    r"""Generate random model parameters.

    This function samples a parameter independently and uniformly for each
    item. ``interval`` defines the width of the uniform distribution.

    Parameters
    ----------
    n_items : int
        Number of distinct items.
    interval : float
        Sampling interval.
    ordered : bool, optional
        If true, the parameters are ordered from lowest to highest.

    Returns
    -------
    params : numpy.ndarray
       Model parameters.
    """
    params = np.random.uniform(low=0, high=interval, size=n_items)
    if ordered:
        params.sort()
    return params - params.mean()


def generate_pairwise(params: ArrayLike, n_comparisons: int = 10) -> PairwiseData:
    """Generate pairwise comparisons from a Bradley--Terry model.

    This function samples comparisons pairs independently and uniformly at
    random over the ``len(params)`` choose 2 possibilities, and samples the
    corresponding comparison outcomes from a Bradley--Terry model parametrized
    by ``params``.

    Parameters
    ----------
    params : array_like
        Model parameters.
    n_comparisons : int
        Number of comparisons to be returned.

    Returns
    -------
    data : list of (int, int)
       Pairwise-comparison samples (see :ref:`data-pairwise`).
    """
    params = np.asarray(params)
    n = len(params)
    items = tuple(range(n))
    data = list()
    for _ in range(n_comparisons):
        # Pick the pair uniformly at random.
        a, b = random.sample(items, 2)
        if compare((a, b), params) == a:
            data.append((a, b))
        else:
            data.append((b, a))
    return tuple(data)


def generate_rankings(params: ArrayLike, n_rankings: int, size: int = 3) -> RankingData:
    """Generate rankings according to a Plackett--Luce model.

    This function samples subsets of items (of size ``size``) independently and
    uniformly at random, and samples the correspoding partial ranking from a
    Plackett--Luce model parametrized by ``params``.

    Parameters
    ----------
    params : array_like
        Model parameters.
    n_rankings : int
        Number of rankings to generate.
    size : int, optional
        Number of items to include in each ranking.

    Returns
    -------
    data : list of numpy.ndarray
        A list of (partial) rankings generated according to a Plackett--Luce
        model with the specified model parameters.
    """
    params = np.asarray(params)
    n = len(params)
    items = tuple(range(n))
    data = list()
    for _ in range(n_rankings):
        # Pick the alternatives uniformly at random.
        alts = random.sample(items, size)
        ranking = compare(alts, params, rank=True)
        data.append(ranking)
    return tuple(data)


def compare(items: Sequence[int], params: ArrayLike, rank: bool = False) -> int | NDArray[np.int64]:
    """Generate a comparison outcome that follows Luce's axiom.

    This function samples an outcome for the comparison of a subset of items,
    from a model parametrized by ``params``. If ``rank`` is True, it returns a
    ranking over the items, otherwise it returns a single item.

    Parameters
    ----------
    items : list
        Subset of items to compare.
    params : array_like
        Model parameters.
    rank : bool, optional
        If true, returns a ranking over the items instead of a single item.

    Returns
    -------
    outcome : int or list of int
        The chosen item, or a ranking over ``items``.
    """
    probs = probabilities(items, params)
    if rank:
        return np.random.choice(items, size=len(items), replace=False, p=probs)
    else:
        return np.random.choice(items, p=probs)


def probabilities(items: Sequence[int], params: ArrayLike) -> NDArray[np.float64]:
    """Compute the comparison outcome probabilities given a subset of items.

    This function computes, for each item in ``items``, the probability that it
    would win (i.e., be chosen) in a comparison involving the items, given
    model parameters.

    Parameters
    ----------
    items : list
        Subset of items to compare.
    params : array_like
        Model parameters.

    Returns
    -------
    probs : numpy.ndarray
        A probability distribution over ``items``.
    """
    params = np.asarray(params)
    return softmax(params.take(items))
