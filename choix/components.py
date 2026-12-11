"""Connected-component support for comparison data.

Comparison records (pairwise outcomes, partial rankings or top-1 choices)
define a graph whose vertices are items. Two items are connected when they
appear together in at least one observation (for a ranking or a top-1 list, all
the alternatives of the same observation form a hyperedge). When this graph is
disconnected, the likelihood factorizes independently over its connected
components: each component has its own, arbitrary scale gauge, and no
observation relates the strengths of items belonging to different
components.

The helpers in this module split a dataset into its connected components,
remap item indices to contiguous local indices, and drive a single-component
fitting routine on each part before reassembling a full-length parameter
vector. This makes the result for every component identical (up to the
irrelevant additive gauge) to fitting that component in isolation.

For unregularized (maximum-likelihood, ``alpha == 0``) fits, a component admits
a finite parameter estimate only when the directed graph of observed outcomes
is strongly connected: an arc ``w -> l`` means that ``w`` was observed chosen
over ``l`` (a pairwise win, an earlier position in a ranking, or the winner of
a top-1 list). If some cut of a component has outcome arcs in only one
direction -- the one-way/separated case, e.g. a transitive chain -- the
ML strengths diverge to +/- infinity. An item that never appears in any
observation has no evidence at all. Both situations raise
:class:`UnidentifiableComparisonError` with an explicit explanation.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from .typing import PairwiseData, RankingData, Top1Data

DataKind = Literal["pairwise", "rankings", "top1", "dense"]

FitOne = Callable[[int, Any, NDArray[np.float64] | None], NDArray[np.float64]]


class UnidentifiableComparisonError(ValueError):
    """No finite unregularized strength estimate exists for some component.

    This is a :class:`ValueError` raised when comparison data cannot identify
    finite model parameters: either an item has no comparison evidence, or a
    connected comparison component has one-way (separated) outcomes so that
    the maximum-likelihood parameters diverge. A regularized fit (``alpha > 0``)
    is still well-defined in these cases.

    Attributes
    ----------
    isolated : tuple of tuple of int
        Singleton components (items that never appear in a record).
    separated : tuple of tuple of int
        Components whose directed outcome graph is not strongly connected.
    data_kind : str
        The kind of comparison data (``"pairwise"``, ``"rankings"``,
        ``"top1"`` or ``"dense"``).
    """

    def __init__(
        self,
        message: str,
        *,
        isolated: Sequence[tuple[int, ...]] = (),
        separated: Sequence[tuple[int, ...]] = (),
        data_kind: DataKind = "pairwise",
    ) -> None:
        super().__init__(message)
        self.isolated = tuple(isolated)
        self.separated = tuple(separated)
        self.data_kind = data_kind


class _DSU:
    """Minimal disjoint-set union structure."""

    __slots__ = ("parent", "size")

    def __init__(self, n_items: int) -> None:
        self.parent = list(range(n_items))
        self.size = [1] * n_items

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


@dataclass(frozen=True)
class Component:
    """A connected component of the comparison graph.

    Attributes
    ----------
    items : tuple of int
        Global item indices in the component, sorted in ascending order.
        Local indices ``0 .. n_items-1`` follow this order, i.e. the global
        index ``items[k]`` corresponds to local index ``k``.
    local_index : dict
        Mapping from global item index to its contiguous local index.
    """

    items: tuple[int, ...]
    local_index: dict[int, int]

    @property
    def n_items(self) -> int:
        return len(self.items)

    def local(self, global_item: int) -> int:
        return self.local_index[global_item]


@dataclass(frozen=True)
class ComponentSplit:
    """One component together with its remapped, component-local data.

    Attributes
    ----------
    component : Component
        The component's items and global-to-local mapping.
    data : object
        The records belonging to the component, with item indices remapped to
        the component-local ``0 .. n_items-1`` range, in the same data format
        as the original dataset.
    record_indices : tuple of int
        Indices of the component's records in the original data sequence
        (empty for dense matrices).
    arcs : tuple of (int, int)
        Dominance arcs (winner/chosen item -> loser/alternatives) expressed
        with global item indices, used for identifiability checks.
    """

    component: Component
    data: Any
    record_indices: tuple[int, ...]
    arcs: tuple[tuple[int, int], ...]


def _check_index(item: int, n_items: int, record_index: int) -> None:
    if not isinstance(item, (int, np.integer)) or item < 0 or item >= n_items:
        raise ValueError(
            f"item index {item!r} in record {record_index} is outside the "
            f"valid range 0..{n_items - 1} (n_items={n_items})."
        )


def _make_component(items: Sequence[int]) -> Component:
    ordered = tuple(sorted(int(i) for i in items))
    return Component(items=ordered, local_index={g: k for k, g in enumerate(ordered)})


def _group_components(n_items: int, dsu: _DSU) -> list[list[int]]:
    groups: dict[int, list[int]] = {}
    for item in range(n_items):
        root = dsu.find(item)
        groups.setdefault(root, []).append(item)
    # Sort components by their smallest item so output ordering is stable and
    # independent of union-find root labels.
    return [groups[root] for root in sorted(groups, key=lambda r: min(groups[r]))]


def split_pairwise(n_items: int, data: PairwiseData) -> list[ComponentSplit]:
    """Split pairwise data into connected components with local indices."""
    records = list(data)
    dsu = _DSU(n_items)
    arcs: list[tuple[int, int]] = []
    for rec_idx, (winner, loser) in enumerate(records):
        _check_index(winner, n_items, rec_idx)
        _check_index(loser, n_items, rec_idx)
        dsu.union(winner, loser)
        arcs.append((int(winner), int(loser)))

    splits: list[ComponentSplit] = []
    for group in _group_components(n_items, dsu):
        component = _make_component(group)
        local_records: list[tuple[int, int]] = []
        record_indices: list[int] = []
        component_arcs: list[tuple[int, int]] = []
        for rec_idx, (winner, loser) in enumerate(records):
            winner = int(winner)
            if winner not in component.local_index:
                continue
            local_records.append((component.local(winner), component.local(int(loser))))
            record_indices.append(rec_idx)
            component_arcs.append((winner, int(loser)))
        splits.append(
            ComponentSplit(
                component=component,
                data=tuple(local_records),
                record_indices=tuple(record_indices),
                arcs=tuple(component_arcs),
            )
        )
    return splits


def split_rankings(n_items: int, data: RankingData) -> list[ComponentSplit]:
    """Split ranking data into connected components with local indices."""
    records = [tuple(int(i) for i in ranking) for ranking in data]
    dsu = _DSU(n_items)
    for rec_idx, ranking in enumerate(records):
        for pos, item in enumerate(ranking):
            _check_index(item, n_items, rec_idx)
            if pos > 0:
                dsu.union(ranking[0], item)

    splits: list[ComponentSplit] = []
    for group in _group_components(n_items, dsu):
        component = _make_component(group)
        local_records: list[tuple[int, ...]] = []
        record_indices: list[int] = []
        component_arcs: list[tuple[int, int]] = []
        for rec_idx, ranking in enumerate(records):
            if not ranking or ranking[0] not in component.local_index:
                continue
            local_records.append(tuple(component.local(item) for item in ranking))
            record_indices.append(rec_idx)
            # Every earlier item is observed above every later item.
            for i in range(len(ranking)):
                for j in range(i + 1, len(ranking)):
                    component_arcs.append((ranking[i], ranking[j]))
        splits.append(
            ComponentSplit(
                component=component,
                data=tuple(local_records),
                record_indices=tuple(record_indices),
                arcs=tuple(component_arcs),
            )
        )
    return splits


def split_top1(n_items: int, data: Top1Data) -> list[ComponentSplit]:
    """Split top-1 data into connected components with local indices."""
    records = [(int(winner), tuple(int(x) for x in losers)) for winner, losers in data]
    dsu = _DSU(n_items)
    for rec_idx, (winner, losers) in enumerate(records):
        _check_index(winner, n_items, rec_idx)
        for loser in losers:
            _check_index(loser, n_items, rec_idx)
            dsu.union(winner, loser)

    splits: list[ComponentSplit] = []
    for group in _group_components(n_items, dsu):
        component = _make_component(group)
        local_records: list[tuple[int, tuple[int, ...]]] = []
        record_indices: list[int] = []
        component_arcs: list[tuple[int, int]] = []
        for rec_idx, (winner, losers) in enumerate(records):
            if winner not in component.local_index:
                continue
            local_records.append(
                (component.local(winner), tuple(component.local(loser) for loser in losers))
            )
            record_indices.append(rec_idx)
            for loser in losers:
                component_arcs.append((winner, loser))
        splits.append(
            ComponentSplit(
                component=component,
                data=tuple(local_records),
                record_indices=tuple(record_indices),
                arcs=tuple(component_arcs),
            )
        )
    return splits


def split_dense(comp_mat: NDArray[np.float64]) -> list[ComponentSplit]:
    """Split a dense pairwise win-count matrix into connected components."""
    mat = np.asarray(comp_mat)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("comp_mat must be a square 2D array.")
    n_items = mat.shape[0]
    dsu = _DSU(n_items)
    arcs: list[tuple[int, int]] = []
    winners, losers = np.nonzero(mat > 0)
    for winner, loser in zip(winners.tolist(), losers.tolist(), strict=True):
        if winner == loser:
            continue
        dsu.union(winner, loser)
        arcs.append((winner, loser))

    splits: list[ComponentSplit] = []
    for group in _group_components(n_items, dsu):
        component = _make_component(group)
        items = list(component.items)
        local_mat = mat[np.ix_(items, items)]
        component_arcs = tuple(
            (winner, loser) for winner, loser in arcs if winner in component.local_index
        )
        splits.append(
            ComponentSplit(
                component=component,
                data=local_mat,
                record_indices=(),
                arcs=component_arcs,
            )
        )
    return splits


_SPLITTERS: dict[DataKind, Callable[..., list[ComponentSplit]]] = {
    "pairwise": split_pairwise,
    "rankings": split_rankings,
    "top1": split_top1,
    "dense": split_dense,
}


def connected_components(
    n_items: int,
    data: PairwiseData | RankingData | Top1Data,
    kind: Literal["pairwise", "rankings", "top1"] = "pairwise",
) -> tuple[tuple[int, ...], ...]:
    """Return the connected components of comparison data.

    Parameters
    ----------
    n_items : int
        Number of distinct items (indices ``0 .. n_items-1``).
    data :
        Comparison data in the format expected by the fitting functions
        (pairwise, rankings or top-1).
    kind : str
        Data type: ``"pairwise"`` (default), ``"rankings"`` or ``"top1"``.

    Returns
    -------
    components : tuple of tuples
        One tuple per connected component, containing its global item indices
        sorted in ascending order. Items that never appear in a record are
        returned as singleton components. Components are ordered by their
        smallest item index.
    """
    splits = _SPLITTERS[kind](n_items, data)  # type: ignore[arg-type]
    return tuple(split.component.items for split in splits)


def _reaches_all(start: int, adjacency: dict[int, set[int]], vertices: set[int]) -> bool:
    seen = {start}
    stack = [start]
    while stack:
        node = stack.pop()
        for neighbor in adjacency.get(node, ()):  # pragma: no branch - always present
            if neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    return seen == vertices


def _is_strongly_connected(items: tuple[int, ...], arcs: Sequence[tuple[int, int]]) -> bool:
    vertices = set(items)
    adjacency: dict[int, set[int]] = {item: set() for item in items}
    reverse: dict[int, set[int]] = {item: set() for item in items}
    for winner, loser in arcs:
        if winner in vertices and loser in vertices:
            adjacency[winner].add(loser)
            reverse[loser].add(winner)
    start = items[0]
    return _reaches_all(start, adjacency, vertices) and _reaches_all(start, reverse, vertices)


def check_finite_identifiability(splits: Sequence[ComponentSplit], kind: DataKind) -> None:
    """Raise :class:`UnidentifiableComparisonError` for non-finite ML data.

    Every component must either contain at least two items whose directed
    outcome graph is strongly connected. Singleton components are items with
    no comparison evidence; non-strongly-connected components are one-way
    (separated) structures for which the unregularized MLE is infinite.
    """
    isolated: list[tuple[int, ...]] = []
    separated: list[tuple[int, ...]] = []
    for split in splits:
        items = split.component.items
        if len(items) == 1:
            isolated.append(items)
        elif not _is_strongly_connected(items, split.arcs):
            separated.append(items)

    if not isolated and not separated:
        return

    messages: list[str] = []
    if isolated:
        listing = ", ".join(str(comp[0]) for comp in isolated)
        messages.append(
            f"{len(isolated)} item(s) have no comparison evidence and therefore "
            f"no identifiable finite strength: [{listing}]. Every item must appear "
            "in at least one comparison record."
        )
    if separated:
        listing = "; ".join("(" + ", ".join(str(i) for i in comp) + ")" for comp in separated)
        messages.append(
            f"{len(separated)} comparison component(s) have one-way/separated outcomes "
            f"whose directed win graph is not strongly connected: {listing}. For such "
            "data the unregularized maximum-likelihood strengths diverge to +/- "
            "infinity (e.g. a transitive chain in which some item never loses or "
            "never wins). Add comparisons that provide outcome arcs in both directions "
            "across every cut (close the cycle), or fit a regularized model with "
            "alpha > 0."
        )
    raise UnidentifiableComparisonError(
        "Disconnected comparison data contains components without a finite "
        f"identifiable ML estimate (data kind: {kind}). " + " ".join(messages),
        isolated=isolated,
        separated=separated,
        data_kind=kind,
    )


def fit_components(
    n_items: int,
    data: Any,
    kind: DataKind,
    fit_one: FitOne,
    *,
    alpha: float = 0.0,
    initial_params: NDArray[np.float64] | Sequence[float] | None = None,
) -> NDArray[np.float64]:
    """Fit each connected component independently and reassemble parameters.

    Parameters
    ----------
    n_items : int
        Total number of items (global indices ``0 .. n_items-1``).
    data :
        Comparison data in the format corresponding to ``kind``.
    kind : str
        One of ``"pairwise"``, ``"rankings"``, ``"top1"`` or ``"dense"``.
    fit_one : callable
        A single-component fitter with signature
        ``fit_one(n_local, local_data, initial_local) -> params``. It receives
        contiguous local indices and the remapped records.
    alpha : float, optional
        Regularization strength. When ``alpha == 0`` (the unregularized ML
        mode), :func:`check_finite_identifiability` is run and raises for
        isolated or separated components. With ``alpha > 0`` the regularized
        estimate is finite and no structural check is enforced.
    initial_params : array_like, optional
        Global initial parameters; slices are passed to each component in its
        local index order.

    Returns
    -------
    params : numpy.ndarray
        Full-length parameter vector. Each component's slice is exactly the
        parameter vector returned by ``fit_one`` on that component's local
        data (up to the component's own additive gauge, which is irrelevant
        for within-component choice probabilities).
    """
    splitter = _SPLITTERS[kind]
    if kind == "dense":
        splits = splitter(data)  # type: ignore[operator]
        n_items = int(np.asarray(data).shape[0])
    else:
        splits = splitter(n_items, data)  # type: ignore[operator]

    if alpha == 0.0:
        check_finite_identifiability(splits, kind)

    init_array: NDArray[np.float64] | None = None
    if initial_params is not None:
        init_array = np.asarray(initial_params, dtype=np.float64)

    params = np.empty(n_items, dtype=np.float64)
    for split in splits:
        items = list(split.component.items)
        init_local = None if init_array is None else init_array[items]
        local_params = fit_one(split.component.n_items, split.data, init_local)
        params[items] = np.asarray(local_params, dtype=np.float64)
    return params
