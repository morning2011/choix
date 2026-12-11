from collections.abc import Sequence

PairwiseData = Sequence[tuple[int, int]]
RankingData = Sequence[tuple[int, ...]]
Top1Data = Sequence[tuple[int, tuple[int, ...]]]

# A tie group is an unordered collection of item identifiers that are
# observed as tied with one another.
TieGroup = Sequence[int]
# A tied ranking is an ordered sequence of tie groups, from most-preferred
# to least-preferred. Within each group there is no ordering relation;
# consecutive groups are strictly ordered.
TiedRanking = Sequence[TieGroup]
TiedRankingData = Sequence[TiedRanking]
