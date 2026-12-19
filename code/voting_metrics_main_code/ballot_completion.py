"""Prepare ranked ballots for positional scoring and rules that require complete orders."""

import numpy as np
from votekit import RankProfile
from votekit.constants import END_OF_RANKING_SET
from votekit.pref_profile.profile_matrix import RankMatrix


def complete_profile(profile: RankProfile, *, group: bool = False) -> RankProfile:
    """Give omitted candidates a shared last rank on each ballot with positive weight.

    A ballot listing only A among A, B, and C expresses the same preferences as A > {B, C}.
    In either representation, demoting C breaks the tie and gives A > B > C. If the ballot
    already lists A > B, the only omitted candidate, C, occupies last place alone.

    Args:
        profile (RankProfile): Weighted ballots on the original candidate set.
        group (bool, optional): Combine equivalent rankings, summing their weights and merging
            voter sets. Defaults to False to preserve individual ballot rows.

    Returns:
        RankProfile: Complete weak orders on the original candidate set. The maximum ranking
            length equals the candidate count because a tie spans one position per candidate.

    Raises:
        ValueError: A ballot repeats a candidate or no weight is positive.
    """
    if group and profile.max_ranking_length:
        # Work once per distinct ranking. A shallow copy drops the source indices tracked
        # by CleanedRankProfile, which no longer identify individual rows after grouping.
        profile = profile.copy().group_ballots()

    matrix = profile.to_matrix()
    weights = matrix.voter_weight_data.weights
    if not (weights > 0).any():
        raise ValueError("Voting rules require positive ballot weight.")

    # Most simulated profiles already consist of complete permutations.
    ranks = matrix.rankings
    if (
        ranks.shape[1] == len(profile.candidates)
        and (weights > 0).all()
        and (ranks >= 0).all()
        and not matrix.has_ties().any()
        and (np.diff(np.sort(ranks, axis=1), axis=1) > 0).all()
    ):
        return profile

    # An implicit bottom rank and an explicit one can coincide only after completion.
    return profile.transform(_CompleteBallots(), group_ballots=group)


class _CompleteBallots:
    """Append one rank containing the candidates missing from each weak ballot."""

    def transform_matrix(self, matrix: RankMatrix, rng: np.random.Generator) -> RankMatrix:
        """Preserve voter sets and weights while giving every candidate a position."""
        matrix = matrix.apply_mask(matrix.voter_weight_data.weights > 0)
        candidates = frozenset(matrix.candidates)
        ranks = np.full((len(matrix), len(candidates)), END_OF_RANKING_SET, dtype=object)
        for index in range(len(matrix)):
            tiers = tuple(tier for tier in matrix.get_ranking(index) if tier)
            omitted = candidates.difference(*tiers)
            if sum(map(len, tiers)) + len(omitted) != len(candidates):
                raise ValueError("A candidate appears in more than one ballot rank.")

            ranks[index, : len(tiers)] = tiers
            if omitted:
                ranks[index, len(tiers)] = omitted

        return RankMatrix.from_array(
            ranks,
            voter_weight_data=matrix.voter_weight_data,
            ranking_columns=[f"Ranking_{i + 1}" for i in range(len(candidates))],
            candidates=matrix.candidates,
        )
