"""Compute both demotion and unanimity scores from a single complete BT profile."""

from itertools import combinations
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from votekit import RankProfile
from votekit.constants import EMPTY_SET_ID
from votekit.types import Candidate
from votekit.utils import sort_candidates_pseudo_lexicographically as sort_candidates
from voting_metrics_main_code.constants import AllowedRule
from voting_metrics_main_code.demotion_iia import (
    _build_ranking_rule,
    _demote_candidate,
    compare_demotions,
    draw_random_rankings,
)
from voting_metrics_main_code.fairness_metric import _asin_interpolation


class ProfileScores(NamedTuple):
    demotion_iia: float
    demotion_iia_winner_set: float
    ranking_um: float
    winner_set_um: float


def score_profile(
    profile: RankProfile, rule: AllowedRule, n_seats: int, *, seed: int | None = None
) -> ProfileScores:
    """Score a BT sample using its original election and one pairwise support matrix.

    Every simulated ballot is a complete permutation. Its inverse gives each candidate's
    position, so one comparison of positions per pair suffices for both unanimity scores.
    Both scores use the least supported comparison and the arcsine interpolation.

    Args:
        profile (RankProfile): Complete, strictly ranked BT ballots with integer counts.
        rule (AllowedRule): Election rule with lexicographic tie breaks or the random baseline.
        n_seats (int): Number of seats, strictly below the candidate count.
        seed (int | None, optional): Seed for the random baseline. Defaults to None.
            Both UM scores use the original ranking drawn for IIA.

    Returns:
        ProfileScores: Ranking and winner-set scores for demotion IIA and unanimity.

    Raises:
        ValueError: The profile, rule or seat count is outside the BT experiment.
    """
    candidates = sort_candidates(profile.candidates)
    size = len(candidates)
    if size < 3 or not 1 <= n_seats < size:
        raise ValueError(
            "BT scoring requires at least three candidates and 1 <= seats < candidates."
        )

    support = _tally_ballots(profile, candidates)
    total = float(profile.total_ballot_wt)

    if rule == "random":
        original, demotions = draw_random_rankings(profile, seed=seed)
    else:
        rank = _build_ranking_rule(rule, profile)
        original = rank(profile, n_seats)
        demotions = ((c, rank(_demote_candidate(profile, c), n_seats)) for c in candidates)

    iia = compare_demotions(original, demotions, n_seats)
    order = [candidates.index(c) for c in original]
    aligned = support[np.ix_(order, order)]
    ranking_min = aligned[np.triu_indices(size, 1)].min()
    committee_min = aligned[:n_seats, n_seats:].min()
    return ProfileScores(
        iia.ranking,
        iia.winner_set,
        _asin_interpolation(ranking_min / total),
        _asin_interpolation(committee_min / total),
    )


def _tally_ballots(profile: RankProfile, candidates: list[Candidate]) -> NDArray:
    """Index each BT permutation and tally the voters preferring each candidate to each other.

    Args:
        profile (RankProfile): Simulated ballots with integer weights.
        candidates (list[Candidate]): Candidate names in lexicographic tie-breaking order.

    Returns:
        NDArray: Matrix of pairwise support in candidate order.

    Raises:
        ValueError: A row is not a complete permutation or the voter counts are invalid.
    """
    size = len(candidates)
    matrix = profile.to_matrix()
    weights = matrix.voter_weight_data.weights.astype(float, copy=False)
    if profile.total_ballot_wt <= 0 or not (weights == np.floor(weights)).all():
        raise ValueError("BT samples require integer counts with positive total weight.")

    indices = {frozenset({candidate}): i for i, candidate in enumerate(candidates)}
    lookup = np.array([indices.get(tier, -1) for tier in matrix.cand_sets])
    rankings = lookup[matrix.rankings - EMPTY_SET_ID]
    if rankings.shape[1] != size or not (np.sort(rankings, axis=1) == np.arange(size)).all():
        raise ValueError("BT samples require complete strict rankings.")

    positions = np.argsort(rankings, axis=1).T.copy()
    support = np.zeros((size, size))
    total = float(profile.total_ballot_wt)
    for i, j in combinations(range(size), 2):
        support[i, j] = np.sum(weights, where=positions[i] < positions[j])
        support[j, i] = total - support[i, j]

    return support
