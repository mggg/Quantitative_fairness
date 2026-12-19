"""Fixed-candidate IIA under strict-bottom demotion."""

import random
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from math import comb, fsum

import numpy as np
from votekit import RankProfile
from votekit.constants import EMPTY_SET_ID, END_OF_RANKING_ID
from votekit.pref_profile.profile_matrix import RankMatrix
from votekit.types import Candidate
from votekit.utils import score_dict_from_score_vector
from votekit.utils import sort_candidates_pseudo_lexicographically as sort_candidates

from voting_metrics_main_code.ballot_completion import complete_profile
from voting_metrics_main_code.constants import AllowedRule
from voting_metrics_main_code.fairness_metric import kendall_tau_distance
from voting_metrics_main_code.voting_rules import (
    _preserve_pairwise_margins,
    build_voting_rule,
    random_candidate_order,
)


@dataclass(frozen=True)
class DemotionScores:
    """Agreement with the original election averaged over single-candidate demotions.

    Attributes:
        ranking (float): Mean fraction of pairs of surviving candidates whose relative order stays
            the same.
        winner_set (float): Mean fraction of surviving winners retained, excluding demotions that
            leave no original winner to compare.
    """

    ranking: float
    winner_set: float


def score_demotion_iia(
    profile: RankProfile,
    voting_rule: AllowedRule | Callable[[RankProfile, int], Sequence[Candidate]],
    n_seats: int,
    *,
    seed: int | None = None,
) -> DemotionScores:
    """Measure agreement between the original election and each election after demotion.

    Each demotion moves one candidate strictly below all others on every ballot. We run the
    election with the original candidate set and seat count, then exclude the demoted candidate
    from both rankings to compare the outcomes.

    Args:
        profile (RankProfile): Weighted ballots on at least three candidates. Zero-weight ballots
            do not contribute to the election.
        voting_rule (AllowedRule | Callable): Name of a voting rule or a function that
            takes a profile of complete weak orders and a seat count and returns a strict ranking
            of all candidates. Deterministic rules break electoral ties lexicographically.
        n_seats (int): Committee size, from one through the number of candidates minus one.
        seed (int | None, optional): Seed for the random baseline, which draws a fresh ranking
            for each demotion. Defaults to None. Deterministic rules ignore this argument.

    Returns:
        DemotionScores: Ranking and winner-set scores, each between zero and one. One indicates
            agreement for every comparison contributing to that score.

    Raises:
        ValueError: The candidate or seat count is outside the allowed range, an individual weight
            or the total is nonfinite, no weight is positive, or a ballot repeats a candidate.
            Also raised for unsupported rules, invalid output rankings, or contests
            outside the limits described in `DemotionSTV`.
    """
    candidates = profile.candidates
    if len(candidates) < 3 or not 1 <= n_seats < len(candidates):
        raise ValueError(
            "Demotion IIA requires at least three candidates and 1 <= seats < candidates."
        )

    original = complete_profile(profile, group=not callable(voting_rule))
    if voting_rule == "random":
        original_order, draws = draw_random_rankings(original, seed=seed)
        return compare_demotions(original_order, draws, n_seats)

    rank = voting_rule if callable(voting_rule) else _build_ranking_rule(voting_rule, original)
    original_order = _evaluate_ranking(rank, original, n_seats)
    demotions = (
        (candidate, _evaluate_ranking(rank, _demote_candidate(original, candidate), n_seats))
        for candidate in candidates
    )
    return compare_demotions(original_order, demotions, n_seats)


def draw_random_rankings(
    profile: RankProfile, *, seed: int | None = None
) -> tuple[tuple[Candidate, ...], Iterator[tuple[Candidate, list[Candidate]]]]:
    """Draw one original ranking and an independent ranking for each demotion.

    Every candidate appears on every completed ballot. Demotion leaves this set unchanged,
    so the random rule can draw each ranking from the original profile. Both IIA scores use
    the same draws and exclude the demoted candidate only when comparing the rankings.

    Args:
        profile (RankProfile): Complete weak orders on the full candidate set.
        seed (int | None, optional): Seed for the local random stream. Defaults to None.

    Returns:
        tuple: Original ranking and candidate-ranking pairs in lexicographic candidate order.
    """
    rng = random.Random(seed)
    original = tuple(random_candidate_order(profile, rng=rng))

    demotions = (
        (candidate, random_candidate_order(profile, rng=rng))
        for candidate in sort_candidates(profile.candidates)
    )
    return original, demotions


def compare_demotions(
    original_order: Sequence[Candidate],
    demotions: Iterable[tuple[Candidate, Sequence[Candidate]]],
    n_seats: int,
) -> DemotionScores:
    """Compare survivor rankings and committees after each candidate is demoted.

    Args:
        original_order (Sequence[Candidate]): Strict election order before demotion.
        demotions (Iterable[tuple[Candidate, Sequence[Candidate]]]): Each candidate paired with the new
            election order. The demoted candidate may already be excluded.
        n_seats (int): Number of winners in the original election.

    Returns:
        DemotionScores: Mean pairwise agreement and retention among surviving winners.
    """
    winners = set(original_order[:n_seats])

    reversals = 0
    retention = []
    for candidate, new_order in demotions:
        survivors_before = [c for c in original_order if c != candidate]
        survivors_after = [c for c in new_order if c != candidate]
        reversals += kendall_tau_distance(survivors_before, survivors_after)

        surviving_winners = winners - {candidate}
        if surviving_winners:
            seats = len(surviving_winners)
            retained = surviving_winners.intersection(survivors_after[:seats])
            retention.append(len(retained) / seats)

    comparisons = len(original_order) * comb(len(original_order) - 1, 2)
    return DemotionScores(1 - reversals / comparisons, fsum(retention) / len(retention))


def _demote_candidate(profile: RankProfile, candidate: Candidate) -> RankProfile:
    """Demote one candidate while preserving every comparison among the others.

    On the completed ballot A > {B, C, D}, demoting B yields A > {C, D} > B. Demoting A instead
    leaves the entire tie intact and yields {B, C, D} > A.

    Args:
        profile (RankProfile): Complete weak orders on the original candidate set.
        candidate (Candidate): Candidate to demote.

    Returns:
        RankProfile: Ballots with the candidate alone in last place. Weights, voter sets, and the
            full candidate set are preserved.
    """
    return profile.transform(_DemoteCandidate(candidate), group_ballots=False)


@dataclass(frozen=True)
class _DemoteCandidate:
    candidate: Candidate

    def transform_matrix(self, matrix: RankMatrix, rng: np.random.Generator) -> RankMatrix:
        """Move the candidate to the end without changing any other pairwise comparison.

        Removing a singleton closes a gap. Removing one member of a tie leaves the rank in
        place, so that ballot gains a rank. Both fit in the completed matrix because its width
        counts candidates, including every member of a tie.
        """
        last = frozenset({self.candidate})
        sets = list(matrix.cand_sets)
        ids = {tier: i + EMPTY_SET_ID for i, tier in enumerate(sets)}
        if last not in ids:
            ids[last] = len(ids) + EMPTY_SET_ID
            sets.append(last)

        rankings = matrix.rankings
        moved = np.empty_like(rankings)
        if not matrix.has_ties().any():
            moved[:, :-1] = rankings[rankings != ids[last]].reshape(len(matrix), -1)
            moved[:, -1] = ids[last]
        else:
            # Each distinct tier needs to be reduced only once, however often it occurs.
            lookup = np.full(len(matrix.cand_sets), END_OF_RANKING_ID)
            for index, tier in enumerate(matrix.cand_sets[2:], start=2):
                remaining = tier - last
                if not remaining:
                    continue
                if remaining not in ids:
                    ids[remaining] = len(ids) + EMPTY_SET_ID
                    sets.append(remaining)
                lookup[index] = ids[remaining]

            survivors = lookup[rankings - EMPTY_SET_ID]
            keep = survivors != END_OF_RANKING_ID
            lengths = keep.sum(axis=1)
            moved.fill(END_OF_RANKING_ID)
            moved[np.arange(moved.shape[1]) < lengths[:, None]] = survivors[keep]
            moved[np.arange(len(matrix)), lengths] = ids[last]

        return RankMatrix(
            matrix.voter_weight_data, moved, tuple(sets), matrix.ranking_columns, matrix.candidates
        )


def _evaluate_ranking(
    rank: Callable[[RankProfile, int], Sequence[Candidate]], profile: RankProfile, n_seats: int
) -> tuple[Candidate, ...]:
    """Check that the rule ranks every candidate in this election exactly once.

    Args:
        rank (Callable): Voting rule that returns candidates in order of preference.
        profile (RankProfile): Ballots and candidate set for the election being evaluated.
        n_seats (int): Committee size shared by the original and demoted elections.

    Returns:
        tuple[Candidate, ...]: Strict social ranking from first to last.

    Raises:
        ValueError: The ranking omits, repeats, or introduces a candidate.
    """
    order = tuple(rank(profile, n_seats))
    if len(order) != len(profile.candidates) or set(order) != set(profile.candidates):
        raise ValueError("The voting rule must rank every candidate exactly once.")
    return order


def _build_ranking_rule(
    rule_name: AllowedRule, original: RankProfile
) -> Callable[[RankProfile, int], Sequence[Candidate]]:
    """Build a deterministic ranking rule for the original election and all its demotions.

    With m candidates, Borda awards m - 1 points for first place and one fewer point for each
    successive position. Under j-approval, each of the first j positions earns one point,
    including last place when j equals m. Each rule's scoring vector stays fixed across demotions,
    regardless of how many candidates voters explicitly ranked.

    Args:
        rule_name (AllowedRule): Name of a deterministic voting rule.
        original (RankProfile): Completed profile before demotion.

    Returns:
        Callable[[RankProfile, int], Sequence[Candidate]]: Rule mapping a profile and seat count to a
            strict ranking with electoral ties resolved lexicographically.

    Raises:
        ValueError: The rule is random or unsupported.
    """
    if rule_name in ("stv", "ranked-pairs"):
        election = build_voting_rule(len(original.candidates), rule_name)

        def rank_election(profile: RankProfile, seats: int) -> tuple[Candidate, ...]:
            """Resolve tied output tiers lexicographically after counting the weak ballots."""
            if rule_name == "ranked-pairs":
                profile = _preserve_pairwise_margins(profile.group_ballots())

            ranking = election(profile, n_seats=seats).get_ranking()
            return tuple(candidate for tier in ranking for candidate in sort_candidates(tier))

        return rank_election

    if rule_name == "borda":
        vector = list(range(len(original.candidates) - 1, -1, -1))
    else:
        approvals = {"plurality": 1, "2-approval": 2, "3-approval": 3}
        if rule_name not in approvals:
            raise ValueError(f"Unsupported voting rule: {rule_name}")
        vector = [1] * approvals[rule_name]

    def rank_scores(profile: RankProfile, seats: int) -> tuple[Candidate, ...]:
        """Order candidates by total points, breaking equal totals lexicographically."""
        scores = score_dict_from_score_vector(profile, vector, tie_convention="low")
        return tuple(sorted(sort_candidates(profile.candidates), key=lambda c: -scores[c]))

    return rank_scores
