"""Fixed-candidate IIA under strict-bottom demotion."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import comb, fsum

from votekit import RankBallot, RankProfile
from votekit.utils import score_dict_from_score_vector

from voting_metrics_main_code.ballot_completion import complete_profile
from voting_metrics_main_code.constants import AllowedRule
from voting_metrics_main_code.fairness_metric import kendall_tau_distance
from voting_metrics_main_code.voting_rules import build_voting_rule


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
    voting_rule: AllowedRule | Callable[[RankProfile, int], Sequence[str]],
    n_seats: int,
) -> DemotionScores:
    """Measure agreement between the original election and each election after demotion.

    Each demotion moves one candidate strictly below all others on every ballot. We run the
    election with the original candidate set and seat count, then exclude the demoted candidate
    from both rankings to compare the outcomes.

    Args:
        profile (RankProfile): Weighted ballots on at least three candidates. Zero-weight ballots
            do not contribute to the election.
        voting_rule (AllowedRule | Callable): Name of a deterministic rule or a function that
            takes a profile of complete weak orders and a seat count and returns a strict ranking
            of all candidates. Named rules break electoral ties lexicographically.
        n_seats (int): Committee size, from one through the number of candidates minus one.

    Returns:
        DemotionScores: Ranking and winner-set scores, each between zero and one. One indicates
            agreement for every comparison contributing to that score.

    Raises:
        ValueError: The candidate or seat count is outside the allowed range, an individual weight
            or the total is nonfinite, no weight is positive, or a ballot repeats a candidate.
            Also raised for random or unsupported rules, invalid output rankings, or contests
            outside the limits described in `DemotionSTV`.
    """
    candidates = profile.candidates
    if len(candidates) < 3 or not 1 <= n_seats < len(candidates):
        raise ValueError(
            "Demotion IIA requires at least three candidates and 1 <= seats < candidates."
        )
    if voting_rule == "random":
        raise ValueError("Demotion IIA requires a deterministic voting rule.")

    original = complete_profile(profile, group=not callable(voting_rule))
    rank = voting_rule if callable(voting_rule) else _build_ranking_rule(voting_rule, original)
    original_order = _evaluate_ranking(rank, original, n_seats)
    winners = set(original_order[:n_seats])

    reversals = 0
    retention = []
    for candidate in candidates:
        demoted = _demote_candidate(original, candidate)
        new_order = _evaluate_ranking(rank, demoted, n_seats)

        survivors_before = [c for c in original_order if c != candidate]
        survivors_after = [c for c in new_order if c != candidate]
        reversals += kendall_tau_distance(survivors_before, survivors_after)

        surviving_winners = winners - {candidate}
        if surviving_winners:
            seats = len(surviving_winners)
            retained = surviving_winners.intersection(survivors_after[:seats])
            retention.append(len(retained) / seats)

    comparisons = len(candidates) * comb(len(candidates) - 1, 2)
    return DemotionScores(1 - reversals / comparisons, fsum(retention) / len(retention))


def _demote_candidate(profile: RankProfile, candidate: str) -> RankProfile:
    """Demote one candidate while preserving every comparison among the others.

    On the completed ballot A > {B, C, D}, demoting B yields A > {C, D} > B. Demoting A instead
    leaves the entire tie intact and yields {B, C, D} > A.

    Args:
        profile (RankProfile): Complete weak orders on the original candidate set.
        candidate (str): Candidate to demote.

    Returns:
        RankProfile: Ballots with the candidate alone in last place. Weights, voter sets, and the
            full candidate set are preserved.
    """
    last = frozenset({candidate})

    ballots = []
    for ballot in profile.ballots:
        ranks = [tier - last for tier in ballot.ranking or () if tier != last]
        ranks.append(last)

        ballots.append(
            RankBallot(ranking=tuple(ranks), weight=ballot.weight, voter_set=ballot.voter_set)
        )

    return RankProfile(
        ballots=ballots, candidates=profile.candidates, max_ranking_length=len(profile.candidates)
    )


def _evaluate_ranking(
    rank: Callable[[RankProfile, int], Sequence[str]], profile: RankProfile, n_seats: int
) -> tuple[str, ...]:
    """Check that the rule ranks every candidate in this election exactly once.

    Args:
        rank (Callable): Voting rule that returns candidates in order of preference.
        profile (RankProfile): Ballots and candidate set for the election being evaluated.
        n_seats (int): Committee size shared by the original and demoted elections.

    Returns:
        tuple[str, ...]: Strict social ranking from first to last.

    Raises:
        ValueError: The ranking omits, repeats, or introduces a candidate.
    """
    order = tuple(rank(profile, n_seats))
    if len(order) != len(profile.candidates) or set(order) != set(profile.candidates):
        raise ValueError("The voting rule must rank every candidate exactly once.")
    return order


def _build_ranking_rule(
    rule_name: AllowedRule, original: RankProfile
) -> Callable[[RankProfile, int], Sequence[str]]:
    """Build a deterministic ranking rule for the original election and all its demotions.

    With m candidates, Borda awards m - 1 points for first place and one fewer point for each
    successive position. Under j-approval, each of the first j positions earns one point,
    including last place when j equals m. Each rule's scoring vector stays fixed across demotions,
    regardless of how many candidates voters explicitly ranked.

    Args:
        rule_name (AllowedRule): Name of a deterministic voting rule.
        original (RankProfile): Completed profile before demotion.

    Returns:
        Callable[[RankProfile, int], Sequence[str]]: Rule mapping a profile and seat count to a
            strict ranking with electoral ties resolved lexicographically.

    Raises:
        ValueError: The rule is random or unsupported.
    """
    if rule_name in ("stv", "ranked-pairs"):
        election = build_voting_rule(len(original.candidates), rule_name)

        def rank_election(profile: RankProfile, seats: int) -> tuple[str, ...]:
            """Resolve tied output tiers lexicographically after counting the weak ballots."""
            if rule_name == "ranked-pairs":
                profile = _preserve_pairwise_margins(profile.group_ballots())

            ranking = election(profile, m=seats).get_ranking()
            return tuple(candidate for tier in ranking for candidate in sorted(tier))

        return rank_election

    if rule_name == "borda":
        vector = list(range(len(original.candidates) - 1, -1, -1))
    else:
        approvals = {"plurality": 1, "2-approval": 2, "3-approval": 3}
        if rule_name not in approvals:
            raise ValueError(f"Unsupported voting rule: {rule_name}")
        vector = [1] * approvals[rule_name]

    def rank_scores(profile: RankProfile, seats: int) -> tuple[str, ...]:
        """Order candidates by total points, breaking equal totals lexicographically."""
        scores = score_dict_from_score_vector(profile, vector, tie_convention="low")
        return tuple(sorted(profile.candidates, key=lambda c: (-scores[c], c)))

    return rank_scores


def _preserve_pairwise_margins(profile: RankProfile) -> RankProfile:
    """Express weak ballots as strict ballots for VoteKit's singleton-only pairwise tally.

    Two half-weight ballots order each tie in opposite directions. Their contributions cancel
    within the tie and add to the full ballot weight for comparisons across ranks. Thus every
    majority margin passed to Ranked Pairs is exactly the one expressed by the weak ballot.

    Args:
        profile (RankProfile): Complete weak orders with any omissions tied at the bottom.

    Returns:
        RankProfile: Strict ballots with the same candidate set and total weight. The two ballots
            representing a tied ranking carry no voter identifiers.
    """
    ballots = []
    for ballot in profile.ballots:
        ranks = ballot.ranking or ()
        if all(len(rank) == 1 for rank in ranks):
            ballots.append(ballot)
            continue

        for reverse in (False, True):
            order = tuple(frozenset({c}) for rank in ranks for c in sorted(rank, reverse=reverse))
            ballots.append(RankBallot(ranking=order, weight=ballot.weight / 2))

    return RankProfile(ballots=ballots, candidates=profile.candidates)
