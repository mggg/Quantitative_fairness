"""Compute the four primary Bradley–Terry scores using the general election metrics."""

from typing import NamedTuple

from votekit import RankProfile

from voting_metrics_main_code.constants import AllowedRule
from voting_metrics_main_code.demotion_iia import score_demotion_iia
from voting_metrics_main_code.fairness_metric import sigma_UM, sigma_UM_winner_set
from voting_metrics_main_code.voting_rules import build_voting_rule


class ProfileScores(NamedTuple):
    demotion_iia: float
    demotion_iia_winner_set: float
    ranking_um: float
    winner_set_um: float


def score_profile(profile: RankProfile, rule: AllowedRule, n_seats: int) -> ProfileScores:
    """Run the demotion and unanimity metrics on a simulated election.

    Demotion IIA compares both the ranking and the committee after moving each candidate to
    last place in turn. Each unanimity score uses the least supported comparison in the
    original election and the arcsine interpolation.

    Args:
        profile (RankProfile): Complete, strictly ranked BT ballots with integer counts.
        rule (AllowedRule): Deterministic election rule with lexicographic tie breaks.
        n_seats (int): Number of seats, strictly below the candidate count.

    Returns:
        ProfileScores: Ranking and winner-set scores for demotion IIA and unanimity.

    Raises:
        ValueError: The profile, rule or seat count is outside the BT experiment.
    """
    candidates = set(profile.candidates)
    for ballot in profile.ballots:
        ranks = ballot.ranking or ()
        if (
            len(ranks) != len(candidates)
            or set().union(*ranks) != candidates
            or any(len(tier) != 1 for tier in ranks)
        ):
            raise ValueError("BT samples require complete strict rankings.")
        if not float(ballot.weight).is_integer():
            raise ValueError("BT samples require integer counts.")

    election = build_voting_rule(len(candidates), rule)
    demotion = score_demotion_iia(profile, rule, n_seats)
    return ProfileScores(
        demotion.ranking,
        demotion.winner_set,
        sigma_UM(profile, election, n_seats),
        sigma_UM_winner_set(profile, election, n_seats),
    )
