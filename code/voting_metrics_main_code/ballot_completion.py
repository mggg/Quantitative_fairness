"""Prepare ranked ballots for positional scoring and rules that require complete orders."""

import numpy as np
from votekit import RankBallot, RankProfile
from votekit.pref_profile import CleanedRankProfile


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
        ValueError: A weight or the total weight is nonfinite, a ballot repeats a candidate, or no
            weight is positive.
    """
    if not np.isfinite(profile.df["Weight"]).all() or not np.isfinite(profile.total_ballot_wt):
        raise ValueError("Voting rules require finite ballot weights and a finite total.")

    if group and profile.max_ranking_length:
        if isinstance(profile, CleanedRankProfile):
            # Grouping discards the source row indices tracked by a cleaned profile.
            profile = RankProfile(
                df=profile.df,
                candidates=profile.candidates,
                max_ranking_length=profile.max_ranking_length,
            )

        profile = profile.group_ballots()

    candidates = frozenset(profile.candidates)
    ballots = []
    for ballot in profile.ballots:
        if ballot.weight == 0:
            continue

        ranks = ballot.ranking or ()
        omitted = candidates.difference(*ranks)
        if sum(map(len, ranks)) + len(omitted) != len(candidates):
            raise ValueError("A candidate appears in more than one ballot rank.")

        if omitted:
            ballot = RankBallot(
                ranking=(*ranks, omitted), weight=ballot.weight, voter_set=ballot.voter_set
            )

        ballots.append(ballot)

    if not ballots:
        raise ValueError("Voting rules require positive ballot weight.")

    if profile.max_ranking_length == len(candidates) and tuple(ballots) == profile.ballots:
        return profile

    completed = RankProfile(
        ballots=ballots, candidates=profile.candidates, max_ranking_length=len(candidates)
    )
    # An implicit bottom rank and an explicit one can coincide only after completion.
    return completed.group_ballots() if group else completed
