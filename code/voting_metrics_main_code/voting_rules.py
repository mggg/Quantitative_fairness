"""Construct the voting rules used by the replication metrics."""

import random
from collections.abc import Iterable
from functools import partial
from typing import Protocol

from votekit import RankBallot
from votekit.elections import Borda, Plurality, RankedPairs
from votekit.elections.election_state import ElectionState
from votekit.elections.election_types.ranking.abstract_ranking import RankingElection
from votekit.models import Election
from votekit.pref_profile import RankProfile
from votekit.types import Candidate
from votekit.utils import sort_candidates_pseudo_lexicographically as sort_candidates

from voting_metrics_main_code.ballot_completion import complete_profile
from voting_metrics_main_code.constants import AllowedRule
from voting_metrics_main_code.demotion_stv import DemotionSTV as STV


class ElectionConstructor(Protocol):
    """Common constructor arguments used when scoring an election."""

    def __call__(self, profile: RankProfile, *, n_seats: int = 1) -> Election | STV:
        """Run an election on a ranked profile for the requested number of seats.

        Args:
            profile (RankProfile): Ballots and candidates for the election.
            n_seats (int, optional): Number of seats to elect. Defaults to 1.

        Returns:
            Election | STV: Completed election exposing its ranking and elected candidates.
        """
        ...


def random_candidate_order(
    profile: RankProfile, excluded: Iterable[Candidate] = (), *, rng: random.Random | None = None
) -> list[Candidate]:
    """Shuffle cast and uncast candidates separately, placing cast candidates first.

    Both groups start in sorted order, so a seeded Python random state determines the result
    independently of set iteration order. Exclusions are applied before shuffling.

    Args:
        profile (RankProfile): Profile supplying candidate names and the subset receiving votes.
        excluded (Iterable[Candidate], optional): Candidates omitted from both groups. Defaults to ().
        rng (random.Random | None, optional): Source of draws. Defaults to the task stream.

    Returns:
        list[Candidate]: All nonexcluded candidates, with each appearing once.
    """
    excluded_candidates = set(excluded)
    cast_candidates = sort_candidates(
        candidate for candidate in profile.candidates_cast if candidate not in excluded_candidates
    )
    uncast_candidates = sort_candidates(
        set(profile.candidates) - set(profile.candidates_cast) - excluded_candidates
    )

    shuffle = random.shuffle if rng is None else rng.shuffle
    shuffle(cast_candidates)
    shuffle(uncast_candidates)

    return cast_candidates + uncast_candidates


class ElectRandom(RankingElection):
    """Elect a random subset of cast candidates and rank the remaining candidates.

    Rankings place cast candidates before uncast candidates, with each group shuffled separately.
    Construction runs the single-round election using Python's random state.

    Args:
        profile (RankProfile): Profile supplying candidate names and cast candidates.
        tiebreak (str, optional): Stored for API compatibility; does not affect the draw. Defaults
            to 'random'.
        n_seats (int, optional): Number of cast candidates to elect. Defaults to 1.
        rng_seed (int | None, optional): Seed for shuffling both groups. Defaults to None.

    Raises:
        ValueError: n_seats is nonpositive or exceeds the number of cast candidates.
    """

    def __init__(
        self,
        profile: RankProfile,
        tiebreak: str = "random",
        n_seats: int = 1,
        rng_seed: int | None = None,
    ) -> None:
        """Run a one-round random election for the requested seat count.

        Args:
            profile (RankProfile): Profile supplying candidate names and cast candidates.
            tiebreak (str, optional): Stored but unused compatibility setting. Defaults to
                'random'.
            n_seats (int, optional): Number of cast candidates to elect. Defaults to 1.
            rng_seed (int | None, optional): Seed for shuffling both groups. Defaults to None.

        Raises:
            ValueError: n_seats is nonpositive or exceeds the number of cast candidates.
        """
        if n_seats <= 0:
            raise ValueError("n_seats must be strictly positive")
        if len(profile.candidates_cast) < n_seats:
            raise ValueError("Not enough candidates received votes to be elected.")

        self._rng = random.Random(rng_seed)
        self.tiebreak = tiebreak

        super().__init__(
            profile,
            n_seats=n_seats,
            sort_high_low=True,
        )

    def _is_finished(self) -> bool:
        """Check whether the election state contains the requested number of winners.

        Returns:
            bool: True when exactly n_seats candidates have been elected.
        """
        elected_candidates = [
            candidate for tied_rank in self.get_elected() for candidate in tied_rank
        ]

        return len(elected_candidates) == self.n_seats

    def _run_step(
        self,
        profile: RankProfile,
        prev_state: ElectionState,
        store_states: bool = False,
    ) -> RankProfile:
        """Draw one random ranking and optionally append its election state.

        Args:
            profile (RankProfile): Ballots and candidates used for this round's draw.
            prev_state (ElectionState): Previous state, supplying the round number.
            store_states (bool, optional): Append the elected and remaining candidates to
                election_states when True. Defaults to False.

        Returns:
            RankProfile: The unchanged input profile; ballots are not removed or reweighted.
        """
        ordered_candidates = random_candidate_order(profile, rng=self._rng)

        elected = tuple(frozenset({candidate}) for candidate in ordered_candidates[: self.n_seats])
        remaining = tuple(
            frozenset({candidate}) for candidate in ordered_candidates[self.n_seats :]
        )

        if store_states:
            new_state = ElectionState(
                round_number=prev_state.round_number + 1,
                elected=elected,
                remaining=remaining,
            )

            self.election_states.append(new_state)

        return profile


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

        for step in (1, -1):
            order = tuple(frozenset({c}) for rank in ranks for c in sort_candidates(rank)[::step])
            ballots.append(RankBallot(ranking=order, weight=ballot.weight / 2))

    return RankProfile(ballots=ballots, candidates=profile.candidates)


def _ranked_pairs(profile: RankProfile, *, n_seats: int = 1, tiebreak: str) -> RankedPairs:
    """Include declared candidates whom VoteKit would omit from its pairwise graph.

    VoteKit builds the graph from candidates receiving votes. Completion gives each uncast
    candidate a shared last rank. Opposite refinements preserve the resulting zero margins
    between uncast candidates and keep every one of them in the election.
    """
    if (
        len(profile.candidates_cast) < len(profile.candidates)
        or profile.to_matrix().has_ties().any()
    ):
        profile = _preserve_pairwise_margins(complete_profile(profile, group=True))

    return RankedPairs(profile, n_seats=n_seats, tiebreak=tiebreak)


def build_borda_vector(n_cands: int, ballot_limit: int | None = None) -> list[int]:
    """Award decreasing points through the election's permitted ranks, with zero for last."""
    if ballot_limit is not None and ballot_limit < 1:
        raise ValueError("The ballot limit must be positive.")
    length = n_cands - 1 if ballot_limit is None else min(ballot_limit, n_cands - 1)
    return list(range(length, 0, -1)) + [0] * (n_cands - length)


def build_voting_rule(
    n_cands: int,
    voting_rule_name: AllowedRule,
    tiebreak: str = "lex",
    *,
    rng_seed: int | None = None,
    ballot_limit: int | None = None,
) -> ElectionConstructor:
    """Bind the tie-breaking strategy and any positional score vector.

    Approval rules use Borda with one point for each approved position and zero for later ones.
    Omitted candidates share last place. When the cutoff includes last place, every candidate
    receives the full ballot weight, so the tiebreak determines the ranking.
    The returned factory forwards arguments to the selected VoteKit rule; metrics use its common
    profile and n_seats arguments. Election construction and validation happen when the factory is
    called.

    Args:
        n_cands (int): Candidate count used to size positional score vectors.
        voting_rule_name (AllowedRule): Supported rule name. STV eliminates unanimous last
            choices before testing candidates against the quota.
        tiebreak (str, optional): Strategy bound into the selected rule; ignored by ElectRandom.
            Defaults to 'lex'.
        rng_seed (int | None, optional): Seed for the sequence of election draws. By default
            each draw uses the calling task's seeded Python stream.
        ballot_limit (int | None, optional): Permitted ranks for Borda. Defaults to unrestricted.

    Returns:
        ElectionConstructor: Callable running an election with the configured rule settings.

    Raises:
        ValueError: The rule name is unsupported or an approval rule requests more approved
            positions than n_cands.
    """

    if voting_rule_name == "ranked-pairs":
        return partial(_ranked_pairs, tiebreak=tiebreak)

    rule_types = {
        "plurality": Plurality,
        "stv": STV,
        "random": ElectRandom,
    }
    approval_count = {"2-approval": 2, "3-approval": 3}.get(voting_rule_name)
    if voting_rule_name == "borda":
        election = partial(
            Borda, tiebreak=tiebreak, score_vector=build_borda_vector(n_cands, ballot_limit)
        )
    elif approval_count is not None:
        if n_cands < approval_count:
            raise ValueError(f"{voting_rule_name} requires at least {approval_count} candidates.")

        score_vector = [1] * approval_count + [0] * (n_cands - approval_count)
        election = partial(Borda, tiebreak=tiebreak, score_vector=score_vector)
    elif voting_rule_name in rule_types:
        election = partial(rule_types[voting_rule_name], tiebreak=tiebreak)
    else:
        raise ValueError(f"Voting rule {voting_rule_name!r} not recognized.")

    rng = None if rng_seed is None else random.Random(rng_seed)

    def run_election(profile: RankProfile, *, n_seats: int = 1) -> Election | STV:
        """Give successive elections independent draws from the same reproducible stream."""
        if (approval_count is not None and approval_count >= len(profile.candidates)) or (
            voting_rule_name == "borda" and len(profile.candidates_cast) < len(profile.candidates)
        ):
            profile = complete_profile(profile)

        return election(
            profile,
            n_seats=n_seats,
            rng_seed=random.getrandbits(64) if rng is None else rng.getrandbits(64),
        )

    return run_election
