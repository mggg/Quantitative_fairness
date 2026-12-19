"""Single transferable vote with initial eliminations for unanimous last choices."""

from typing import cast

import numpy as np
from numpy.typing import NDArray
from votekit import RankBallot, RankProfile
from votekit.constants import EMPTY_SET_ID
from votekit.elections import FastSTV
from votekit.elections.election_types.ranking.stv.numpy_stv_base import (
    DefaultPlay,
    EliminationPlay,
    NumpyElectionDataTracker,
    NumpySTVSentinel,
    STVPlay,
    TiebreakType,
)
from votekit.types import Candidate
from votekit.utils import first_place_votes
from votekit.utils import sort_candidates_pseudo_lexicographically as sort_candidates

from voting_metrics_main_code.ballot_completion import complete_profile


def _unanimous_tail(profile: RankProfile) -> tuple[Candidate, ...]:
    """Find the strict ordering shared by all voters at the bottom of their ballots.

    Starting at last place, we move up the ballots until voters disagree or a ballot has a tie.
    Even if all ballots are identical and strict, we leave the first choice out of the sequence.

    Args:
        profile (RankProfile): Complete weak orders with positive ballot weights.

    Returns:
        tuple[Candidate, ...]: Candidates from most to least preferred within the shared sequence.
            An empty tuple means there is no unanimous strict last choice.
    """
    matrix = profile.to_matrix()
    rows = np.arange(len(matrix))
    lengths = matrix.ballot_lengths()
    bottom_up = []
    for offset in range(1, min(lengths.min() + 1, len(profile.candidates))):
        ids = matrix.rankings[rows, lengths - offset]
        last = matrix.get_cand_set_from_id(ids[0])
        if len(last) != 1 or not (ids == ids[0]).all():
            break
        bottom_up.append(next(iter(last)))

    return tuple(reversed(bottom_up))


class DemotionSTV(FastSTV):
    """Eliminate unanimous last choices before checking whether anyone meets the STV quota.

    Eliminating a candidate whom every voter ranks strictly last can reveal another unanimous
    last choice. Each elimination takes one round and leaves first choices and the Droop quota
    unchanged. This continues until there is no unanimous strict last choice or the number of
    candidates left equals the number of seats.

    When the shared order extends into the winning committee, it determines the order of the
    lowest-ranked winners. Suppose four seats are open and every voter ranks A and B in some
    order above E > D > C. Eliminating C leaves exactly four candidates. First-place totals
    determine whether A or B ranks first, and the ballots put E ahead of D for the last two seats.

    Otherwise FastSTV counts the original number of seats. A ballot exhausts when it reaches
    a tie for last place, but its full weight counts toward the quota. The election history
    includes the initial eliminations and all subsequent rounds.

    Args:
        profile (RankProfile): Ranked ballots. Omitted candidates share the last rank.
        n_seats (int, optional): Number of seats used to calculate the Droop quota. Defaults to 1.
        tiebreak (str, optional): VoteKit strategy for ties that determine whom to elect or
            eliminate. Defaults to "lex". Within a group of simultaneous winners or continuing
            candidates, equal vote totals are resolved lexicographically.
        rng_seed (int | None, optional): Seed for random tie breaks. Defaults to None.

    Raises:
        ValueError: The seat count is outside the candidate range, an individual weight or the
            total is nonfinite, no weight is positive, or a ballot repeats a candidate. Transfers
            require at most 127 active candidates and no interior ties.
    """

    def __init__(
        self,
        profile: RankProfile,
        *,
        n_seats: int = 1,
        tiebreak: str = "lex",
        rng_seed: int | None = None,
    ) -> None:
        """Run the initial eliminations and STV count for the requested committee size."""
        if not 1 <= n_seats <= len(profile.candidates):
            raise ValueError("The seat count must be between one and the number of candidates.")

        completed = complete_profile(profile, group=True)
        self._tail = _unanimous_tail(completed)
        self._active_count = len(completed.candidates) - len(self._tail)
        if self._active_count >= n_seats and self._active_count > 127:
            raise ValueError("VoteKit FastSTV supports at most 127 active candidates.")

        # FastSTV accepts lexicographic tie breaks but omits them from its type alias.
        super().__init__(
            completed, n_seats=n_seats, tiebreak=cast(TiebreakType, tiebreak), rng_seed=rng_seed
        )

    def _convert_profile_to_numpy_arrays(self, pf: RankProfile) -> tuple[NDArray, NDArray]:
        """Encode transferable ranks with the active candidates indexed first.

        A final tie exhausts the ballot. Even an immediately exhausted ballot keeps its weight
        because FastSTV computes the quota from the sum of the transfer weights.

        Args:
            pf (RankProfile): Completed ballots before the initial eliminations.

        Returns:
            tuple[NDArray, NDArray]: Padded transfer preferences and the original weights.

        Raises:
            ValueError: A tie precedes another active rank in a contest requiring transfers.
        """
        active = sort_candidates(set(pf.candidates).difference(self._tail))
        self.candidates = [*active, *self._tail]
        matrix = pf.to_matrix()
        blank = NumpySTVSentinel.BLANK_RANKING.value
        transfers = np.full((len(matrix), len(active) + 1), blank, dtype=np.int8)
        weights = matrix.voter_weight_data.weights.astype(float)
        if len(active) < self.n_seats:
            return transfers, weights

        indices = {frozenset({candidate}): i for i, candidate in enumerate(active)}
        lookup = np.array([indices.get(tier, blank) for tier in matrix.cand_sets], dtype=np.int8)
        transfers[:, :-1] = lookup[matrix.rankings[:, : len(active)] - EMPTY_SET_ID]
        last_active = matrix.ballot_lengths() - len(self._tail) - 1
        if np.any((transfers[:, :-1] == blank) & (np.arange(len(active)) < last_active[:, None])):
            raise ValueError("STV cannot transfer through an interior tied rank.")

        return transfers, weights

    def _make_initial_fpv(self, fpv_vec: NDArray, wt_vec: NDArray) -> NDArray:
        """Compute first-place totals even when the election needs no transfer arrays."""
        if self._active_count < self.n_seats:
            votes = first_place_votes(self.profile)
            return np.array([votes[c] for c in self.candidates])

        return super()._make_initial_fpv(fpv_vec, wt_vec)

    def _run_election(
        self, data: NumpyElectionDataTracker
    ) -> tuple[list[NDArray], list[STVPlay], list[dict]]:
        """Record the initial eliminations and subsequent STV rounds in a single history.

        Initial eliminations leave first choices unchanged. FastSTV then counts the remaining
        candidates, using the original indices and quota. Each tally immediately before a
        transfer determines the order of candidates elected together.

        Args:
            data (NumpyElectionDataTracker): Transfer preferences, weights and initial tallies.

        Returns:
            tuple: Tallies starting at round zero, decisions and tie breaks for each round.
        """
        active = self._active_count
        initial = data.initial_fpv_scores
        candidates = self.candidates
        tallies = [initial]
        plays: list[STVPlay] = []
        tiebreaks = []
        for loser in reversed(range(max(active, self.n_seats), len(candidates))):
            plays.append(
                EliminationPlay(round_number=len(plays), loser=[loser], round_type="elimination")
            )
            tallies.append(initial.copy())
            tiebreaks.append({})

        if active < self.n_seats:
            winners = sorted(range(active), key=lambda i: -initial[i])
            winners.extend(range(active, self.n_seats))
            plays.append(
                DefaultPlay(round_number=len(plays), winners=winners, round_type="default")
            )
            tallies.append(np.zeros(len(candidates)))
            tiebreaks.append({})
            return tallies, plays, tiebreaks

        self.candidates = candidates[:active]
        try:
            counts, decisions, ties = super()._run_election(data)
        finally:
            self.candidates = candidates

        for turn, play in enumerate(decisions):
            if play["round_type"] != "elimination":
                play["winners"].sort(key=lambda i: (-counts[turn][i], i))

            play["round_number"] = len(plays)
            plays.append(play)
            votes = counts[turn + 1]
            tallies.append(np.pad(votes, (0, len(self._tail))) if self._tail else votes)

        return tallies, plays, tiebreaks + ties

    def get_elected(self, round_number: int = -1) -> tuple[frozenset[Candidate], ...]:
        """Return winners in strict order, including candidates elected by default.

        Args:
            round_number (int, optional): Round through which to include winners. Negative indices
                count from the end. Defaults to -1 for the final round.

        Returns:
            tuple[frozenset[Candidate], ...]: One singleton per winner, in election order.

        Raises:
            IndexError: The requested round is outside the count.
        """
        turn = range(len(self._data.fpv_by_round))[round_number]
        return tuple(
            frozenset({self.candidates[i]})
            for play in self._data.play_by_play[:turn]
            if play["round_type"] != "elimination"
            for i in play["winners"]
        )

    def get_remaining(self, round_number: int = -1) -> tuple[frozenset[Candidate], ...]:
        """Rank continuing candidates, including those with no first-place votes.

        Args:
            round_number (int, optional): Round whose tallies determine the order. Negative
                indices count from the end. Defaults to -1 for the final round.

        Returns:
            tuple[frozenset[Candidate], ...]: Continuing candidates by decreasing tally, with equal
                totals ordered lexicographically.

        Raises:
            IndexError: The requested round is outside the count.
        """
        turn = range(len(self._data.fpv_by_round))[round_number]
        votes = self._data.fpv_by_round[turn]
        priority = {c: i for i, c in enumerate(sort_candidates(self.candidates))}
        order = sorted(
            self._remaining_indices(turn), key=lambda i: (-votes[i], priority[self.candidates[i]])
        )
        return tuple(frozenset({self.candidates[i]}) for i in order)

    def _remaining_indices(self, turn: int) -> set[int]:
        """Identify continuing candidates even when their current vote total is zero."""
        remaining = set(range(len(self.candidates)))
        for play in self._data.play_by_play[:turn]:
            remaining.difference_update(
                play["loser"] if play["round_type"] == "elimination" else play["winners"]
            )
        return remaining

    def get_profile(self, round_number: int = -1) -> RankProfile:
        """Recover the continuing candidates and their ballots after a given round.

        Round zero contains the completed, grouped ballots. Each initial elimination removes
        the same last choice from every ballot without changing its weight. After the first
        ordinary STV round, exhausted ballots drop out and the remaining ballots carry their
        current weights, including any adjustment for surplus transfers.

        Args:
            round_number (int, optional): Round to recover. Negative indices count from the end.
                Defaults to -1 for the final round.

        Returns:
            RankProfile: Continuing candidates and their ballots, including candidates with zero
                current support.

        Raises:
            IndexError: The requested round is outside the count.
        """
        turn = range(len(self._data.fpv_by_round))[round_number]
        if turn == 0:
            return self.profile

        remaining = self._remaining_indices(turn)
        candidates = [self.candidates[i] for i in sorted(remaining)]
        if turn <= len(self.candidates) - max(self.n_seats, self._active_count):
            ballots = [
                RankBallot(
                    ranking=(ballot.ranking or ())[:-turn],
                    weight=ballot.weight,
                    voter_set=ballot.voter_set,
                )
                for ballot in self.profile.ballots
            ]
            return RankProfile(
                ballots=ballots, candidates=candidates, max_ranking_length=len(candidates)
            )

        weights = self._data.wt_vec
        for play in reversed(self._data.play_by_play[:turn]):
            if play["round_type"] == "election":
                weights = play["wt_vec"]
                break

        ballots = []
        for row, weight in zip(self._data.ballot_matrix, weights):
            ranking = tuple(frozenset({self.candidates[i]}) for i in row if i in remaining)
            if ranking and weight:
                ballots.append(RankBallot(ranking=ranking, weight=weight))

        return RankProfile(ballots=ballots, candidates=candidates)
