"""Single transferable vote with initial eliminations for unanimous last choices."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from votekit import RankBallot, RankProfile
from votekit.elections import FastSTV
from votekit.utils import first_place_votes

from voting_metrics_main_code.ballot_completion import complete_profile


def _unanimous_tail(profile: RankProfile) -> tuple[str, ...]:
    """Find the strict ordering shared by all voters at the bottom of their ballots.

    Starting at last place, we move up the ballots until voters disagree or a ballot has a tie.
    Even if all ballots are identical and strict, we leave the first choice out of the sequence.

    Args:
        profile (RankProfile): Complete weak orders with positive ballot weights.

    Returns:
        tuple[str, ...]: Candidates from most to least preferred within the shared sequence.
            An empty tuple means there is no unanimous strict last choice.
    """
    rankings = [ballot.ranking or () for ballot in profile.ballots]

    bottom_up = []
    for tiers in zip(*(reversed(ranking) for ranking in rankings)):
        last = tiers[0]
        if len(last) != 1 or any(tier != last for tier in tiers):
            break
        if len(bottom_up) == len(profile.candidates) - 1:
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
        m (int, optional): Number of seats used to calculate the Droop quota. Defaults to 1.
        tiebreak (str, optional): VoteKit strategy for ties that determine whom to elect or
            eliminate. Defaults to "lex". Within a group of simultaneous winners or continuing
            candidates, equal vote totals are resolved lexicographically.

    Raises:
        ValueError: The seat count is outside the candidate range, an individual weight or the
            total is nonfinite, no weight is positive, or a ballot repeats a candidate. Transfers
            require at most 127 active candidates and no interior ties.
    """

    def __init__(self, profile: RankProfile, *, m: int = 1, tiebreak: str = "lex") -> None:
        """Run the initial eliminations and STV count for the requested committee size."""
        if not 1 <= m <= len(profile.candidates):
            raise ValueError("The seat count must be between one and the number of candidates.")

        completed = complete_profile(profile, group=True)
        tail = _unanimous_tail(completed)
        active = sorted(set(completed.candidates).difference(tail))
        self._active_count = len(active)
        if self._active_count >= m and self._active_count > 127:
            raise ValueError("VoteKit FastSTV supports at most 127 active candidates.")

        # FastSTV indexes active candidates consecutively. Initial eliminations run backwards from
        # the final index, so the transfer count can use the same indices as the history.
        ordered = RankProfile(
            df=completed.df, candidates=(*active, *tail), max_ranking_length=len(profile.candidates)
        )
        super().__init__(ordered, m=m, tiebreak=tiebreak)

    def _convert_df_to_numpy_arrays(self, df: pd.DataFrame) -> tuple[NDArray, NDArray, NDArray]:
        """Identify the preferences available for transfers after the initial eliminations.

        A ballot with all remaining candidates tied has no unique first choice, so it exhausts
        immediately. Its weight still counts toward the quota because FastSTV calculates the
        quota from the full profile before preparing the transfer arrays.

        Args:
            df (pd.DataFrame): Completed VoteKit ballot table in the original contest.

        Returns:
            tuple[NDArray, NDArray, NDArray]: Padded candidate indices, ballot weights, and
                first-choice indices for the transfer count.

        Raises:
            ValueError: A ballot has a tie above another remaining rank in a contest that
                requires an STV count.
        """
        if self._active_count < self.m:
            return super()._convert_df_to_numpy_arrays(df.iloc[:0])

        end = frozenset({"~"})
        tail = {frozenset({c}) for c in self.candidates[self._active_count :]}
        ranks = df.filter(regex=r"^Ranking_").iloc[:, : self._active_count]
        ranks = ranks.map(lambda tier: end if tier in tail else tier)

        # After removing unanimous last choices, a tie must end the ballot.
        tied = ranks.map(len).to_numpy() > 1
        if np.any(tied[:, :-1] & (ranks.to_numpy()[:, 1:] != end)):
            raise ValueError("STV cannot transfer through an interior tied rank.")

        transferable = ranks.map(lambda tier: end if len(tier) > 1 else tier)
        transferable["Weight"] = df["Weight"]
        return super()._convert_df_to_numpy_arrays(transferable.loc[~tied[:, 0]])

    def _make_initial_fpv(self) -> NDArray:
        """Compute first-place totals even when the election needs no transfer arrays."""
        if self._active_count < self.m:
            votes = first_place_votes(self.profile)
            return np.array([votes[c] for c in self.candidates])

        return super()._make_initial_fpv()

    def _run_STV(
        self, ballot_matrix: NDArray, wt_vec: NDArray, fpv_vec: NDArray, m: int, ncands: int
    ) -> tuple[
        list[NDArray],
        list[tuple[int, list[int], NDArray, str]],
        list[dict[frozenset[str], tuple[frozenset[str], ...]]],
    ]:
        """Record the initial eliminations and subsequent STV rounds in a single history.

        Initial eliminations cannot change any ballot's first choice, so each of those rounds
        has the same tally. Once transfers begin, the tally immediately before each transfer
        determines the order of candidates elected together.

        Args:
            ballot_matrix (NDArray): Transferable preferences using active candidate indices.
            wt_vec (NDArray): Ballot weights updated in place by surplus transfers.
            fpv_vec (NDArray): Current ballot assignments updated in place during the count.
            m (int): Original seat count.
            ncands (int): Candidate count before any eliminations.

        Returns:
            tuple: A list of tallies starting at round zero, a list of election and elimination
                decisions, and a list of tie-break records. Decision i takes the count from
                tally i to tally i + 1.
        """
        active = self._active_count
        initial = self._initial_fpv_vec
        tallies = [initial]
        plays = []
        tiebreaks = []
        for loser in reversed(range(max(active, m), ncands)):
            plays.append((len(plays), [loser], np.empty(0), "elimination"))
            tallies.append(initial.copy())
            tiebreaks.append({})

        if active < m:
            winners = sorted(range(active), key=lambda i: -initial[i])
            winners.extend(range(active, m))
            plays.append((len(plays), winners, np.empty(0), "default"))
            tallies.append(np.zeros(ncands))
            tiebreaks.append({})
            return tallies, plays, tiebreaks

        counts, decisions, ties = super()._run_STV(ballot_matrix, wt_vec, fpv_vec, m, active)
        for turn, indices, weights, action in decisions:
            if action != "elimination":
                indices = sorted(indices, key=lambda i: (-counts[turn][i], self.candidates[i]))

            plays.append((len(plays), indices, weights, action))
            tallies.append(np.pad(counts[turn + 1], (0, ncands - active)))
        return tallies, plays, tiebreaks + ties

    def get_elected(self, round_number: int = -1) -> tuple[frozenset[str], ...]:
        """Return winners in strict order, including candidates elected by default.

        Args:
            round_number (int, optional): Round through which to include winners. Negative indices
                count from the end. Defaults to -1 for the final round.

        Returns:
            tuple[frozenset[str], ...]: One singleton per winner, in election order.

        Raises:
            IndexError: The requested round is outside the count.
        """
        turn = range(len(self._fpv_by_round))[round_number]
        return tuple(
            frozenset({self.candidates[i]})
            for _, indices, _, action in self._play_by_play[:turn]
            if action != "elimination"
            for i in indices
        )

    def get_remaining(self, round_number: int = -1) -> tuple[frozenset[str], ...]:
        """Rank continuing candidates, including those with no first-place votes.

        Args:
            round_number (int, optional): Round whose tallies determine the order. Negative
                indices count from the end. Defaults to -1 for the final round.

        Returns:
            tuple[frozenset[str], ...]: Continuing candidates by decreasing tally, with equal
                totals ordered lexicographically.

        Raises:
            IndexError: The requested round is outside the count.
        """
        turn = range(len(self._fpv_by_round))[round_number]
        votes = self._fpv_by_round[turn]
        order = sorted(self._remaining_indices(turn), key=lambda i: (-votes[i], self.candidates[i]))
        return tuple(frozenset({self.candidates[i]}) for i in order)

    def _remaining_indices(self, turn: int) -> set[int]:
        """Identify continuing candidates even when their current vote total is zero."""
        remaining = set(range(len(self.candidates)))
        for _, indices, _, _ in self._play_by_play[:turn]:
            remaining.difference_update(indices)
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
        turn = range(len(self._fpv_by_round))[round_number]
        if turn == 0:
            return self.profile

        remaining = self._remaining_indices(turn)
        candidates = [self.candidates[i] for i in sorted(remaining)]
        if turn <= len(self.candidates) - max(self.m, self._active_count):
            ballots = [
                RankBallot(
                    ranking=(ballot.ranking or ())[:-turn],
                    weight=ballot.weight,
                    voter_set=ballot.voter_set,
                )
                for ballot in self.profile.ballots
            ]
            return RankProfile(ballots=ballots, candidates=candidates)

        weights = self._wt_vec
        for _, _, updated, action in reversed(self._play_by_play[:turn]):
            if action == "election":
                weights = updated
                break

        ballots = []
        for row, weight in zip(self._ballot_matrix, weights):
            ranking = tuple(frozenset({self.candidates[i]}) for i in row if i in remaining)
            if ranking and weight:
                ballots.append(RankBallot(ranking=ranking, weight=weight))

        return RankProfile(ballots=ballots, candidates=candidates)
