from collections.abc import Sequence
from itertools import combinations

import numpy as np
import pytest
from votekit import RankBallot, RankProfile
from votekit.elections import FastSTV
from votekit.pref_profile import ProfileError
from votekit.graphs.pairwise_comparison_graph import pairwise_dict

from voting_metrics_main_code.ballot_completion import complete_profile
from voting_metrics_main_code.constants import NON_RANDOM_RULE_ORDER
from voting_metrics_main_code.demotion_iia import (
    _build_ranking_rule,
    _demote_candidate,
    score_demotion_iia,
    score_observed_profile,
)
from voting_metrics_main_code.voting_rules import (
    _preserve_pairwise_margins,
    build_borda_vector,
    build_voting_rule,
)


def make_ballot(*tiers: str, weight: float = 1) -> RankBallot:
    """Build a ballot from best to worst, with each string grouping tied single-letter names."""
    return RankBallot(ranking=tuple(map(frozenset, tiers)), weight=weight)


def test_demotion_preserves_other_ties_weight_and_voter_identity():
    ballot = RankBallot(ranking=(frozenset("AB"),), weight=1.5, voter_set={"voter"})
    profile = RankProfile(max_ranking_length=2, ballots=[ballot], candidates=tuple("ABCDE"))

    for candidate, tiers in [("A", ["B", "CDE", "A"]), ("E", ["AB", "CD", "E"])]:
        demoted = _demote_candidate(complete_profile(profile), candidate)
        assert demoted.candidates == profile.candidates
        assert demoted.ballots[0].ranking == tuple(map(frozenset, tiers))
        assert demoted.ballots[0].weight == 1.5
        assert demoted.ballots[0].voter_set == {"voter"}

    assert profile.ballots[0].ranking == (frozenset("AB"),)


@pytest.mark.parametrize("rule", NON_RANDOM_RULE_ORDER)
def test_truncation_and_explicit_bottom_tie_have_identical_scores(rule):
    truncated = RankProfile(
        candidates=tuple("ABCD"),
        ballots=[make_ballot("A", weight=3), make_ballot("B", "D"), make_ballot("C", weight=2)],
    )
    explicit = RankProfile(
        max_ranking_length=4,
        candidates=tuple("ABCD"),
        ballots=[
            make_ballot("A", "BCD", weight=3),
            make_ballot("B", "D", "AC"),
            make_ballot("C", "ABD", weight=2),
        ],
    )
    assert score_demotion_iia(truncated, rule, 2) == score_demotion_iia(explicit, rule, 2)


def test_random_demotion_draws_independent_rankings_on_the_full_candidate_set():
    # Seed 4 draws CADB, then CABD, BCDA, ABCD and CBDA for demotions A through D.
    # Each demotion reverses one surviving pair. Demoting B or D costs one of two winners.
    profile = RankProfile(candidates=tuple("DCBA"), ballots=[make_ballot("C", "A")])
    scores = score_demotion_iia(profile, "random", 2, seed=4)

    assert scores.ranking == pytest.approx(2 / 3)
    assert scores.winner_set == pytest.approx(3 / 4)
    assert score_demotion_iia(profile, "random", 2, seed=4) == scores


@pytest.mark.parametrize(("seats", "retention"), [(2, 3 / 8), (1, 1 / 3)])
def test_compare_survivors_of_the_same_seat_election(seats, retention):
    profile = RankProfile(ballots=[make_ballot(*"ABCD"), make_ballot(*"DCBA")])

    def rank(weak_profile: RankProfile, seat_count: int) -> Sequence[str]:
        assert set(weak_profile.candidates) == set("ABCD")
        assert seat_count == seats
        last_ranks = {ballot.ranking[-1] for ballot in weak_profile.ballots if ballot.ranking}
        if len(last_ranks) > 1:
            return "ABCD"
        demoted = next(iter(last_ranks.pop()))
        return {"A": "ADCB", "B": "BDAC", "C": "CDAB", "D": "DABC"}[demoted]

    scores = score_demotion_iia(profile, rank, seats)
    # Survivor reversals by demotion are 3, 2, 2, 0 out of three pairs each.
    assert scores.ranking == pytest.approx(5 / 12)
    assert scores.winner_set == pytest.approx(retention)


def test_ranked_pairs_preserves_margins_across_and_within_multiple_ties():
    profile = RankProfile(max_ranking_length=5, ballots=[make_ballot("AD", "BC", "E", weight=2.5)])
    margins = pairwise_dict(_preserve_pairwise_margins(profile))
    tier = {"A": 0, "D": 0, "B": 1, "C": 1, "E": 2}
    for a, b in combinations("ABCDE", 2):
        ab, ba = margins[a, b]
        assert ab - ba == 2.5 * ((tier[a] < tier[b]) - (tier[a] > tier[b]))


def rank_demotion_stv(profile: RankProfile, seats: int) -> tuple[str, ...]:
    """Read the strict candidate order from the VoteKit election."""
    rule = build_voting_rule(len(profile.candidates), "stv")
    ranking = rule(profile=profile, n_seats=seats).get_ranking()
    return tuple(str(candidate) for tier in ranking for candidate in tier)


@pytest.mark.parametrize("seats", [0, 4])
def test_demotion_stv_requires_a_feasible_committee_size(seats):
    profile = RankProfile(ballots=[make_ballot(*"ABC")])
    rule = build_voting_rule(3, "stv")
    with pytest.raises(ValueError, match="seat count"):
        rule(profile, n_seats=seats)


def test_stv_breaks_elimination_ties_lexicographically_even_when_first_choices_differ():
    profile = RankProfile(
        ballots=[
            make_ballot(*"ABCD", weight=5),
            make_ballot(*"BACD", weight=3),
            make_ballot(*"DCAB", weight=2),
        ]
    )
    # C receives A's two surplus votes and ties D, who started with two first choices.
    rule = build_voting_rule(4, "stv")
    assert rule(profile, n_seats=3).get_elected() == tuple(map(frozenset, "ABC"))


def test_stv_replays_random_elimination_ties_with_the_same_seed():
    profile = RankProfile(max_ranking_length=3, ballots=[make_ballot("ABC")])

    def draw(seed):
        rule = build_voting_rule(3, "stv", tiebreak="random", rng_seed=seed)
        return [rule(profile).get_elected() for _ in range(10)]

    assert draw(7) == draw(7)
    assert draw(7) != draw(8)


def test_stv_rejects_adjacent_ties_above_a_unanimous_last_choice():
    profile = RankProfile(max_ranking_length=5, ballots=[make_ballot("AB", "CD", "E")])
    with pytest.raises(ValueError, match="interior tied rank"):
        rank_demotion_stv(profile, 1)


def test_stv_completes_truncated_ballots_before_checking_for_unanimous_last_choices():
    profile = RankProfile(candidates=tuple("ABC"), ballots=[make_ballot("B"), make_ballot("C")])
    explicit = RankProfile(
        max_ranking_length=3, ballots=[make_ballot("B", "AC"), make_ballot("C", "AB")]
    )
    rule = build_voting_rule(3, "stv")
    assert rule(profile).get_ranking() == rule(explicit).get_ranking()


def test_demotion_stv_can_rank_a_different_candidate_first_when_the_seat_count_changes():
    profile = RankProfile(
        ballots=[
            make_ballot(*"ABC", weight=40),
            make_ballot(*"BAC", weight=35),
            make_ballot(*"CBA", weight=25),
        ]
    )
    assert rank_demotion_stv(profile, 2) == tuple("ABC")
    assert rank_demotion_stv(profile, 1) == tuple("BAC")

    scores = score_demotion_iia(profile, "stv", 2)
    assert scores.ranking == pytest.approx(2 / 3)
    assert scores.winner_set == 1


def test_stv_stops_eliminating_when_the_unanimous_order_extends_into_the_committee():
    profile = RankProfile(
        ballots=[
            make_ballot(*"ABEDC", weight=4),
            make_ballot(*"BAEDC", weight=6),
        ]
    )
    rule = build_voting_rule(5, "stv")
    election = rule(profile=profile, n_seats=4)
    assert election.get_eliminated() == (frozenset("C"),)
    assert election.get_ranking() == tuple(map(frozenset, "BAEDC"))
    assert election.get_elected() == tuple(map(frozenset, "BAED"))


def test_stv_eliminating_a_demoted_candidate_exposes_the_original_bottom_tie():
    profile = RankProfile(
        candidates=tuple("ABCD"), ballots=[make_ballot("A", weight=2), make_ballot("B")]
    )
    demoted = _demote_candidate(complete_profile(profile), "D")
    election = build_voting_rule(4, "stv")(demoted, n_seats=1)

    assert election.get_eliminated(1) == (frozenset("D"),)
    assert election.get_profile(1).ballots == (
        make_ballot("A", "BC", weight=2),
        make_ballot("B", "AC"),
    )
    assert election.get_ranking() == tuple(map(frozenset, "ABCD"))


def test_stv_eliminates_unanimous_last_choices_before_electing_a_quota_winner():
    profile = RankProfile(ballots=[make_ballot(*"ABDC", weight=7), make_ballot(*"BADC", weight=3)])
    election = build_voting_rule(4, "stv")(profile, n_seats=1)

    assert isinstance(election, FastSTV)
    assert election.threshold == 6
    assert election.get_profile(0).ballots == profile.ballots
    for turn, eliminated, continuing in [(1, "C", "ABD"), (2, "DC", "AB")]:
        ballots, state = election.get_step(turn)
        assert state.eliminated == (frozenset(eliminated[0]),)
        assert state.scores == {"A": 7, "B": 3}
        assert election.get_eliminated(turn) == tuple(map(frozenset, eliminated))
        assert election.get_elected(turn) == ()
        assert set(ballots.candidates) == set(continuing)
        assert ballots.total_ballot_wt == 10

    assert election.get_elected(3) == (frozenset("A"),)
    assert election.get_profile(3).total_ballot_wt == pytest.approx(4)
    assert election.get_ranking() == tuple(map(frozenset, "ABDC"))


def test_stv_records_a_demoted_candidate_before_an_ordinary_elimination():
    profile = RankProfile(
        ballots=[
            make_ballot(*"ABC", weight=4),
            make_ballot(*"BCA", weight=3),
            make_ballot(*"CBA", weight=2),
        ],
        candidates=tuple("ABCD"),
    )
    election = build_voting_rule(4, "stv")(profile, n_seats=1)
    assert election.get_eliminated() == tuple(map(frozenset, "CD"))
    assert election.get_ranking() == tuple(map(frozenset, "BACD"))
    assert election.get_status_df()["Round"].to_dict() == {"A": 3, "B": 3, "C": 2, "D": 1}


def test_stv_counts_exhausted_weight_in_the_quota():
    # With quota 21, D and then B transfer to C, leaving A the second seat.
    # A quota of 11 would elect C after D's transfer, and C's surplus would put B ahead of A.
    profile = RankProfile(
        ballots=[
            make_ballot("ABCD", weight=30),
            make_ballot(*"ABCD", weight=9),
            make_ballot(*"BCDA", weight=8),
            make_ballot(*"CBDA", weight=7),
            make_ballot(*"DCBA", weight=6),
        ]
    )
    assert rank_demotion_stv(profile, 2) == tuple("CABD")


def test_splitting_or_reordering_a_ranking_preserves_stv_seats_and_demotion_scores():
    others = [
        make_ballot("ABCD", weight=9),
        make_ballot(*"ACBD", weight=3),
        make_ballot(*"CDBA", weight=3),
    ]
    combined = RankProfile(ballots=[make_ballot("B", "D", "AC", weight=13), *others])
    split = RankProfile(
        ballots=[
            make_ballot("B", "D", "AC", weight=11),
            *reversed(others),
            make_ballot("B", "D", "AC", weight=2),
        ]
    )

    # B transfers a surplus of three to D. A, C, and D tie, so D is eliminated.
    for profile in (combined, split):
        assert rank_demotion_stv(profile, 2) == tuple("BACD")
        scores = score_demotion_iia(profile, "stv", 2)
        assert (scores.ranking, scores.winner_set) == (3 / 4, 5 / 8)


def test_stv_keeps_zero_vote_continuing_candidates_in_the_final_ranking():
    profile = RankProfile(max_ranking_length=4, ballots=[make_ballot("B", "ACD")])
    assert rank_demotion_stv(profile, 1) == tuple("BACD")


def test_stv_breaks_elimination_ties_lexicographically_after_all_ballots_exhaust():
    profile = RankProfile(
        max_ranking_length=4, candidates=tuple("DCBA"), ballots=[make_ballot("ABCD")]
    )
    assert rank_demotion_stv(profile, 2) == tuple("ABCD")


def test_stv_rejects_transfer_through_an_interior_tie():
    profile = RankProfile(ballots=[make_ballot("AB", "C"), make_ballot("C", "A", "B")])
    with pytest.raises(ValueError, match="interior tied rank"):
        score_demotion_iia(profile, "stv", 1)


def test_stv_surplus_splits_in_proportion_to_the_winners_ballots():
    # A's 11 surplus votes split 2:1. B overtakes C, then D exhausts and C is eliminated.
    profile = RankProfile(
        candidates=tuple("ABCD"),
        ballots=[
            make_ballot("A", "B", weight=30),
            make_ballot("A", "C", weight=15),
            make_ballot("B", weight=24),
            make_ballot("C", weight=26),
            make_ballot("D", weight=5),
        ],
    )
    assert rank_demotion_stv(complete_profile(profile), 2) == tuple("ABCD")


def test_repeated_candidate_is_not_a_weak_order():
    profile = RankProfile(ballots=[make_ballot("A", "AB", "C")])
    with pytest.raises(ValueError, match="more than one ballot rank"):
        score_demotion_iia(profile, "borda", 1)


def test_incomplete_rule_output_is_rejected():
    profile = RankProfile(ballots=[make_ballot(*"ABC")])
    with pytest.raises(ValueError, match="every candidate exactly once"):
        score_demotion_iia(profile, lambda p, seats: "AAB", 1)


@pytest.mark.parametrize("weight", [float("nan"), float("inf")])
def test_invalid_weight_cannot_disappear_when_grouping(weight):
    with pytest.raises(ValueError, match="NaN or infinity"):
        make_ballot(*"ABC", weight=weight)


def test_votekit_rejects_overflow_in_the_total_ballot_weight():
    with np.errstate(over="ignore"), pytest.raises(ProfileError, match="Total ballot weight"):
        RankProfile(ballots=[make_ballot(*"ABC", weight=1e308)] * 2)


@pytest.mark.parametrize(
    ("rule", "reversals", "retention"),
    [
        # Original order followed by survivor orders after demoting A, B, C, D.
        ("plurality", 2, 3),  # BDCA -> BDC, ADC, BDA, BCA
        ("2-approval", 4, 2),  # ABCD -> DBC, DAC, ABD, ABC
        ("3-approval", 6, 2),  # DABC -> BCD, ACD, ABD, ABC
        ("borda", 3, 2.5),  # BDAC -> BDC, ADC, BAD, BCA
    ],
)
def test_scoring_rules_give_tied_candidates_the_lowest_score(rule, reversals, retention):
    profile = RankProfile(
        ballots=[
            make_ballot("AB"),
            make_ballot("D", "C", weight=2),
            make_ballot("C"),
            make_ballot(*"BADC", weight=3),
        ]
    )
    scores = score_demotion_iia(profile, rule, 2)
    assert scores.ranking == pytest.approx(1 - reversals / 12)
    assert scores.winner_set == pytest.approx(retention / 4)


@pytest.mark.parametrize(
    ("rule", "candidates", "ballots", "seats", "retention"),
    [
        ("2-approval", "ABC", ["A", "C"], 2, 2 / 3),
        ("3-approval", "ABCD", ["A", "D"], 2, 1 / 2),
        ("borda", "ABC", ["B", "AB"], 1, 1 / 2),
    ],
)
def test_demotion_can_promote_an_omitted_candidate_into_a_scoring_position(
    rule, candidates, ballots, seats, retention
):
    profile = RankProfile(
        ballots=[make_ballot(*ballot) for ballot in ballots], candidates=tuple(candidates)
    )
    scores = score_demotion_iia(profile, rule, seats)
    assert scores.ranking == pytest.approx(2 / 3)
    assert scores.winner_set == pytest.approx(retention)


def test_borda_limit_is_fixed_even_when_all_ballots_are_shorter():
    profile = RankProfile(
        candidates=tuple("ABCDE"),
        ballots=[
            make_ballot("A", "C", weight=3),
            make_ballot("B", "C", weight=2),
            make_ballot("D", weight=2),
        ],
    )
    # C has five second places. With two permitted ranks A wins 6 to 5, with three C wins 10 to 9.
    for limit, winner in [(2, "A"), (3, "C")]:
        election = build_voting_rule(5, "borda", ballot_limit=limit)(profile)
        assert election.get_elected() == (frozenset(winner),)
        scores = score_observed_profile(profile, "borda", 2, ballot_limit=limit)
        assert scores.ranking[0] == winner
        assert scores.iia.ranking == pytest.approx(29 / 30 if limit == 2 else 1)
        assert scores.iia == score_demotion_iia(
            complete_profile(profile), "borda", 2, ballot_limit=limit
        )


def test_borda_vector_caps_at_the_penultimate_position():
    assert build_borda_vector(8, 5) == [5, 4, 3, 2, 1, 0, 0, 0]
    assert build_borda_vector(8, 6) == [6, 5, 4, 3, 2, 1, 0, 0]
    assert build_borda_vector(5, 6) == build_borda_vector(5) == [4, 3, 2, 1, 0]
    with pytest.raises(ValueError, match="ballot limit"):
        build_borda_vector(5, 0)


def test_borda_ignores_ballot_length_metadata_and_singleton_omissions():
    ballots = [make_ballot(*"AB"), make_ballot(*"CB")]
    full = RankProfile(ballots=[make_ballot(*"ABC"), make_ballot(*"CBA")])
    expected = score_demotion_iia(full, "borda", 1)

    for length in (2, 3):
        profile = RankProfile(ballots=ballots, max_ranking_length=length)
        assert score_demotion_iia(profile, "borda", 1) == expected


@pytest.mark.parametrize("seats", [1, 2])
def test_three_approval_awards_all_three_candidates_a_point_even_on_partial_ballots(seats):
    profile = RankProfile(ballots=[make_ballot("C", weight=3)], candidates=tuple("CBA"))
    election = build_voting_rule(3, "3-approval")(profile, n_seats=seats)
    assert election.election_states[0].scores == {"A": 3, "B": 3, "C": 3}
    assert election.get_ranking() == tuple(map(frozenset, "ABC"))

    original = complete_profile(profile)
    rank = _build_ranking_rule("3-approval", original)
    assert rank(original, seats) == tuple("ABC")
    scores = score_demotion_iia(profile, "3-approval", seats)
    assert scores.ranking == scores.winner_set == 1


def test_three_approval_counts_omissions_only_when_the_cutoff_reaches_last_place():
    vote = build_voting_rule(4, "3-approval")
    ballots = [make_ballot("C", weight=2), make_ballot("A", "B", "D")]
    profile = RankProfile(ballots=ballots, candidates=tuple("ABCD"))
    assert vote(profile).election_states[0].scores == {"A": 1, "B": 1, "C": 2, "D": 1}

    reduced = RankProfile(ballots=[make_ballot("C", weight=2), make_ballot("A", "B")])
    assert vote(reduced).election_states[0].scores == {"A": 3, "B": 3, "C": 3}


def test_completion_groups_equivalent_explicit_and_implicit_bottom_ties():
    profile = RankProfile(
        max_ranking_length=3, ballots=[make_ballot("A"), make_ballot("A", "BC", weight=2)]
    )
    completed = complete_profile(profile, group=True)
    assert completed.ballots == (make_ballot("A", "BC", weight=3),)
    assert completed.max_ranking_length == 3


@pytest.mark.parametrize("rule", ["borda", "stv"])
def test_all_blank_ballots_leave_the_survivor_order_unchanged(rule):
    profile = RankProfile(ballots=[make_ballot()], candidates=tuple("ABC"))
    scores = score_demotion_iia(profile, rule, 1)
    assert scores.ranking == scores.winner_set == 1


def test_ranked_pairs_includes_declared_candidates_without_votes():
    profile = RankProfile(
        candidates=tuple("CADB"),
        ballots=[
            make_ballot("D", "B", "C"),
            make_ballot("D", weight=7),
            make_ballot("C", "D", weight=10),
        ],
    )
    ranking = build_voting_rule(4, "ranked-pairs")(profile).get_ranking()
    assert ranking == tuple(map(frozenset, "CDBA"))


@pytest.mark.parametrize("rule", NON_RANDOM_RULE_ORDER)
def test_mixed_labels_follow_votekits_tie_order(rule):
    profile = RankProfile(
        candidates=("A", 2, 3),
        ballots=[RankBallot(ranking=(frozenset({"A", 2, 3}),))],
        max_ranking_length=3,
    )
    rank = _build_ranking_rule(rule, profile)
    assert rank(profile, 1) == (2, 3, "A")
