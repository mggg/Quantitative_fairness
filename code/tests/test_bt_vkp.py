"""Check seeded BT profile generation and the four election scores."""

from math import asin, pi, sqrt
from pathlib import Path

import pytest
from joblib import Parallel, delayed
from votekit import RankBallot, RankProfile

from pipelines.bradley_terry.generate_profiles import generate_and_save_profile
from pipelines.bradley_terry.score_profile import score_profile
from voting_metrics_main_code.constants import NON_RANDOM_RULE_ORDER
from voting_metrics_main_code.demotion_iia import score_demotion_iia
from voting_metrics_main_code.fairness_metric import sigma_UM, sigma_UM_winner_set
from voting_metrics_main_code.replication import load_rank_profile, profile_paths
from voting_metrics_main_code.voting_rules import build_voting_rule


def test_bt_scores_for_a_majority_cycle():
    profile = RankProfile(
        candidates=tuple("CBA"),
        ballots=[
            RankBallot(ranking=tuple(map(frozenset, order)), weight=weight)
            for order, weight in [("ABC", 2), ("BCA", 3), ("CAB", 4)]
        ],
    )
    # Borda ranks C > A > B. Only demoting A reverses a pair, putting B ahead of C.
    # Four of nine voters prefer C to B, the least supported comparison for both UM scores.
    agreement = 2 / pi * asin(sqrt(8 / 9))
    assert score_profile(profile, "borda", 1) == pytest.approx((2 / 3, 1 / 2, agreement, agreement))


@pytest.mark.parametrize("rule", NON_RANDOM_RULE_ORDER)
@pytest.mark.parametrize("seats", [1, 2, 3])
def test_joint_scores_match_literal_elections_with_a_majority_cycle(rule, seats):
    # A, B and C form a cycle of equal margins. Each ties D head to head.
    profile = RankProfile(
        candidates=tuple("DCBA"),
        ballots=[
            RankBallot(ranking=tuple(map(frozenset, order)), weight=2)
            for order in ("ABCD", "BCAD", "CABD", "DABC", "DBCA", "DCAB")
        ],
    )
    election = build_voting_rule(4, rule)
    demotion = score_demotion_iia(profile, rule, seats)
    expected = (
        demotion.ranking,
        demotion.winner_set,
        sigma_UM(profile, election, seats),
        sigma_UM_winner_set(profile, election, seats),
    )
    assert score_profile(profile, rule, seats) == pytest.approx(expected)


def test_three_approval_with_three_candidates_ranks_lexicographically_after_every_demotion():
    profile = RankProfile(ballots=[RankBallot(ranking=tuple(map(frozenset, "CBA")))])

    # The fixed order A > B > C reverses every unanimous comparison.
    assert score_profile(profile, "3-approval", 2) == (1, 1, 0, 0)


def test_random_baseline_uses_the_same_original_ranking_for_um_and_iia():
    # The original draw CADB reverses B and D but leaves both winners above both nonwinners.
    profile = RankProfile(
        candidates=tuple("DCBA"),
        ballots=[RankBallot(ranking=tuple(map(frozenset, "CABD")))],
    )
    scores = score_profile(profile, "random", 2, seed=4)
    assert scores == pytest.approx((2 / 3, 3 / 4, 0, 1))

    demotion = score_demotion_iia(profile, "random", 2, seed=4)
    assert (demotion.ranking, demotion.winner_set) == pytest.approx(scores[:2])


def test_bt_rejects_incomplete_ballots_before_counting_pairs():
    profile = RankProfile(ballots=[RankBallot(ranking=(frozenset("A"),))], candidates=tuple("ABC"))
    with pytest.raises(ValueError, match="complete strict rankings"):
        score_profile(profile, "borda", 1)


def test_seeded_generation_replays_both_files_across_workers_and_resume(tmp_path: Path):
    def generate(root: Path, jobs: int, seed: int) -> dict[Path, bytes]:
        Parallel(n_jobs=jobs)(
            delayed(generate_and_save_profile)(
                2,
                2,
                100,
                0.5,
                0.7,
                0.9,
                1,
                1,
                1,
                1,
                index,
                root / "preference_profiles",
                seed=seed,
            )
            for index in range(3)
        )
        return {
            path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()
        }

    expected = generate(tmp_path / "serial", 1, 42)
    parallel = tmp_path / "parallel"
    assert len(expected) == 6
    assert generate(parallel, 2, 42) == expected
    for path in parallel.rglob("profile_1.*"):
        path.unlink()
    next(parallel.rglob("profile_1_utilities.csv")).unlink()
    assert generate(parallel, 1, 42) == expected
    assert generate(tmp_path / "different", 1, 43) != expected


def test_archive_and_generated_samples_are_read_separately(tmp_path: Path):
    profile = RankProfile(ballots=[RankBallot(ranking=tuple(map(frozenset, "ABC")))])
    archived = tmp_path / "profile_0.csv"
    profile.to_csv(archived)
    assert profile_paths(tmp_path) == [archived]
    assert load_rank_profile(archived).ballots == profile.ballots

    profile.to_vkp(archived.with_suffix(".vkp"))
    with pytest.raises(ValueError, match="separate folders"):
        profile_paths(tmp_path)


def test_random_rule_elects_the_requested_number_of_candidates():
    profile = RankProfile(ballots=[RankBallot(ranking=tuple(map(frozenset, "ABCD")))])
    rule = build_voting_rule(4, "random", rng_seed=27)
    assert len(rule(profile, n_seats=3).get_elected()) == 3
