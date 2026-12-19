"""Check seeded BT profile generation and the four election scores."""

from math import asin, pi, sqrt
from pathlib import Path

import pytest
from joblib import Parallel, delayed
from votekit import RankBallot, RankProfile

from pipelines.bradley_terry.generate_profiles import generate_and_save_profile
from pipelines.bradley_terry.score_profile import score_profile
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
