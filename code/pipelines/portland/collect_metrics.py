"""Collect Portland election statistics across rules and metrics."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from voting_metrics_main_code.constants import NON_RANDOM_RULE_ORDER
from voting_metrics_main_code.demotion_iia import score_city_profile
from voting_metrics_main_code.replication import (
    ROOT,
    cleaned_profile_path,
    load_rank_profile,
    new_data_file,
)


def main(*, data_root: Path = ROOT / "data", output_root: Path = ROOT, seed: int = 0) -> None:
    """Save four primary metric scores for each Portland district and voting rule.

    Args:
        data_root (Path, optional): Directory containing election inputs. Defaults to ROOT / "data".
        output_root (Path, optional): Run root containing stats, plots, and tables. Defaults to
            ROOT.
        seed (int, optional): Base seed for independent task streams. Defaults to 0.
    """
    output_root = output_root.resolve()
    data_root = data_root.resolve()

    output_folder = (output_root / "stats/portland_stats").resolve()
    output_folder.mkdir(parents=True, exist_ok=True)

    districts = ["D1", "D2", "D3", "D4"]
    for election_name in NON_RANDOM_RULE_ORDER:
        output_file = output_folder / f"{election_name}_output.json"

        if output_file.exists() or output_file.is_symlink():
            print(f"Skipping existing result: {output_file}. Move it manually to recompute.")
            continue

        portland_election_stats = {}

        for district in districts:
            print(f"Processing {election_name} for {district}")
            profile = load_rank_profile(cleaned_profile_path(data_root, f"Portland_{district}"))
            portland_election_stats[district] = score_city_profile(
                profile, election_name, n_seats=3, ballot_limit=6, seed=seed
            )

        with new_data_file(output_file) as temporary_file, temporary_file.open("w") as scores_file:
            json.dump(portland_election_stats, scores_file, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(data_root=args.data_dir, output_root=args.output_dir, seed=args.seed)
