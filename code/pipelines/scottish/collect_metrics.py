"""Collect Scottish election statistics across metrics and rules."""

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import cast

from joblib import Parallel, delayed
from joblib_progress import joblib_progress
from votekit.cvr_loaders import load_scottish

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from voting_metrics_main_code.constants import RULE_ORDER, AllowedRule
from voting_metrics_main_code.demotion_iia import score_observed_profile
from voting_metrics_main_code.replication import ROOT, new_data_file, task_seed


def compute_results_single_file(
    path: Path, rules: tuple[AllowedRule, ...], *, seed: int = 0
) -> dict[AllowedRule, dict[str, float]]:
    """Compute all four scores together so each rule uses a single original ranking."""
    with contextlib.redirect_stdout(None):
        profile, seats = load_scottish(path)[:2]
    scores = {}
    for rule in rules:
        draw_seed = task_seed(path.parent.name, path.stem, rule, seats, "demotion", seed=seed)
        result = score_observed_profile(profile, rule, seats, seed=draw_seed)
        scores[rule] = {
            "sigma_IIA_average": result.iia.ranking,
            "sigma_IIA_winner_set_average": result.iia.winner_set,
            "sigma_UM_worst_case_asin": result.ranking_um,
            "sigma_UM_winner_set_worst_case_asin": result.winner_set_um,
        }
    return scores


def main(
    *, data_root: Path = ROOT / "data", output_root: Path = ROOT, seed: int = 0, n_jobs: int = 1
) -> None:
    """Save primary Scottish metrics by rule and tiebreak, skipping existing output files.

    Args:
        data_root (Path, optional): Directory containing election inputs. Defaults to ROOT / "data".
        output_root (Path, optional): Run root containing stats, plots, and tables. Defaults to
            ROOT.
        seed (int, optional): Base seed for independent task streams. Defaults to 0.
        n_jobs (int, optional): Number of parallel workers. Defaults to 1.

    Raises:
        ValueError: No Scottish election CSVs match the supported candidate counts.
    """
    output_root = output_root.resolve()
    data_root = data_root.resolve()
    if n_jobs < 1:
        raise ValueError("n_jobs must be positive")

    stats_dir = output_root / "stats/scottish_stats"
    paths = sorted(
        path
        for count in range(3, 15)
        for path in (data_root / "scot-elex" / f"{count}_cands").glob("*.csv")
    )
    if not paths:
        raise ValueError(f"No Scottish election CSVs found under {data_root / 'scot-elex'}")

    outputs = {}
    for rule in RULE_ORDER:
        for metric in (
            "sigma_IIA_average",
            "sigma_IIA_winner_set_average",
            "sigma_UM_worst_case_asin",
            "sigma_UM_winner_set_worst_case_asin",
        ):
            filename = f"METRIC_{metric}__ELECTION_TYPE_{rule}__TIEBREAK_lex_output.json"
            output = stats_dir / metric / rule / filename
            if output.exists() or output.is_symlink():
                print(f"Skipping existing result: {output}. Move it manually to recompute.")
            else:
                outputs[rule, metric] = output

    if not outputs:
        return
    rules = tuple(dict.fromkeys(rule for rule, _ in outputs))
    with joblib_progress(total=len(paths), description="Scoring Scottish elections"):
        results = cast(
            list[dict[AllowedRule, dict[str, float]]],
            Parallel(n_jobs=n_jobs)(
                delayed(compute_results_single_file)(path, rules, seed=seed) for path in paths
            ),
        )

    for (rule, metric), output in outputs.items():
        by_count: dict[str, dict[str, float]] = {}
        for path, scores in zip(paths, results, strict=True):
            count = path.parent.name.split("_")[0]
            by_count.setdefault(count, {})[path.stem] = scores[rule][metric]

        with new_data_file(output) as temporary:
            temporary.write_text(json.dumps(by_count, indent=4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()
    main(data_root=args.data_dir, output_root=args.output_dir, seed=args.seed, n_jobs=args.n_jobs)
