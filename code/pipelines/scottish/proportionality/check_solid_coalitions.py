"""Count proportionality-for-solid-coalitions (PSC) failures by rule on the Scottish elections.

A solid coalition for a candidate set T consists of voters who rank every member of T ahead of
every outsider. On the Scottish ballots, those voters can be identified by their first |T|
choices, in any order. A truncated ballot supplies evidence only for prefixes it contains, so
the observed violations give a lower bound on those that a completion of the ballots could reveal.

If the coalition's weight exceeds l quotas and T contains at least l candidates, PSC requires
the committee to include at least l members of T. Each election-rule row records whether any
coalition falls short under the strict Droop quota (violation) or the strict Hare quota (hare).
For total ballot weight n and k seats, these quotas are n/(k+1) and n/k, respectively.
The violation_l2 flag restricts the Droop check to coalitions entitled to at least two seats.
The ladder flag identifies elections whose head-to-head majorities form a strict total order.

Usage:
    python check_solid_coalitions.py [--data-dir DIR] [--output CSV]
"""

import argparse
import contextlib
import math
import re
import sys
from collections import defaultdict
from glob import escape, glob
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from votekit.cvr_loaders import load_scottish

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from voting_metrics_main_code.constants import AllowedRule
from voting_metrics_main_code.replication import ROOT
from voting_metrics_main_code.voting_rules import build_voting_rule

RULES: list[AllowedRule] = ["ranked-pairs", "borda", "3-approval", "2-approval", "plurality", "stv"]


def collect_solid_coalitions(profile) -> dict[frozenset, float]:
    """Sum the ballot weight supporting each observed set of top choices.

    A ballot contributes its full weight to each successive prefix. For example, A > B > C
    and B > A > C both support {A, B} even though they support different singletons. A ballot
    listing only A contributes to {A} and supplies no evidence about its voter's next choice.

    Args:
        profile (RankProfile): Weighted rankings from one election.

    Returns:
        dict[frozenset[str], float]: Total supporting weight keyed by candidate set.
            Each key ends at a complete rank, so a prefix always includes an entire tied rank.
    """
    weights: dict[frozenset, float] = defaultdict(float)
    for ballot in profile.ballots:
        prefix: set[str] = set()
        for rank in ballot.ranking:
            prefix |= set(rank)
            weights[frozenset(prefix)] += float(ballot.weight)

    return weights


def find_worst_violation(coalitions, winners: set[str], quota: float, min_entitled=1):
    """Find the greatest number of seats by which a coalition falls short of its entitlement.

    With a strict quota, a coalition earns its l-th seat only when its weight exceeds l times
    the quota. The largest such integer is ceil(weight / quota) - 1, capped at the number of
    candidates in the set. For example, with quota 10, a set of three candidates supported
    by weight 20 is entitled to one seat. At weight 21 it is entitled to two, so electing one
    of the three leaves a shortfall of one seat.

    Args:
        coalitions (dict[frozenset[str], float]): Supporting ballot weight for each candidate set.
        winners (set[str]): Elected candidates in the committee being evaluated.
        quota (float): Positive ballot weight per quota.
        min_entitled (int, optional): Smallest seat entitlement to consider. Defaults to 1.

    Returns:
        tuple[int, frozenset[str], float, int] | None: Seats short, candidate set, supporting
            weight in quotas, and seats entitled, in that order. Equal shortfalls retain the
            first set in iteration order. Returns None if every qualifying set has enough winners.
    """
    worst = None
    for cands, weight in coalitions.items():
        entitled = min(len(cands), math.ceil(weight / quota) - 1)
        if entitled < min_entitled:
            continue

        shortfall = entitled - len(cands & winners)
        if shortfall > 0 and (worst is None or shortfall > worst[0]):
            worst = (shortfall, cands, weight / quota, entitled)

    return worst


def is_ladder_profile(profile) -> bool:
    """Determine whether the weighted head-to-head results give a strict candidate order.

    Each ballot counts its full weight for the higher-ranked candidate in a pair. A listed
    candidate outranks an omitted one. A ballot omitting both contributes to neither side.

    Args:
        profile (RankProfile): Weighted, possibly truncated rankings with one candidate per
            rank, as supplied by the Scottish election loader.

    Returns:
        bool: True if every pair has a majority among the ballots expressing a preference
            between them and all those majorities are consistent with a single ordering.
    """
    cands = list(profile.candidates)
    prefers: dict[tuple[str, str], float] = defaultdict(float)
    for ballot in profile.ballots:
        ranked = [c for rank in ballot.ranking for c in rank]
        position = {c: i for i, c in enumerate(ranked)}
        for a in ranked:
            for b in cands:
                if b != a and (b not in position or position[a] < position[b]):
                    prefers[(a, b)] += float(ballot.weight)

    beaten_by: dict[str, set[str]] = {c: set() for c in cands}
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            ab, ba = prefers[(a, b)], prefers[(b, a)]
            if ab == ba:
                return False

            winner, loser = (a, b) if ab > ba else (b, a)
            beaten_by[loser].add(winner)

    try:
        TopologicalSorter(beaten_by).prepare()
    except CycleError:
        return False

    return True


def check_election(path: str) -> list[dict]:
    """Evaluate PSC for each rule's committee in one Scottish ward election.

    Args:
        path (str): Scottish election CSV in a <count>_cands directory. The filename must
            contain the election year between underscores, as in aberdeen_2017_ward12.csv.

    Returns:
        list[dict]: One row per rule in RULES order, with election metadata, the three PSC
            failure flags, and the ladder classification. For the coalition with the largest
            Droop shortfall, the row also gives the shortfall, seat entitlement, candidate count,
            candidate party labels, and supporting weight in quotas (rounded to three decimals).
            These fields are present only for Droop failures.
    """
    with contextlib.redirect_stdout(None):
        profile, seats, _, cand_to_party, _ = load_scottish(path)
    year = re.search(r"_(\d{4})_", Path(path).stem)
    if year is None:
        raise ValueError(f"Missing election year in {path}")
    n_cands = int(Path(path).parent.name.split("_")[0])
    n = float(profile.total_ballot_wt)
    droop, hare = n / (seats + 1), n / seats
    coalitions = collect_solid_coalitions(profile)
    ladder = is_ladder_profile(profile)

    rows = []
    for rule in RULES:
        factory = build_voting_rule(n_cands, rule, tiebreak="lex")
        with contextlib.redirect_stdout(None):
            winners = {str(c) for s in factory(profile, n_seats=seats).get_elected() for c in s}
        worst = find_worst_violation(coalitions, winners, droop)

        row = {"election": Path(path).stem, "year": int(year[1]),
               "seats": seats, "n_cands": n_cands, "rule": rule, "ladder": ladder,
               "violation": worst is not None,
               "violation_l2": find_worst_violation(coalitions, winners, droop, 2) is not None,
               "hare": find_worst_violation(coalitions, winners, hare) is not None}
        if worst is not None:
            shortfall, cands, quotas, entitled = worst
            parties = sorted({cand_to_party[c] for c in cands})
            row |= {"shortfall": shortfall, "coalition_size": len(cands),
                    "coalition_quotas": round(quotas, 3), "entitled": entitled,
                    "coalition_parties": "; ".join(parties)}
        rows.append(row)

    return rows


def summarize(df: pd.DataFrame) -> None:
    """Print ward-election counts for each rule and the yearly breakdown of Droop failures.

    The on_ladders column counts Droop failures in ladder profiles. The wards row gives the
    number of distinct elections in each year, counting each election once across rules.

    Args:
        df (pd.DataFrame): One row per election and rule from check_election, covering all RULES.
    """
    by_rule = df.groupby("rule", sort=False)
    table = pd.DataFrame({
        "psc_failures": by_rule.violation.sum(),
        "on_ladders": (df.violation & df.ladder).groupby(df.rule, sort=False).sum(),
        "hare": by_rule.hare.sum(),
        "l2_failures": by_rule.violation_l2.sum(),
    })
    print(table.to_string(), "\n")
    print("Droop failures by year:")
    print(pd.crosstab(df.rule, df.year, values=df.violation, aggfunc="sum").loc[RULES].to_string())
    print(df.groupby("year").election.nunique().rename("wards").to_frame().T.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "scot-elex")
    parser.add_argument("--output", type=Path, default=ROOT / "stats" / "scottish_stats"
                        / "proportionality" / "solid_coalition_results.csv")
    args = parser.parse_args()

    paths = sorted(glob(f"{escape(str(args.data_dir))}/*_cands/*.csv"))
    results = Parallel(n_jobs=-1)(delayed(check_election)(p) for p in paths)
    df = pd.DataFrame([row for rows in results for row in rows])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    summarize(df)


if __name__ == "__main__":
    main()
