"""Compare each rule's committee party makeup to STV's on the Scottish elections.

STV supplies the baseline seat count for each party in each ward. A positive change means the
comparison rule awards that party more seats than STV does. The party with the most first
preferences is tracked separately to show how often it gains or loses a seat. Each independent
counts as a one-candidate party within the ward.

Usage:
    python compare_party_makeup.py [--data-dir DIR] [--output CSV]
"""

import argparse
import contextlib
import sys
from collections import Counter
from glob import escape, glob
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from votekit.cvr_loaders import load_scottish

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from voting_metrics_main_code.constants import AllowedRule
from voting_metrics_main_code.replication import ROOT
from voting_metrics_main_code.voting_rules import build_voting_rule

RULES: list[AllowedRule] = ["ranked-pairs", "borda", "3-approval", "2-approval", "plurality"]


def party_of(cand: str, cand_to_party: dict[str, str]) -> str:
    """Return the recorded party label, giving each independent a distinct 'Ind: <name>' label."""
    party = cand_to_party[cand]
    return f"Ind: {cand}" if party.startswith("Independent (Ind)") else party


def compare_election(path: str) -> list[dict]:
    """Compare each rule's party seat counts with STV's in one Scottish ward election.

    The largest party is the one with the greatest total ballot weight ranking one of its
    candidates first. If parties tie, the first encountered in the profile takes that label.
    Each rule uses lexicographic tie-breaking when electing its committee.

    Args:
        path (str): Scottish election CSV in a <count>_cands directory.

    Returns:
        list[dict]: One row per comparison rule, in RULES order. Each row gives the election,
            seat count, rule, and whether any party's seat count differs. It names the largest
            party, gives its signed seat change, and counts the parties seated under each rule
            and STV. The seat_changes field lists only parties whose counts differ, with signed
            changes relative to STV (for example, 'Labour:+1; SNP:-1').
    """
    with contextlib.redirect_stdout(None):
        profile, seats, _, cand_to_party, _ = load_scottish(path)
    n_cands = int(Path(path).parent.name.split("_")[0])

    first_prefs: Counter = Counter()
    for ballot in profile.ballots:
        if ballot.ranking:
            for cand in ballot.ranking[0]:
                first_prefs[party_of(str(cand), cand_to_party)] += float(ballot.weight)
    largest = first_prefs.most_common(1)[0][0]

    def seats_by_party(rule: AllowedRule) -> Counter:
        """Count the ward's elected candidates by party, counting each independent separately."""
        factory = build_voting_rule(n_cands, rule, tiebreak="lex")
        with contextlib.redirect_stdout(None):
            winners = [c for s in factory(profile, n_seats=seats).get_elected() for c in s]
        return Counter(party_of(str(c), cand_to_party) for c in winners)

    stv = seats_by_party("stv")
    rows = []
    for rule in RULES:
        other = seats_by_party(rule)
        parties = set(stv) | set(other)
        diff = {p: other[p] - stv[p] for p in parties if other[p] != stv[p]}

        rows.append({"election": Path(path).stem, "seats": seats, "rule": rule,
                     "differs": bool(diff), "largest_party": largest,
                     "largest_change": other[largest] - stv[largest],
                     "parties_seated_rule": len(other), "parties_seated_stv": len(stv),
                     "seat_changes": "; ".join(f"{p}:{d:+d}" for p, d in sorted(diff.items()))})

    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Count the ward elections in which each rule changes party representation relative to STV.

    Args:
        df (pd.DataFrame): One row per ward election and comparison rule from compare_election.

    Returns:
        pd.DataFrame: Counts indexed by rule in input order. wards_differ counts any change in
            party seat totals, including transfers that leave the number of seated parties
            unchanged. The other columns count wards where the largest party gains or loses
            seats and where the rule seats fewer or more distinct parties than STV.
    """
    flags = df.assign(
        largest_gains=df.largest_change > 0,
        largest_loses=df.largest_change < 0,
        fewer_parties=df.parties_seated_rule < df.parties_seated_stv,
        more_parties=df.parties_seated_rule > df.parties_seated_stv,
    )
    columns = ["differs", "largest_gains", "largest_loses", "fewer_parties", "more_parties"]
    return flags.groupby("rule", sort=False)[columns].sum().rename(columns={"differs": "wards_differ"})


def tally_party_changes(df: pd.DataFrame) -> pd.DataFrame:
    """Sum each party's signed seat changes relative to STV across ward elections.

    Args:
        df (pd.DataFrame): Ward-rule rows from compare_election with at least one party seat
            change for each rule in RULES.

    Returns:
        pd.DataFrame: Net seats by party (rows) and rule (columns in RULES order), pooling
            independents into one row. Gains and losses across wards can cancel. Parties with
            recorded changes are ordered by the sum of their absolute net changes across rules.
    """
    records = []
    for rule, changes in df[df.differs][["rule", "seat_changes"]].itertuples(index=False):
        for item in changes.split("; "):
            party, delta = item.rsplit(":", 1)
            party = "Independent" if party.startswith("Ind: ") else party
            records.append({"rule": rule, "party": party, "delta": int(delta)})

    tally = pd.DataFrame(records).pivot_table(index="party", columns="rule", values="delta",
                                              aggfunc="sum", fill_value=0)
    return tally.loc[tally.abs().sum(axis=1).sort_values(ascending=False).index][RULES]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "scot-elex")
    parser.add_argument("--output", type=Path, default=ROOT / "stats" / "scottish_stats"
                        / "proportionality" / "party_makeup_results.csv")
    args = parser.parse_args()

    paths = sorted(glob(f"{escape(str(args.data_dir))}/*_cands/*.csv"))
    results = Parallel(n_jobs=-1)(delayed(compare_election)(p) for p in paths)
    df = pd.DataFrame([row for rows in results for row in rows])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    print(summarize(df).to_string(), "\n")
    print("Net seats vs STV, summed over wards:")
    print(tally_party_changes(df).head(10).to_string())


if __name__ == "__main__":
    main()
