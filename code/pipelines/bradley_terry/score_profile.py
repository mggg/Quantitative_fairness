"""Compute demotion IIA and UM for complete BT profiles.

All equation and result numbers refer to `documentation/iia_and_um.pdf`.
"""

from itertools import combinations
from typing import NamedTuple

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from votekit import RankProfile
from votekit.constants import EMPTY_SET_ID
from votekit.graphs.pairwise_comparison_graph import get_dominating_tiers_digraph
from votekit.types import Candidate
from votekit.utils import sort_candidates_pseudo_lexicographically as sort_candidates
from voting_metrics_main_code.constants import AllowedRule
from voting_metrics_main_code.demotion_iia import (
    _build_ranking_rule,
    _demote_candidate,
    compare_demotions,
    draw_random_rankings,
)
from voting_metrics_main_code.fairness_metric import _asin_interpolation


class ProfileScores(NamedTuple):
    demotion_iia: float
    demotion_iia_winner_set: float
    ranking_um: float
    winner_set_um: float


def score_profile(
    profile: RankProfile, rule: AllowedRule, n_seats: int, *, seed: int | None = None
) -> ProfileScores:
    """Score a BT sample using the ranking f(P) and the pairwise preference counts Q(P).

    See equations (1) and (2) for the ranking scores. Winner-set UM compares winners only with
    nonwinners.

    Args:
        profile (RankProfile): Complete, strictly ranked BT ballots with integer counts.
        rule (AllowedRule): Election rule with lexicographic tie breaks or the random baseline.
        n_seats (int): Number of seats, strictly below the candidate count.
        seed (int | None, optional): Seed for the random baseline. Defaults to None.
            Both UM scores use the original ranking drawn for IIA.

    Returns:
        ProfileScores: Ranking and winner-set scores for demotion IIA and unanimity.

    Raises:
        ValueError: The profile, rule or seat count is outside the BT experiment.
    """
    tau = sort_candidates(profile.candidates)
    m = len(tau)
    n = float(profile.total_ballot_wt)

    if m < 3 or not 1 <= n_seats < m:
        raise ValueError(
            "BT scoring requires at least three candidates and 1 <= seats < candidates."
        )

    rankings, weights, Q = _tally_ballots(profile, tau)

    if rule == "random":
        f_P, demotions = draw_random_rankings(profile, seed=seed)

    elif rule == "ranked-pairs":
        MM = Q - Q.T
        f_P = _rank_pairs(tau, MM)
        demotions = ((C, _rank_pairs(tau, MM, C)) for C in tau)

    elif rule == "stv":
        rank = _build_ranking_rule(rule, profile)
        f_P = rank(profile, n_seats)
        demotions = ((C, rank(_demote_candidate(profile, C), n_seats)) for C in tau)

    else:
        scores, gains = _positional_scores(rule, rankings, weights, Q)
        f_P = tuple(tau[i] for i in np.argsort(-scores, stable=True))
        demotions = (
            (C, tuple(tau[i] for i in np.argsort(-new_scores, stable=True)))
            for C, new_scores in zip(tau, scores + gains)
        )

    iia = compare_demotions(f_P, demotions, n_seats)

    order = [tau.index(candidate) for candidate in f_P]
    Q_ranked = Q[np.ix_(order, order)]
    M = Q_ranked[np.triu_indices(m, 1)].min() / n
    M_winner_set = Q_ranked[:n_seats, n_seats:].min() / n

    return ProfileScores(
        iia.ranking,
        iia.winner_set,
        _asin_interpolation(M),
        _asin_interpolation(M_winner_set),
    )


def _tally_ballots(profile: RankProfile, tau: list[Candidate]) -> tuple[NDArray, NDArray, NDArray]:
    """Index each BT permutation and compute Q(P) from Definition 1.3.

    Args:
        profile (RankProfile): Simulated ballots with integer weights.
        tau (list[Candidate]): Candidates in lexicographic tiebreak order.

    Returns:
        tuple[NDArray, NDArray, NDArray]: Candidate indices in ballot order, ballot weights and
            the pairwise preference count matrix Q(P) in order tau.

    Raises:
        ValueError: A row is not a complete permutation or the voter counts are invalid.
    """
    m = len(tau)
    n = float(profile.total_ballot_wt)
    matrix = profile.to_matrix()
    weights = matrix.voter_weight_data.weights.astype(float, copy=False)

    if n <= 0 or not (weights == np.floor(weights)).all():
        raise ValueError("BT samples require integer counts with positive total weight.")

    indices = {frozenset({candidate}): i for i, candidate in enumerate(tau)}
    lookup = np.array([indices.get(tier, -1) for tier in matrix.cand_sets])
    rankings = lookup[matrix.rankings - EMPTY_SET_ID]

    if rankings.shape[1] != m or not (np.sort(rankings, axis=1) == np.arange(m)).all():
        raise ValueError("BT samples require complete strict rankings.")

    positions = np.argsort(rankings, axis=1).T.copy()

    Q = np.zeros((m, m))
    for A, B in combinations(range(m), 2):
        Q[A, B] = np.sum(weights, where=positions[A] < positions[B])
        Q[B, A] = n - Q[A, B]

    return rankings, weights, Q


def _positional_scores(
    rule: AllowedRule, rankings: NDArray, weights: NDArray, Q: NDArray
) -> tuple[NDArray, NDArray]:
    """Compute every survivor's change in score without constructing new ballots.

    See Proposition 3.1 for Borda and the proof of Theorem 3.3 for Pick k.

    Args:
        rule (AllowedRule): Borda or Pick k, with k = 1 for plurality.
        rankings (NDArray): One permutation of candidate indices per row.
        weights (NDArray): Voter counts in ballot order.
        Q (NDArray): Pairwise preference counts in the same candidate order as the rankings.

    Returns:
        tuple[NDArray, NDArray]: Original scores and a matrix whose entry gains[C, A] is A's gain
            when C is demoted. The diagonal is unused because the comparison excludes C.

    Raises:
        ValueError: The rule is neither Borda nor a supported Pick k rule.
    """
    if rule == "borda":
        return Q.sum(axis=1), Q

    approvals = {"plurality": 1, "2-approval": 2, "3-approval": 3}
    if rule not in approvals:
        raise ValueError(f"Unsupported BT rule: {rule}")

    k = approvals[rule]
    m = rankings.shape[1]
    s_k = np.zeros(m)
    gains = np.zeros((m, m))

    for approved in rankings[:, :k].T:
        s_k += np.bincount(approved, weights, minlength=m)

        if k < m:
            np.add.at(gains, (approved, rankings[:, k]), weights)

    return s_k, gains


def _rank_pairs(
    tau: list[Candidate], MM: NDArray, C: Candidate | None = None
) -> tuple[Candidate, ...]:
    """Lock victories in VoteKit's order and rank the surviving candidates by dominance.

    See Proposition 2.1 for the effect of demoting C on the margins. Equal margins retain
    VoteKit's pair enumeration order.

    Args:
        tau (list[Candidate]): Candidates in lexicographic tiebreak order.
        MM (NDArray): Original margins MM(P) = Q(P) - Q(P)^T in order tau.
        C (Candidate | None, optional): Candidate to demote. Defaults to None.

    Returns:
        tuple[Candidate, ...]: The full ranking f(P) if C is None, otherwise the restriction of
            f(P{down}C) to the surviving candidates.
    """
    survivors = [candidate for candidate in tau if candidate != C]
    victories = {}
    for A, B in combinations(survivors, 2):
        margin = MM[tau.index(A), tau.index(B)]
        if margin:
            victories[(A, B) if margin > 0 else (B, A)] = abs(margin)

    graph = nx.DiGraph()
    graph.add_nodes_from(survivors)
    for winner, loser in sorted(victories, key=victories.__getitem__, reverse=True):
        if not nx.has_path(graph, loser, winner):
            graph.add_edge(winner, loser)

    return tuple(
        candidate
        for tier in get_dominating_tiers_digraph(graph)
        for candidate in sort_candidates(tier)
    )
