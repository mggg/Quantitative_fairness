"""Configure individual BT metrics for profile collectors."""

import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, TypeAlias, cast, get_args

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from voting_metrics_main_code.constants import InterpolationType, MetricVariant
from voting_metrics_main_code.fairness_metric import (
    sigma_IIA,
    sigma_IIA_all_subset,
    sigma_IIA_random,
    sigma_IIA_winner_set,
    sigma_IIA_winner_set_all_subset,
    sigma_IIA_winner_set_random,
    sigma_UM,
    sigma_UM_winner_set,
)

UMMetricName: TypeAlias = Literal["sigma_UM", "sigma_UM_winner_set", "ranking_um", "winner_set_um"]
IIAMetricName: TypeAlias = Literal[
    "demotion_iia",
    "demotion_iia_winner_set",
    "sigma_IIA",
    "sigma_IIA_all_subset",
    "sigma_IIA_winner_set",
    "sigma_IIA_winner_set_all_subset",
]


@dataclass(frozen=True)
class UMMetric:
    """UM scores require an aggregation variant and an interpolation."""

    name: UMMetricName
    variant: MetricVariant
    interpolation: InterpolationType


@dataclass(frozen=True)
class IIAMetric:
    """IIA scores use an aggregation variant without interpolation."""

    name: IIAMetricName
    variant: MetricVariant


MetricSpec: TypeAlias = UMMetric | IIAMetric

PRIMARY_METRICS: tuple[MetricSpec, ...] = (
    UMMetric("ranking_um", "worst_case", "asin"),
    UMMetric("winner_set_um", "worst_case", "asin"),
    IIAMetric("demotion_iia", "average"),
    IIAMetric("demotion_iia_winner_set", "average"),
)


def parse_metric_spec(metric: str, variant: str, interpolation: str) -> MetricSpec:
    """Validate CLI metric settings; IIA ignores the historical interpolation option.

    Args:
        metric (str): UM or IIA metric identifier from the collector CLI.
        variant (str): Aggregation token, 'average' or 'worst_case'.
        interpolation (str): UM interpolation token; ignored for IIA metrics.

    Returns:
        MetricSpec: Validated UM settings with interpolation, or IIA settings without it.

    Raises:
        ValueError: The metric, aggregation variant, or UM interpolation is unsupported.
    """
    if variant not in get_args(MetricVariant):
        raise ValueError(f"Unknown metric variant: {variant}")

    for spec in PRIMARY_METRICS:
        if metric == spec.name:
            if variant != spec.variant or (
                isinstance(spec, UMMetric) and interpolation != spec.interpolation
            ):
                raise ValueError(f"Expected {spec} for the primary BT analysis.")
            return spec

    if metric in get_args(UMMetricName):
        if interpolation not in get_args(InterpolationType):
            raise ValueError(
                f"Invalid UM interpolation: {interpolation}; use asin, odds, or linear"
            )
        return UMMetric(
            cast(UMMetricName, metric),
            cast(MetricVariant, variant),
            cast(InterpolationType, interpolation),
        )

    if metric in get_args(IIAMetricName):
        return IIAMetric(cast(IIAMetricName, metric), cast(MetricVariant, variant))

    raise ValueError(f"Unknown metric: {metric}")


def configure_legacy_metric(
    spec: MetricSpec, n_seats: int, *, random_rule: bool = False
) -> partial[float]:
    """Bind metric parameters, using independent random rankings when requested for IIA.

    The single-removal random IIA metrics sample rankings directly. Other metrics run the
    supplied election constructor. The returned callable accepts a profile and voting rule.

    Args:
        spec (MetricSpec): Metric family and its aggregation and interpolation settings.
        n_seats (int): Number of seats passed to the metric.
        random_rule (bool, optional): Use direct random-ranking sampling for single-removal IIA.
            Defaults to False.

    Returns:
        partial[float]: Configured metric accepting a profile and voting rule.
    """
    if spec in PRIMARY_METRICS:
        raise ValueError("Use score_profile for the four primary BT metrics.")

    if isinstance(spec, UMMetric):
        metric = sigma_UM if spec.name == "sigma_UM" else sigma_UM_winner_set
        return partial(
            metric, n_seats=n_seats, variant=spec.variant, interpolation_type=spec.interpolation
        )

    metric_functions = {
        "sigma_IIA": sigma_IIA_random if random_rule else sigma_IIA,
        "sigma_IIA_winner_set": sigma_IIA_winner_set_random
        if random_rule
        else sigma_IIA_winner_set,
        "sigma_IIA_all_subset": sigma_IIA_all_subset,
        "sigma_IIA_winner_set_all_subset": sigma_IIA_winner_set_all_subset,
    }
    return partial(metric_functions[spec.name], n_seats=n_seats, variant=spec.variant)
