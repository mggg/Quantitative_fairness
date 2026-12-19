"""Pair each BT demotion score with the corresponding unanimity score."""

UM_BY_IIA = {"demotion_iia": "ranking_um", "demotion_iia_winner_set": "winner_set_um"}
um_metric_list = list(UM_BY_IIA.values())
iia_metric_list = list(UM_BY_IIA)
interpolation_type_list = ["asin"]
