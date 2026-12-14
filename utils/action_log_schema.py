"""Action log schema helpers for upgraded crowding decisions."""

from __future__ import annotations

from typing import Any


ACTION_LOG_COLUMNS = [
    "timestamp",
    "scenario_type",
    "facility_name",
    "crowding_level",
    "cluster",
    "svm_confidence",
    "gap_svm",
    "mu_predicted",
    "severity_multiplier",
    "arima_multiplier",
    "shap_cosine",
    "intelligent_score",
    "legacy_score",
    "top_shap_feature",
    "recommended_action",
    "react_route",
    "decision_case",
    "reason",
    "rag_summary",
    "action_status",
    "outcome",
    "fallback_used",
    "proof_mode",
    "proof_rag_mode",
    "proof_expected_route",
    "proof_shap_mode",
    "proof_score_band",
    "proof_reason",
    "proof_source",
    "runtime_type",
    "arima_rag_agreement",
    "arima_rag_disagreement",
    "arima_rag_case",
    "outcome_adjustment",
    "outcome_failure_rate",
    "outcome_success_rate",
    "confidence_before_outcome",
    "confidence_after_outcome",
    "route_before_outcome_adjustment",
    "route_after_outcome_adjustment",
]


def normalize_action_log_row(row: dict[str, Any]) -> dict[str, Any]:
    """Return a row containing all upgraded columns without dropping old fields."""
    normalized = dict(row)
    for column in ACTION_LOG_COLUMNS:
        normalized.setdefault(column, "")
    return normalized
