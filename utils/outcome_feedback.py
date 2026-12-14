from __future__ import annotations

from typing import Any

import pandas as pd

from config import OUTCOME_LOG_PATH
from utils.logging_utils import append_csv, read_csv_log


def record_outcome(
    action_id: str | None = None,
    route: str = "",
    facility_name: str = "",
    crowding_level: str = "",
    outcome: str = "",
    notes: str = "",
) -> dict[str, Any]:
    success = str(outcome).strip().lower() in {"success", "successful", "resolved", "true", "1"}
    failure = str(outcome).strip().lower() in {"failure", "failed", "worse", "false", "0"}
    row = {
        "action_id": action_id or "",
        "route": route,
        "facility_name": facility_name,
        "crowding_level": crowding_level,
        "outcome": "success" if success else "failure" if failure else str(outcome or "unknown"),
        "success": success,
        "notes": notes,
    }
    append_csv(OUTCOME_LOG_PATH, row)
    return row


def read_outcomes() -> pd.DataFrame:
    return read_csv_log(OUTCOME_LOG_PATH)


def outcome_adjustment(context: dict[str, Any] | None = None) -> dict[str, Any]:
    context = context or {}
    outcomes = read_outcomes()
    if outcomes.empty:
        return {
            "score_multiplier": 1.0,
            "confidence_multiplier": 1.0,
            "review_threshold_shift": 0.0,
            "reason": "No prior outcome feedback available.",
            "matched_outcomes": 0,
        }

    frame = outcomes.copy()
    for col in ["facility_name", "crowding_level", "route"]:
        if col not in frame.columns:
            frame[col] = ""
    mask = pd.Series(True, index=frame.index)
    for key in ["facility_name", "crowding_level"]:
        value = str(context.get(key, "")).strip()
        if value:
            mask &= frame[key].astype(str).str.lower().eq(value.lower())
    matched = frame[mask]
    if matched.empty:
        matched = frame.tail(25)
    success_rate = pd.Series(matched.get("success", [])).astype(str).str.lower().isin(["true", "1"]).mean()
    if pd.isna(success_rate):
        success_rate = 0.5
    if success_rate < 0.45:
        return {
            "score_multiplier": 0.92,
            "confidence_multiplier": 0.94,
            "review_threshold_shift": 0.05,
            "reason": f"Prior similar action outcomes are weak (success_rate={success_rate:.2f}); routing is more conservative.",
            "matched_outcomes": int(len(matched)),
        }
    if success_rate > 0.75 and len(matched) >= 3:
        return {
            "score_multiplier": 1.04,
            "confidence_multiplier": 1.02,
            "review_threshold_shift": -0.02,
            "reason": f"Prior similar action outcomes are strong (success_rate={success_rate:.2f}); confidence is slightly reinforced.",
            "matched_outcomes": int(len(matched)),
        }
    return {
        "score_multiplier": 1.0,
        "confidence_multiplier": 1.0,
        "review_threshold_shift": 0.0,
        "reason": f"Prior outcomes are neutral (success_rate={success_rate:.2f}).",
        "matched_outcomes": int(len(matched)),
    }
