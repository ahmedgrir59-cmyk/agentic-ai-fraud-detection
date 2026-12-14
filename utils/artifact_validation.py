from __future__ import annotations

from typing import Any


REQUIRED_ARTIFACT_SCHEMA_VERSION = "2.0-real-shap-rag-outcomes"
REQUIRED_SHAP_SCHEMA_VERSION = "2.0-real-shap-background"
REQUIRED_RAG_SCHEMA_VERSION = "2.0-neighbors-outcomes"

REQUIRED_TOP_LEVEL_KEYS = {
    "artifact_schema_version",
    "shap_schema_version",
    "rag_schema_version",
    "preprocessor",
    "fcm",
    "svm",
    "shap",
    "rag",
    "forecast",
}

REQUIRED_SHAP_KEYS = {
    "method",
    "background",
    "cluster_mean_shap",
    "feature_names",
}

REQUIRED_RAG_KEYS = {
    "neighbors",
    "vectors",
    "cases",
    "outcomes",
    "outcome_sources",
}

STALE_ARTIFACT_MESSAGE = (
    "Stale artifacts detected. Please run train_pipeline() or "
    "scripts/regenerate_artifacts.py to regenerate artifacts with current SHAP and RAG schema."
)


class StaleArtifactError(Exception):
    def __init__(
        self,
        message: str = STALE_ARTIFACT_MESSAGE,
        missing_keys: list[str] | None = None,
        current_schema_version: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.missing_keys = missing_keys or []
        self.current_schema_version = current_schema_version

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "stale_artifacts",
            "required_action": "run python scripts/regenerate_artifacts.py",
            "missing_keys": self.missing_keys,
            "current_schema_version": self.current_schema_version,
            "message": self.message,
        }


def _missing_keys(container: dict[str, Any], required: set[str], prefix: str = "") -> list[str]:
    return [f"{prefix}{key}" for key in sorted(required) if key not in container]


def validate_artifact_schema(artifacts: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(artifacts, dict):
        raise StaleArtifactError(missing_keys=sorted(REQUIRED_TOP_LEVEL_KEYS), current_schema_version=None)

    missing: list[str] = []
    missing.extend(_missing_keys(artifacts, REQUIRED_TOP_LEVEL_KEYS))

    shap = artifacts.get("shap")
    if isinstance(shap, dict):
        missing.extend(_missing_keys(shap, REQUIRED_SHAP_KEYS, "shap."))
    else:
        missing.append("shap")

    rag = artifacts.get("rag")
    if isinstance(rag, dict):
        missing.extend(_missing_keys(rag, REQUIRED_RAG_KEYS, "rag."))
    else:
        missing.append("rag")

    if missing:
        raise StaleArtifactError(
            missing_keys=sorted(set(missing)),
            current_schema_version=str(artifacts.get("artifact_schema_version", "")) or None,
        )

    return {
        "artifact_schema_version": artifacts.get("artifact_schema_version"),
        "shap_schema_version": artifacts.get("shap_schema_version"),
        "rag_schema_version": artifacts.get("rag_schema_version"),
        "implementation_version": artifacts.get("implementation_version"),
    }


def stale_artifact_response(error: StaleArtifactError) -> dict[str, Any]:
    return error.to_dict()
