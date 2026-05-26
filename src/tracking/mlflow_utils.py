from __future__ import annotations

import os
from pathlib import Path
from typing import Any


EXPERIMENTS = {
    "main": "m5_lgbm_h4_quantile_main",
    "cqr90": "m5_cqr90_store_calibration",
    "q95_boundary": "m5_lgbm_h4_q95_cqr_boundary",
    "cqr95": "m5_cqr95_store_calibration",
    "nbeats": "m5_nbeats_store_quantiles_optional",
}


def mlflow_available() -> bool:
    try:
        import mlflow  # noqa: F401
    except Exception:
        return False
    return True


def configure_mlflow() -> Any | None:
    if not mlflow_available():
        return None
    import mlflow

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    return mlflow


def safe_log_artifact(path: str | Path, artifact_path: str | None = None) -> None:
    mlflow = configure_mlflow()
    if mlflow is None:
        return
    file_path = Path(path)
    if file_path.exists():
        mlflow.log_artifact(str(file_path), artifact_path=artifact_path)


def safe_log_artifacts(paths: list[str | Path], artifact_path: str | None = None) -> None:
    for path in paths:
        safe_log_artifact(path, artifact_path=artifact_path)


def create_or_get_experiment(name: str) -> str | None:
    mlflow = configure_mlflow()
    if mlflow is None:
        return None
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is not None:
        return experiment.experiment_id
    return mlflow.create_experiment(name)
