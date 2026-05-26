from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.storage.db import PROJECT_ROOT


ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "m5_demand_planning"
MODEL_RE = re.compile(r"^lgb_(?P<store_id>.+)_h(?P<horizon>\d+)_(?P<quantile>q\d+)\.txt$")
PREDICTION_COLUMNS = {
    "store_id",
    "item_id",
    "cat_id",
    "dept_id",
    "state_id",
    "wm_yr_wk",
    "horizon",
    "target",
    "final_q50",
    "final_q90",
    "final_q95",
    "segment",
    "zero_share_segment",
}
SUMMARY_COLUMNS = {
    "store_id",
    "horizon",
    "q90_coverage",
    "q95_coverage",
    "pb_q50",
    "pb_q90",
    "pb_q95",
    "bias",
    "n_rows",
}


@dataclass(frozen=True)
class ArtifactValidationResult:
    artifact_dir: Path
    model_count: int
    stores: list[str]
    horizons: list[int]
    quantiles: list[str]


def load_metadata(artifact_dir: Path = ARTIFACT_DIR) -> dict[str, object]:
    metadata_path = artifact_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {metadata_path}")
    with metadata_path.open() as f:
        return json.load(f)


def parse_model_filename(path: Path) -> tuple[str, int, str]:
    match = MODEL_RE.match(path.name)
    if match is None:
        raise ValueError(f"Model filename does not match expected pattern: {path.name}")
    return match.group("store_id"), int(match.group("horizon")), match.group("quantile")


def _require_columns(path: Path, required_columns: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    frame = pd.read_csv(path)
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    return frame


def validate_artifacts(artifact_dir: Path = ARTIFACT_DIR) -> ArtifactValidationResult:
    metadata = load_metadata(artifact_dir)
    stores = list(metadata.get("stores", []))
    horizons = [int(h) for h in metadata.get("horizons", [])]
    quantiles = list(metadata.get("quantile_labels", []))
    expected_count = len(stores) * len(horizons) * len(quantiles)

    if not stores or not horizons or not quantiles:
        raise ValueError("metadata.json must define non-empty stores, horizons, and quantile_labels")
    if metadata.get("model_count") != expected_count:
        raise ValueError(
            f"metadata model_count={metadata.get('model_count')} does not match expected {expected_count}"
        )

    model_files = sorted(artifact_dir.glob("lgb_*_h*_q*.txt"))
    observed = {parse_model_filename(path) for path in model_files}
    expected = {(store_id, horizon, quantile) for store_id in stores for horizon in horizons for quantile in quantiles}
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing:
        raise ValueError(f"Missing model files for store/horizon/quantile combinations: {missing[:20]}")
    if extra:
        raise ValueError(f"Unexpected model files for store/horizon/quantile combinations: {extra[:20]}")
    if len(model_files) != expected_count:
        raise ValueError(f"Expected {expected_count} model files, found {len(model_files)}")

    predictions = _require_columns(artifact_dir / "final_test_predictions.csv", PREDICTION_COLUMNS)
    summary = _require_columns(artifact_dir / "store_level_summary.csv", SUMMARY_COLUMNS)

    prediction_null_columns = [
        column for column in ["final_q50", "final_q90", "final_q95"] if predictions[column].isna().any()
    ]
    if prediction_null_columns:
        raise ValueError(f"Prediction columns contain null values: {prediction_null_columns}")

    prediction_keys = {
        (store_id, int(horizon))
        for store_id, horizon in predictions[["store_id", "horizon"]].drop_duplicates().itertuples(index=False)
    }
    expected_store_horizons = {(store_id, horizon) for store_id in stores for horizon in horizons}
    missing_prediction_groups = sorted(expected_store_horizons - prediction_keys)
    if missing_prediction_groups:
        raise ValueError(f"Missing prediction rows for store/horizon groups: {missing_prediction_groups}")

    summary_keys = {
        (store_id, int(horizon))
        for store_id, horizon in summary[["store_id", "horizon"]].drop_duplicates().itertuples(index=False)
    }
    missing_summary_groups = sorted(expected_store_horizons - summary_keys)
    if missing_summary_groups:
        raise ValueError(f"Missing store summary rows for store/horizon groups: {missing_summary_groups}")

    return ArtifactValidationResult(
        artifact_dir=artifact_dir,
        model_count=len(model_files),
        stores=stores,
        horizons=horizons,
        quantiles=quantiles,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate trained M5 demand-planning artifacts.")
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    args = parser.parse_args()

    result = validate_artifacts(args.artifact_dir)
    print(
        f"Validated {result.model_count} model files in {result.artifact_dir} "
        f"({len(result.stores)} stores, {len(result.horizons)} horizons, {len(result.quantiles)} quantiles)."
    )


if __name__ == "__main__":
    main()
