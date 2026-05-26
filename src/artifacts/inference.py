from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.artifacts.validation import ARTIFACT_DIR, load_metadata


class StoreModelRegistry:
    def __init__(self, artifact_dir: Path = ARTIFACT_DIR):
        self.artifact_dir = artifact_dir
        self.metadata = load_metadata(artifact_dir)
        self.feature_cols = list(self.metadata["feature_cols"])
        self.categorical_cols = list(self.metadata["categorical_cols"])
        self.quantile_labels = list(self.metadata["quantile_labels"])
        self._models: dict[tuple[str, int, str], object] = {}

    def model_path(self, store_id: str, horizon: int, quantile_label: str) -> Path:
        return self.artifact_dir / f"lgb_{store_id}_h{horizon}_{quantile_label}.txt"

    def load_model(self, store_id: str, horizon: int, quantile_label: str):
        key = (store_id, horizon, quantile_label)
        if key not in self._models:
            try:
                import lightgbm as lgb
            except ImportError as exc:
                raise RuntimeError("lightgbm is required for inference. Install it before scoring new rows.") from exc
            path = self.model_path(store_id, horizon, quantile_label)
            if not path.exists():
                raise FileNotFoundError(f"Missing model file: {path}")
            self._models[key] = lgb.Booster(model_file=str(path))
        return self._models[key]

    def _feature_frame(self, rows: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in self.feature_cols if column not in rows.columns]
        if missing:
            raise ValueError(f"Input rows are missing required feature columns: {missing}")
        features = rows[self.feature_cols].copy()
        for column in self.categorical_cols:
            features[column] = features[column].astype("category")
        return features

    def predict_store(self, rows: pd.DataFrame, store_id: str, horizon: int) -> pd.DataFrame:
        if rows.empty:
            return rows.copy()
        row_stores = set(rows["store_id"].dropna().astype(str).unique())
        if row_stores != {store_id}:
            raise ValueError(f"Store model {store_id} can only score rows for that store; received {sorted(row_stores)}")

        features = self._feature_frame(rows)
        predictions = rows.copy()
        predictions["horizon_weeks"] = horizon
        for quantile_label in self.quantile_labels:
            model = self.load_model(store_id, horizon, quantile_label)
            predictions[quantile_label] = model.predict(features).clip(min=0)
        return predictions

    def predict_all(self, rows: pd.DataFrame, horizon: int) -> pd.DataFrame:
        parts = []
        for store_id, store_rows in rows.groupby("store_id", sort=True):
            parts.append(self.predict_store(store_rows.copy(), str(store_id), horizon))
        if not parts:
            return pd.DataFrame(columns=list(rows.columns) + ["horizon_weeks", *self.quantile_labels])
        return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score feature rows with per-store LightGBM artifacts.")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--horizon", type=int, required=True, choices=[4, 8])
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    registry = StoreModelRegistry(args.artifact_dir)
    scored = registry.predict_all(pd.read_csv(args.features), args.horizon)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    print(f"Wrote {len(scored):,} scored rows to {args.output}")


if __name__ == "__main__":
    main()
