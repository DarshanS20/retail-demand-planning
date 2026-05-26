from __future__ import annotations

import pandas as pd

try:
    import streamlit as st
except ImportError:  # pragma: no cover - used by lightweight CLI/test environments
    class _NoStreamlit:
        @staticmethod
        def selectbox(*_args, **_kwargs):
            raise RuntimeError("streamlit is required to render dashboard controls")

    st = _NoStreamlit()


def _date_range_label(start: object, end: object) -> str | None:
    if pd.isna(start) or pd.isna(end):
        return None
    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end)
    if start_ts.year == end_ts.year and start_ts.month == end_ts.month:
        return f"{start_ts.strftime('%b')} {start_ts.day}-{end_ts.day}, {end_ts.year}"
    if start_ts.year == end_ts.year:
        return f"{start_ts.strftime('%b')} {start_ts.day}-{end_ts.strftime('%b')} {end_ts.day}, {end_ts.year}"
    return f"{start_ts.strftime('%b')} {start_ts.day}, {start_ts.year}-{end_ts.strftime('%b')} {end_ts.day}, {end_ts.year}"


def forecast_origin_label(data: pd.DataFrame, origin_week: int, horizon: int | None = None) -> str:
    source = data[data["forecast_origin_week"].astype(int) == int(origin_week)]
    if horizon is not None and "horizon_weeks" in source.columns:
        source = source[source["horizon_weeks"].astype(int) == int(horizon)]
    if source.empty or not {"origin_week_start", "origin_week_end"}.issubset(source.columns):
        return f"Week {origin_week}"
    row = source.iloc[0]
    date_label = _date_range_label(row["origin_week_start"], row["origin_week_end"])
    if date_label is None:
        return f"Forecast period {origin_week}"
    return date_label


def forecast_target_label(data: pd.DataFrame, origin_week: int, horizon: int) -> str:
    source = data[data["forecast_origin_week"].astype(int) == int(origin_week)]
    if "horizon_weeks" in source.columns:
        source = source[source["horizon_weeks"].astype(int) == int(horizon)]
    if source.empty or not {"target_period_start", "target_period_end"}.issubset(source.columns):
        return f"next {horizon} weeks"
    row = source.iloc[0]
    date_label = _date_range_label(row["target_period_start"], row["target_period_end"])
    return date_label or f"next {horizon} weeks"


def select_forecast_origin(data: pd.DataFrame, key: str, horizon: int | None = None) -> int:
    source = data
    if horizon is not None and "horizon_weeks" in data.columns:
        source = data[data["horizon_weeks"] == horizon]
    origins = sorted(source["forecast_origin_week"].dropna().astype(int).unique().tolist())
    if not origins:
        raise ValueError("No forecast_origin_week values are available.")
    labels = {origin: forecast_origin_label(source, origin, horizon) for origin in origins}
    return st.selectbox(
        "Forecast origin date",
        origins,
        index=len(origins) - 1,
        format_func=lambda origin: labels.get(int(origin), f"Week {origin}"),
        key=key,
        help="Historical calendar week when the forecast was made. Demand scenarios cover the selected future horizon after this week.",
    )


def common_forecast_origins(data: pd.DataFrame, horizons: tuple[int, ...] = (4, 8)) -> list[int]:
    if "horizon_weeks" not in data.columns:
        return sorted(data["forecast_origin_week"].dropna().astype(int).unique().tolist())
    origin_sets = []
    for horizon in horizons:
        origins = data.loc[data["horizon_weeks"].astype(int) == int(horizon), "forecast_origin_week"]
        origin_sets.append(set(origins.dropna().astype(int).tolist()))
    if not origin_sets:
        return []
    return sorted(set.intersection(*origin_sets))


def latest_common_forecast_origin(data: pd.DataFrame, horizons: tuple[int, ...] = (4, 8)) -> int:
    origins = common_forecast_origins(data, horizons)
    if not origins:
        raise ValueError(f"No shared forecast origins are available for horizons {horizons}.")
    return int(origins[-1])


def select_shared_forecast_origin(data: pd.DataFrame, key: str, horizons: tuple[int, ...] = (4, 8)) -> int:
    origins = common_forecast_origins(data, horizons)
    if not origins:
        raise ValueError(f"No shared forecast origins are available for horizons {horizons}.")
    labels = {origin: forecast_origin_label(data, origin) for origin in origins}
    return st.selectbox(
        "Forecast origin date",
        origins,
        index=len(origins) - 1,
        format_func=lambda origin: labels.get(int(origin), f"Week {origin}"),
        key=key,
        help=(
            "Calendar week when the forecast was made. "
            f"Only weeks with all selected horizons are shown: {', '.join(str(h) for h in horizons)}."
        ),
    )


def latest_forecast_origin(data: pd.DataFrame, horizon: int) -> int:
    source = data
    if "horizon_weeks" in data.columns:
        source = data[data["horizon_weeks"] == horizon]
    origins = source["forecast_origin_week"].dropna().astype(int)
    if origins.empty:
        raise ValueError(f"No forecast origins are available for horizon {horizon}.")
    return int(origins.max())


def planning_context(origin_week: int, horizon: int, origin_label: str | None = None, target_label: str | None = None, mode: str = "unit") -> str:
    origin_text = origin_label or f"week {origin_week}"
    target_text = target_label or f"the next {horizon} weeks"
    if mode == "value":
        return (
            f"Forecast origin period: {origin_text}. Forecast target period: {target_text}. Horizon: next {horizon} weeks. "
            "Values are cumulative demand value over the full target period, using forecast-origin prices. Future prices are not predicted."
        )
    return (
        f"Forecast origin period: {origin_text}. Forecast target period: {target_text}. Horizon: next {horizon} weeks. "
        "Values are cumulative unit demand over the full target period, not weekly averages."
    )


def select_segment_filters(data: pd.DataFrame, key_prefix: str) -> tuple[str, str]:
    demand_values = set(data["demand_segment"].dropna().astype(str).unique().tolist())
    zero_share_values = set(data["zero_share_segment"].dropna().astype(str).unique().tolist())
    demand_segments = ["All"] + [segment for segment in ["fast", "medium", "slow"] if segment in demand_values]
    zero_share_segments = ["All"] + [segment for segment in ["low_zero", "mid_zero", "high_zero"] if segment in zero_share_values]
    left, right = st.columns(2)
    demand_segment = left.selectbox(
        "Demand segment",
        demand_segments,
        key=f"{key_prefix}_demand_segment",
        help="Velocity group from training-history average weekly unit demand: slow, medium, or fast.",
    )
    zero_share_segment = right.selectbox(
        "Zero-share segment",
        zero_share_segments,
        key=f"{key_prefix}_zero_share_segment",
        help="Intermittency group based on the historical share of weeks with zero demand.",
    )
    return demand_segment, zero_share_segment


def apply_segment_filters(data: pd.DataFrame, demand_segment: str = "All", zero_share_segment: str = "All") -> pd.DataFrame:
    filtered = data
    if demand_segment != "All":
        filtered = filtered[filtered["demand_segment"].astype(str) == demand_segment]
    if zero_share_segment != "All":
        filtered = filtered[filtered["zero_share_segment"].astype(str) == zero_share_segment]
    return filtered


def segment_filter_caption(demand_segment: str = "All", zero_share_segment: str = "All") -> str:
    parts = [
        "Category and Department describe the product hierarchy.",
        "Demand segment describes velocity from training-history average weekly demand.",
        "Zero-share segment describes intermittency.",
    ]
    active = []
    if demand_segment != "All":
        active.append(f"demand segment={demand_segment}")
    if zero_share_segment != "All":
        active.append(f"zero-share segment={zero_share_segment}")
    if active:
        parts.append(f"Active behavior filter: {', '.join(active)}.")
    return " ".join(parts)


def uncertainty_caption() -> str:
    return "Upside buffer is the calibrated 90% CQR upper bound minus Q50: additional cumulative demand above the central forecast."


def value_uncertainty_caption() -> str:
    return "Upside value exposure is the calibrated 90% CQR upper bound minus Q50, multiplied by the forecast-origin selling price."


def review_caption() -> str:
    return (
        "Planner review needed marks the top item-store forecasts by calibrated 90% upside value exposure. "
        "Reason columns show secondary signals such as unit uncertainty, high total value at stake, and intermittent demand; this is a review flag, not an automatic replenishment decision."
    )
