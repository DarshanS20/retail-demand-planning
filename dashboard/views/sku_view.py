from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.data_access import format_currency, format_units, load_forecast_options, load_forecast_view, load_history
from dashboard.views.common import (
    apply_segment_filters,
    forecast_origin_label,
    forecast_target_label,
    planning_context,
    segment_filter_caption,
    select_segment_filters,
    select_shared_forecast_origin,
    uncertainty_caption,
    value_uncertainty_caption,
)


def render() -> dict:
    st.title("SKU / Item-Store View")
    st.caption(
        "Item-store drilldown built from the generated forecast artifacts. "
        "Historical demand is shown only up to the selected forecast-origin week."
    )
    options = load_forecast_options()
    history = load_history()
    horizons = sorted(options["horizon_weeks"].dropna().astype(int).unique().tolist())

    c0, c3, c4 = st.columns([2, 1, 1.4])
    with c0:
        origin_week = select_shared_forecast_origin(options, "sku_origin_week", horizons=tuple(horizons))
    horizon = c3.selectbox("Future horizon", horizons, format_func=lambda h: f"next {h} weeks")
    mode = c4.radio("Planning view", ["Unit demand", "Value exposure"], horizontal=True)
    data = load_forecast_view(origin_week, horizon)
    stores = sorted(data["store_id"].unique())
    c1, c2 = st.columns(2)
    store_id = c1.selectbox("Store", stores)
    store_data = data[data["store_id"] == store_id]
    demand_segment, zero_share_segment = select_segment_filters(store_data, "sku")
    filtered_items = apply_segment_filters(store_data, demand_segment, zero_share_segment)
    st.caption(segment_filter_caption(demand_segment, zero_share_segment))
    if filtered_items.empty:
        st.warning("No item-store forecasts match the selected store and demand-behavior filters.")
        return {}
    item_options = sorted(filtered_items["item_id"].unique())
    item_id = c2.selectbox("Item", item_options)
    origin_text = forecast_origin_label(options, origin_week, horizon)
    target_text = forecast_target_label(options, origin_week, horizon)
    is_value_mode = mode == "Value exposure"
    st.metric("Forecast origin period", origin_text)
    st.caption(planning_context(origin_week, horizon, origin_text, target_text, "value" if is_value_mode else "unit"))

    selected = filtered_items[
        (filtered_items["store_id"] == store_id)
        & (filtered_items["item_id"] == item_id)
    ].iloc[0]

    hist = history[(history["store_id"] == store_id) & (history["item_id"] == item_id)].sort_values("week_offset")

    st.subheader("Historical Weekly Demand")
    st.caption("Line shows observed weekly unit demand by calendar week when history is available.")
    if hist.empty:
        st.write("No weekly history is available for this item in the current dashboard export.")
    elif hist["weekly_demand"].fillna(0).sum() == 0:
        st.info("This item-store has zero recorded weekly demand in the available history.")
    else:
        dated_history = history_with_calendar_dates(hist, selected.get("origin_week_start"))
        if pd.notna(selected.get("origin_week_start")):
            origin_start = pd.to_datetime(selected.get("origin_week_start"))
            dated_history = dated_history[dated_history["week_start_date"] <= origin_start]
        dated_history["rolling_8w_mean"] = dated_history["weekly_demand"].rolling(8, min_periods=1).mean()
        st.caption(
            f"Showing {len(dated_history):,} historical weeks through the forecast-origin week; "
            f"{int((dated_history['weekly_demand'] > 0).sum()):,} weeks have nonzero demand."
        )
        fig = go.Figure()
        fig.add_bar(
            name="Weekly units",
            x=dated_history["week_start_date"],
            y=dated_history["weekly_demand"],
            marker_color="#4C78A8",
            opacity=0.72,
        )
        fig.add_scatter(
            name="8-week average",
            x=dated_history["week_start_date"],
            y=dated_history["rolling_8w_mean"],
            mode="lines",
            line=dict(color="#E45756", width=3),
        )
        fig.update_layout(
            height=320,
            margin=dict(t=10, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            xaxis_title="Week start",
            yaxis_title="Weekly units",
            hovermode="x unified",
        )
        fig.update_yaxes(rangemode="tozero")
        st.plotly_chart(
            fig,
            use_container_width=True,
            key=f"sku_history_{store_id}_{item_id}_{origin_week}_{horizon}",
        )

    k1, k2, k3, k4, k5 = st.columns(5)
    if is_value_mode:
        k1.metric("Baseline expected demand value (Q50)", format_currency(selected["q50_value"]))
        k2.metric("Calibrated 90% upside value exposure", format_currency(selected["value_exposure"]))
        k3.metric("Raw Q90 scenario value", format_currency(selected["q90_value"]))
        k4.metric("Raw Q95 scenario value", format_currency(selected["q95_value"]))
        k5.metric("Calibrated 95% stress exposure", format_currency(selected["q95_stress_value_exposure"]))
        st.caption("Planner-facing exposure uses calibrated CQR upper bounds and the item-store selling price available at the forecast-origin week.")
    else:
        k1.metric("Baseline expected unit demand (Q50)", format_units(selected["q50"]))
        k2.metric("Calibrated 90% upside unit exposure", format_units(selected["unit_uncertainty"]))
        k3.metric("Raw Q90 scenario units", format_units(selected["q90"]))
        k4.metric("Raw Q95 scenario units", format_units(selected["q95"]))
        k5.metric("Calibrated 95% stress units", format_units(selected["q95_stress_unit_exposure"]))
    st.caption(value_uncertainty_caption() if is_value_mode else uncertainty_caption())

    actual = selected.get("actual_cumulative_demand")
    if pd.notna(actual):
        st.metric(f"Actual units sold over next {horizon} weeks", format_units(actual))
    else:
        st.warning("Actual demand after horizon is not available yet for this forecast.")

    left, right = st.columns(2)
    with left:
        st.subheader("Item Context")
        st.dataframe(
            pd.DataFrame(
                [
                    ["Store", selected["store_id"]],
                    ["Item", selected["item_id"]],
                    ["Category", selected["cat_id"]],
                    ["Department", selected["dept_id"]],
                    ["Origin-week price", format_currency(selected["sell_price"])],
                    ["Demand segment", selected["demand_segment"]],
                    ["Zero-share segment", selected["zero_share_segment"]],
                    ["Planner review needed", "Yes" if selected["review_needed"] else "No"],
                ],
                columns=["Field", "Value"],
            ),
            hide_index=True,
            use_container_width=True,
        )
    with right:
        st.subheader("Value Scenario Spread" if is_value_mode else "Unit Scenario Spread")
        st.caption(
            "Bars show Q50 and raw Q90/Q95 scenario values; calibrated exposure is shown in the KPIs above."
            if is_value_mode
            else "Bars show Q50, Q90, and Q95 cumulative unit demand for the selected item-store horizon."
        )
        spread = pd.DataFrame(
            {
                "Scenario": ["Baseline expected (Q50)", "Total Q90 at stake", "Total Q95 at stake"],
                "Value" if is_value_mode else "Units": [
                    selected["q50_value"] if is_value_mode else selected["q50"],
                    selected["q90_value"] if is_value_mode else selected["q90"],
                    selected["q95_value"] if is_value_mode else selected["q95"],
                ],
            }
        )
        st.bar_chart(spread.set_index("Scenario"))

    st.info(item_explanation(selected, is_value_mode))
    return {
        "store_id": store_id,
        "item_id": item_id,
        "cat_id": selected.get("cat_id"),
        "dept_id": selected.get("dept_id"),
        "forecast_origin_week": origin_week,
        "horizon_weeks": horizon,
        "planning_view": mode,
        "demand_segment": demand_segment,
        "zero_share_segment": zero_share_segment,
    }


def history_with_calendar_dates(history: pd.DataFrame, origin_week_start: object | None = None) -> pd.DataFrame:
    dated = history.copy()
    if "week_start_date" in dated.columns and dated["week_start_date"].notna().any():
        dated["week_start_date"] = pd.to_datetime(dated["week_start_date"])
    elif origin_week_start is not None and pd.notna(origin_week_start):
        origin_start = pd.to_datetime(origin_week_start)
        dated["week_start_date"] = origin_start + pd.to_timedelta(dated["week_offset"].astype(int) * 7, unit="D")
    else:
        dated["week_start_date"] = pd.to_datetime(dated["week_offset"].astype(int), unit="W", origin="unix")
    return dated.sort_values("week_start_date")


def item_explanation(row: pd.Series, is_value_mode: bool) -> str:
    ratio = row["unit_uncertainty"] / max(row["q50"], 1)
    if ratio >= 0.40:
        uncertainty = "high"
    elif ratio >= 0.25:
        uncertainty = "moderate"
    else:
        uncertainty = "lower"
    return (
        f"This item has {uncertainty} uncertainty because the calibrated 90% upper bound is {format_units(row['unit_uncertainty'])} "
        f"units above the central unit forecast. "
        + (
            f"At the forecast-origin price, that upside buffer is worth {format_currency(row['value_exposure'])}. "
            if is_value_mode and pd.notna(row.get("value_exposure"))
            else ""
        )
        + "Current inventory is unknown, so the system cannot determine whether inventory will be enough. A planner should review this item before the next planning cycle when the uncertainty buffer is material."
    )
