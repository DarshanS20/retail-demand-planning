from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.data_access import format_currency, format_units, load_forecast_options, load_forecast_view, load_history, load_metrics
from dashboard.views.common import (
    apply_segment_filters,
    forecast_origin_label,
    forecast_target_label,
    planning_context,
    review_caption,
    segment_filter_caption,
    select_shared_forecast_origin,
    select_segment_filters,
    uncertainty_caption,
    value_uncertainty_caption,
)


def render() -> dict:
    st.title("Store View")
    st.caption(
        "Store drilldown built from the generated forecast artifacts. "
        "The selected origin controls the planning window shown below."
    )
    options = load_forecast_options()
    metrics = load_metrics()
    horizons = sorted(options["horizon_weeks"].dropna().astype(int).unique().tolist())

    c0, c1, c2, c3, c_dept, c4 = st.columns([2, 1, 1, 1, 1, 1.4])
    with c0:
        origin_week = select_shared_forecast_origin(options, "store_origin_week", horizons=tuple(horizons))
    horizon = c2.selectbox("Future horizon", horizons, format_func=lambda h: f"next {h} weeks")
    mode = c4.radio("Planning view", ["Unit demand", "Value exposure"], horizontal=True)
    data = load_forecast_view(origin_week, horizon)
    stores = sorted(data["store_id"].unique())
    categories = ["All"] + sorted(data["cat_id"].unique())
    departments = ["All"] + sorted(data["dept_id"].dropna().unique())
    store_id = c1.selectbox("Store", stores)
    category = c3.selectbox("Category", categories)
    dept = c_dept.selectbox("Department", departments)
    origin_text = forecast_origin_label(options, origin_week, horizon)
    target_text = forecast_target_label(options, origin_week, horizon)
    st.metric("Forecast origin period", origin_text)
    is_value_mode = mode == "Value exposure"
    st.caption(planning_context(origin_week, horizon, origin_text, target_text, "value" if is_value_mode else "unit"))

    filtered = data[data["store_id"] == store_id]
    if category != "All":
        filtered = filtered[filtered["cat_id"] == category]
    if dept != "All":
        filtered = filtered[filtered["dept_id"] == dept]
    demand_segment, zero_share_segment = select_segment_filters(filtered, "store")
    filtered = apply_segment_filters(filtered, demand_segment, zero_share_segment)
    st.caption(segment_filter_caption(demand_segment, zero_share_segment))
    if filtered.empty:
        st.warning("No item-store forecasts match the selected product hierarchy and demand-behavior filters.")
        return {}

    metric_columns = (
        ["q50_value", "q90_value", "q95_value", "value_exposure", "q95_stress_value_exposure"]
        if is_value_mode
        else ["q50", "q90", "q95", "unit_uncertainty", "q95_stress_unit_exposure"]
    )
    totals = filtered[metric_columns].sum()
    k1, k2, k3, k4, k5 = st.columns(5)
    if is_value_mode:
        k1.metric("Baseline expected demand value (Q50)", format_currency(totals["q50_value"]))
        k2.metric("Calibrated 90% upside value exposure", format_currency(totals["value_exposure"]))
        k3.metric("Raw Q90 scenario value", format_currency(totals["q90_value"]))
        k4.metric("Raw Q95 scenario value", format_currency(totals["q95_value"]))
        k5.metric("Calibrated 95% stress exposure", format_currency(totals["q95_stress_value_exposure"]))
        st.caption("Planner-facing exposure uses calibrated CQR upper bounds and the item-store selling price available at the forecast-origin week.")
    else:
        k1.metric("Baseline expected unit demand (Q50)", format_units(totals["q50"]))
        k2.metric("Calibrated 90% upside unit exposure", format_units(totals["unit_uncertainty"]))
        k3.metric("Raw Q90 scenario units", format_units(totals["q90"]))
        k4.metric("Raw Q95 scenario units", format_units(totals["q95"]))
        k5.metric("Calibrated 95% stress units", format_units(totals["q95_stress_unit_exposure"]))
    st.caption(f"{value_uncertainty_caption() if is_value_mode else uncertainty_caption()} {review_caption()}")

    store_history = load_history()
    store_hist = store_history[store_history["store_id"] == store_id]
    if not store_hist.empty:
        with st.expander("Show demand history"):
            agg = store_hist.groupby("week_offset")["weekly_demand"].sum().reset_index()
            st.line_chart(agg.set_index("week_offset")["weekly_demand"])

    left, right = st.columns(2)
    with left:
        st.subheader("Forecasted Demand Value by Category" if is_value_mode else "Forecasted Unit Demand by Category")
        st.caption(
            "Bars compare Q50 with calibrated 90% and 95% exposure layers for the selected store and horizon."
            if is_value_mode
            else "Bars compare Q50, Q90, and Q95 cumulative unit demand for the selected store and horizon."
        )
        by_category = (
            filtered.groupby("cat_id", as_index=False)
            .agg(
                baseline=("q50_value" if is_value_mode else "q50", "sum"),
                upside=("value_exposure" if is_value_mode else "unit_uncertainty", "sum"),
                stress=("q95_stress_value_exposure" if is_value_mode else "q95_stress_unit_exposure", "sum"),
            )
        )
        fig = go.Figure()
        fig.add_bar(name="Baseline (Q50)", x=by_category["cat_id"], y=by_category["baseline"])
        fig.add_bar(name="Calibrated 90% upside", x=by_category["cat_id"], y=by_category["upside"])
        fig.add_bar(name="Calibrated 95% stress", x=by_category["cat_id"], y=by_category["stress"])
        fig.update_layout(barmode="stack", height=350, margin=dict(t=10, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02))
        chart_key = (
            f"store_category_stack_{store_id}_{category}_{dept}_{demand_segment}_{zero_share_segment}_{horizon}_"
            f"{'value' if is_value_mode else 'unit'}"
        )
        st.plotly_chart(fig, use_container_width=True, key=chart_key)

    with right:
        st.subheader("Forecast Coverage")
        store_metrics = metrics[
            (metrics["forecast_origin_week"] == origin_week)
            & (metrics["store_id"] == store_id)
            & (metrics["horizon_weeks"] == horizon)
            & (metrics["segment_type"] == "store")
        ]
        if store_metrics.empty:
            st.write("No evaluated forecast coverage is available yet.")
        else:
            row = store_metrics.iloc[0]
            coverage_specs = [
                ("90% CQR interval coverage", "interval_90_cqr_coverage", 0.90),
                ("95% CQR interval coverage", "interval_95_cqr_coverage", 0.95),
            ]
            calibrated_coverages = [
                (label, column, target)
                for label, column, target in coverage_specs
                if column in row and pd.notna(row[column])
            ]
            if calibrated_coverages:
                coverage_columns = st.columns(len(calibrated_coverages))
                for metric_column, (label, column, target) in zip(coverage_columns, calibrated_coverages):
                    metric_column.metric(label, f"{row[column]:.1%}")
            else:
                st.write("No calibrated interval coverage is available yet.")
            direction = "over expected demand" if row["bias"] > 0 else "under actual demand"
            st.caption(f"Average bias: {abs(row['bias']):.1f} units {direction}.")

    st.subheader("Top SKUs by Value Exposure" if is_value_mode else "Top SKUs by Unit Buffer")
    st.caption(
        "Rows ranked by calibrated 90% upper-bound exposure above Q50, priced at the origin-week selling price."
        if is_value_mode
        else "Rows ranked by calibrated 90% upper-bound units above Q50."
    )
    uncertain = filtered.sort_values("value_exposure" if is_value_mode else "unit_uncertainty", ascending=False).head(10)
    st.dataframe(display_sku_table(uncertain, is_value_mode), hide_index=True, use_container_width=True)

    st.subheader("Top SKUs by Forecasted Demand Value" if is_value_mode else "Top SKUs by Forecasted Unit Demand")
    st.caption(
        "Rows ranked by Q50 x origin-week selling price for the selected future horizon."
        if is_value_mode
        else "Rows ranked by Q50 cumulative units for the selected future horizon."
    )
    demand = filtered.sort_values("q50_value" if is_value_mode else "q50", ascending=False).head(10)
    st.dataframe(display_sku_table(demand, is_value_mode), hide_index=True, use_container_width=True)

    st.info(store_explanation(store_id, origin_text, origin_week, horizon, filtered, metrics, is_value_mode))
    return {
        "store_id": store_id,
        "item_id": None,
        "cat_id": None if category == "All" else category,
        "dept_id": None if dept == "All" else dept,
        "forecast_origin_week": origin_week,
        "horizon_weeks": horizon,
        "planning_view": mode,
        "demand_segment": demand_segment,
        "zero_share_segment": zero_share_segment,
    }


def display_sku_table(frame: pd.DataFrame, is_value_mode: bool) -> pd.DataFrame:
    base_columns = ["item_id", "cat_id", "dept_id"]
    segment_columns = ["demand_segment", "zero_share_segment", "review_needed", "review_reason"]
    if is_value_mode:
        columns = base_columns + ["sell_price", "q50_value", "value_exposure", "q90_value", "q95_value", "q95_stress_value_exposure"] + segment_columns
        value_labels = {
            "sell_price": "Origin-week price",
            "q50_value": "Baseline expected demand value (Q50)",
            "value_exposure": "Calibrated 90% upside value exposure",
            "q90_value": "Raw Q90 scenario value",
            "q95_value": "Raw Q95 scenario value",
            "q95_stress_value_exposure": "Calibrated 95% stress exposure",
        }
    else:
        columns = base_columns + ["q50", "unit_uncertainty", "q90", "q95", "q95_stress_unit_exposure"] + segment_columns
        value_labels = {
            "q50": "Baseline expected unit demand (Q50)",
            "unit_uncertainty": "Calibrated 90% upside unit exposure",
            "q90": "Raw Q90 scenario units",
            "q95": "Raw Q95 scenario units",
            "q95_stress_unit_exposure": "Calibrated 95% stress units",
        }
    return frame[columns].rename(
        columns={
            "item_id": "Item",
            "cat_id": "Category",
            "dept_id": "Department",
            **value_labels,
            "demand_segment": "Demand segment",
            "zero_share_segment": "Zero-share segment",
            "review_needed": "Planner review needed",
            "review_reason": "Review reason",
        }
    )


def store_explanation(
    store_id: str,
    origin_text: str,
    origin_week: int,
    horizon: int,
    data: pd.DataFrame,
    metrics: pd.DataFrame,
    is_value_mode: bool,
) -> str:
    review_count = int(data["review_needed"].sum())
    metric = metrics[
        (metrics["forecast_origin_week"] == origin_week)
        & (metrics["store_id"] == store_id)
        & (metrics["horizon_weeks"] == horizon)
        & (metrics["segment_type"] == "store")
    ]
    if metric.empty:
        reliability = "Forecast coverage will appear after actual demand is available."
    else:
        row = metric.iloc[0]
        calibrated_parts = []
        if "interval_90_cqr_coverage" in row and pd.notna(row["interval_90_cqr_coverage"]):
            calibrated_parts.append(f"90% CQR interval coverage is {row['interval_90_cqr_coverage']:.1%}")
        if "interval_95_cqr_coverage" in row and pd.notna(row["interval_95_cqr_coverage"]):
            calibrated_parts.append(f"95% CQR interval coverage is {row['interval_95_cqr_coverage']:.1%}")
        reliability = (
            "Recent calibrated " + " and ".join(calibrated_parts) + "."
            if calibrated_parts
            else "Calibrated interval coverage will appear after evaluated CQR intervals are available."
        )
    return (
        f"{store_id} has {review_count} item-store forecasts marked for planner review from {origin_text} "
        f"over the next {horizon} weeks. "
        f"{reliability} "
        + (
            "Value mode ranks uncertainty by multiplying calibrated upper-bound exposure by the item-store selling price available at the forecast-origin week."
            if is_value_mode
            else "Current inventory is unknown, so this view highlights unit demand uncertainty rather than inventory actions."
        )
    )
