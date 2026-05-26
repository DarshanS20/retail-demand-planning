from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dashboard.data_access import format_currency, format_units, load_forecast_options, load_forecast_view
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
    st.title("Planning Snapshot")
    st.caption(
        "Planning-style snapshot built from the generated forecast artifacts. "
        "Use the forecast origin selector to review the available planning windows."
    )

    options = load_forecast_options()
    horizons = sorted(options["horizon_weeks"].dropna().astype(int).unique().tolist())
    c_origin, c_horizon, c_dept, c_mode = st.columns([2, 1, 1, 1])
    horizon = c_horizon.radio("Future horizon", options=horizons, format_func=lambda h: f"next {h} weeks", horizontal=True)
    mode = c_mode.radio("Planning view", ["Unit demand", "Value exposure"], horizontal=True)
    with c_origin:
        origin_week = select_shared_forecast_origin(options, "planning_origin_week", horizons=tuple(horizons))
        origin_text = forecast_origin_label(options, origin_week, horizon)
        target_text = forecast_target_label(options, origin_week, horizon)
        st.metric("Forecast origin period", origin_text)
    _all_data = load_forecast_view(origin_week, horizon)
    departments = ["All"] + sorted(_all_data["dept_id"].dropna().unique())
    dept = c_dept.selectbox("Department", departments)
    hierarchy_filtered = _all_data if dept == "All" else _all_data[_all_data["dept_id"] == dept]
    demand_segment, zero_share_segment = select_segment_filters(hierarchy_filtered, "planning")
    filtered = apply_segment_filters(hierarchy_filtered, demand_segment, zero_share_segment)
    is_value_mode = mode == "Value exposure"
    st.caption(planning_context(origin_week, horizon, origin_text, target_text, "value" if is_value_mode else "unit"))
    st.caption(segment_filter_caption(demand_segment, zero_share_segment))
    if filtered.empty:
        st.warning("No item-store forecasts match the selected department and demand-behavior filters.")
        return {}
    _active_filters = {
        "store_id": None,
        "item_id": None,
        "cat_id": None,
        "dept_id": None if dept == "All" else dept,
        "forecast_origin_week": origin_week,
        "horizon_weeks": horizon,
        "planning_view": mode,
        "demand_segment": demand_segment,
        "zero_share_segment": zero_share_segment,
    }

    crossing_count = int(filtered["quantile_crossing"].sum())
    if crossing_count > 0:
        crossing_pct = crossing_count / len(filtered)
        st.warning(
            f"{crossing_count:,} of {len(filtered):,} rows "
            f"({crossing_pct:.1%}) have quantile crossing. "
            "Scenario ordering may be unreliable for these rows."
        )
    if is_value_mode:
        price_available = filtered["has_sell_price"].mean()
        st.caption(f"Rows with forecast-origin price available: {price_available:.1%}; rows missing price: {1 - price_available:.1%}.")

    metric_columns = (
        ["q50_value", "q90_value", "q95_value", "value_exposure", "q95_stress_value_exposure"]
        if is_value_mode
        else ["q50", "q90", "q95", "unit_uncertainty", "q95_stress_unit_exposure"]
    )
    totals = filtered[metric_columns].sum()
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    if is_value_mode:
        c1.metric("Baseline expected demand value (Q50)", format_currency(totals["q50_value"]))
        c2.metric("Calibrated 90% upside value exposure", format_currency(totals["value_exposure"]))
        c3.metric("Raw Q90 scenario value", format_currency(totals["q90_value"]))
        c4.metric("Raw Q95 scenario value", format_currency(totals["q95_value"]))
        c5.metric("Calibrated 95% stress exposure", format_currency(totals["q95_stress_value_exposure"]))
        st.caption("Planner-facing exposure uses calibrated CQR upper bounds and the item-store selling price available at the forecast-origin week.")
    else:
        c1.metric("Baseline expected unit demand (Q50)", format_units(totals["q50"]))
        c2.metric("Calibrated 90% upside unit exposure", format_units(totals["unit_uncertainty"]))
        c3.metric("Raw Q90 scenario units", format_units(totals["q90"]))
        c4.metric("Raw Q95 scenario units", format_units(totals["q95"]))
        c5.metric("Calibrated 95% stress units", format_units(totals["q95_stress_unit_exposure"]))
    review_count = int(filtered["review_needed"].sum())
    c6.metric("Rows for review", f"{format_units(review_count)} / {format_units(len(filtered))}", f"{review_count / max(len(filtered), 1):.1%}")
    st.caption(f"{value_uncertainty_caption() if is_value_mode else uncertainty_caption()} {review_caption()}")

    total_label = "Raw Q90 scenario value" if is_value_mode else "Raw Q90 scenario units"
    exposure_label = "Calibrated 90% upside value exposure" if is_value_mode else "Calibrated 90% upside unit exposure"
    total_column = "q90_value" if is_value_mode else "q90"
    exposure_column = "value_exposure" if is_value_mode else "unit_uncertainty"
    tabs = st.tabs(["Total At Stake", "Upside Exposure"])
    with tabs[0]:
        left, right = st.columns(2)
        with left:
            show_rankings(filtered, "store_id", total_column, total_label, is_value_mode)
        with right:
            show_rankings(filtered, "cat_id", total_column, total_label, is_value_mode)
        show_rankings(filtered, "demand_segment", total_column, total_label, is_value_mode)
    with tabs[1]:
        left, right = st.columns(2)
        with left:
            show_rankings(filtered, "store_id", exposure_column, exposure_label, is_value_mode)
        with right:
            show_rankings(filtered, "cat_id", exposure_column, exposure_label, is_value_mode)
        show_rankings(filtered, "demand_segment", exposure_column, exposure_label, is_value_mode)

    st.subheader("Planner Review Rows")
    st.caption("Planner review is the top 10% by calibrated 90% upside value exposure for the selected forecast window. Reason columns explain other risk signals.")
    review_rows = filtered[filtered["review_needed"]].sort_values("value_exposure" if is_value_mode else "unit_uncertainty", ascending=False).head(25)
    all_reasons = sorted({
        r.strip()
        for reasons in review_rows["review_reason"].dropna()
        for r in reasons.split(";")
        if r.strip()
    })
    if all_reasons:
        selected_reasons = st.multiselect("Filter by review reason", all_reasons, default=all_reasons)
        if selected_reasons:
            review_rows = review_rows[review_rows["review_reason"].apply(
                lambda r: any(s in r for s in selected_reasons)
            )]
    event = st.dataframe(
        display_review_rows(review_rows, is_value_mode),
        hide_index=True,
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-row",
    )
    if event.selection.rows:
        selected = review_rows.iloc[event.selection.rows[0]]
        st.session_state["store_origin_week"] = origin_week
        st.info(
            f"Selected: **{selected['store_id']}** / **{selected['item_id']}** "
            "— navigate to Store View or SKU View to drill in."
        )

    st.info(
        "The model produces probabilistic unit-demand forecasts. The dashboard adds a value-aware planning layer by combining those forecasts with item-store prices, so planners can compare operational demand risk and monetary exposure."
    )
    return _active_filters


def show_rankings(frame, group_column: str, rank_column: str, label: str, is_value_mode: bool) -> None:
    title_prefix = {
        "store_id": "Stores",
        "cat_id": "Categories",
        "demand_segment": "Demand Segments",
    }.get(group_column, group_column)
    st.subheader(f"{title_prefix} by {label}")
    sort_col = {"q90_value": "total_q90", "q90": "total_q90", "value_exposure": "upside", "unit_uncertainty": "upside"}[rank_column]
    grouped = (
        frame.groupby(group_column, as_index=False)
        .agg(
            baseline=("q50_value" if is_value_mode else "q50", "sum"),
            total_q90=("q90_value" if is_value_mode else "q90", "sum"),
            total_q95=("q95_value" if is_value_mode else "q95", "sum"),
            upside=("value_exposure" if is_value_mode else "unit_uncertainty", "sum"),
            stress=("q95_stress_value_exposure" if is_value_mode else "q95_stress_unit_exposure", "sum"),
            review_count=("review_needed", "sum"),
        )
        .sort_values(sort_col, ascending=False)
        .head(10)
    )
    fig = go.Figure()
    fig.add_bar(name="Baseline (Q50)", x=grouped[group_column], y=grouped["baseline"])
    fig.add_bar(name="Calibrated 90% upside", x=grouped[group_column], y=grouped["upside"])
    fig.add_bar(name="Calibrated 95% stress", x=grouped[group_column], y=grouped["stress"])
    fig.update_layout(barmode="stack", height=350, margin=dict(t=10, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02))
    chart_key = f"planning_rankings_{group_column}_{rank_column}_{'value' if is_value_mode else 'unit'}"
    st.plotly_chart(fig, use_container_width=True, key=chart_key)
    st.dataframe(rename_columns(grouped, is_value_mode), hide_index=True, use_container_width=True)


def rename_columns(frame, is_value_mode: bool):
    labels = (
        {
            "baseline": "Baseline expected demand value (Q50)",
            "total_q90": "Raw Q90 scenario value",
            "total_q95": "Raw Q95 scenario value",
            "upside": "Calibrated 90% upside value exposure",
            "stress": "Calibrated 95% stress exposure",
        }
        if is_value_mode
        else {
            "baseline": "Baseline expected unit demand (Q50)",
            "total_q90": "Raw Q90 scenario units",
            "total_q95": "Raw Q95 scenario units",
            "upside": "Calibrated 90% upside unit exposure",
            "stress": "Calibrated 95% stress units",
        }
    )
    return frame.rename(
        columns={
            "store_id": "Store",
            "cat_id": "Category",
            "demand_segment": "Demand segment",
            "review_count": "Item-store rows for review",
            **labels,
        }
    )


def display_review_rows(frame, is_value_mode: bool):
    base_columns = ["store_id", "item_id", "cat_id", "dept_id"]
    reason_columns = ["review_reason", "review_unit_flag", "review_value_exposure_flag", "review_total_value_flag", "review_intermittent_flag"]
    if is_value_mode:
        columns = base_columns + ["sell_price", "q50_value", "value_exposure", "q90_value", "q95_value"] + reason_columns
        labels = {
            "sell_price": "Origin-week price",
            "q50_value": "Baseline expected demand value (Q50)",
            "value_exposure": "Calibrated 90% upside value exposure",
            "q90_value": "Raw Q90 scenario value",
            "q95_value": "Raw Q95 scenario value",
        }
    else:
        columns = base_columns + ["q50", "unit_uncertainty", "q90", "q95"] + reason_columns
        labels = {
            "q50": "Baseline expected unit demand (Q50)",
            "unit_uncertainty": "Calibrated 90% upside unit exposure",
            "q90": "Raw Q90 scenario units",
            "q95": "Raw Q95 scenario units",
        }
    return frame[columns].rename(
        columns={
            "store_id": "Store",
            "item_id": "Item",
            "cat_id": "Category",
            "dept_id": "Department",
            **labels,
            "review_unit_flag": "Large unit uncertainty",
            "review_value_exposure_flag": "Large value exposure",
            "review_total_value_flag": "High total value at stake",
            "review_intermittent_flag": "Intermittent demand risk",
            "review_reason": "Review reason",
        }
    )
