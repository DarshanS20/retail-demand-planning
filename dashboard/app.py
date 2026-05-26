from __future__ import annotations

import streamlit as st

from dashboard.components.chat_bubble import render_chat_bubble
from dashboard.data_access import data_source_label
from dashboard.views import portfolio_overview, sku_view, store_view


st.set_page_config(
    page_title="Walmart M5 Demand Planning",
    page_icon=None,
    layout="wide",
)

PAGES = {
    "Planning Snapshot": "planning_snapshot",
    "Store View": "store_view",
    "SKU / Item-Store View": "item_store_view",
}


def main() -> None:
    st.sidebar.title("Demand Planning")
    st.sidebar.caption("Value-aware forecast dashboard")
    st.sidebar.caption(f"Data source: {data_source_label()}")
    selected_page = st.sidebar.radio("Page", list(PAGES.keys()), label_visibility="collapsed")
    page_key = PAGES[selected_page]

    if selected_page == "Planning Snapshot":
        active_filters = portfolio_overview.render()
        render_chat_bubble(page=page_key, active_filters=active_filters or {})

    elif selected_page == "Store View":
        active_filters = store_view.render()
        render_chat_bubble(page=page_key, active_filters=active_filters or {})

    elif selected_page == "SKU / Item-Store View":
        active_filters = sku_view.render()
        render_chat_bubble(page=page_key, active_filters=active_filters or {}, enable_explain_row=True)


if __name__ == "__main__":
    main()
