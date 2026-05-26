from __future__ import annotations

import pandas as pd


def add_priority_ranks(frame: pd.DataFrame) -> pd.DataFrame:
    ranked = frame.copy()
    score = pd.to_numeric(ranked["calibrated_90_upside_value_exposure"], errors="coerce").fillna(0)
    ranked["priority_score"] = score
    ranked["priority_rank_portfolio"] = score.rank(method="first", ascending=False).astype(int)
    ranked["priority_rank_store"] = (
        ranked.groupby("store_id")["priority_score"].rank(method="first", ascending=False).astype(int)
    )
    if "cat_id" in ranked:
        ranked["priority_rank_category"] = (
            ranked.groupby("cat_id")["priority_score"].rank(method="first", ascending=False).astype(int)
        )
    else:
        ranked["priority_rank_category"] = pd.NA
    ranked["primary_reason"] = ranked.get("review_reason", "Calibrated value exposure").fillna("Calibrated value exposure")
    return ranked
