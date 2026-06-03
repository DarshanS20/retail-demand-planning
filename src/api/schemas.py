from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AnalystQuery(BaseModel):
    run_id: str = "latest"
    page: str
    question: str
    active_filters: dict[str, Any] = Field(default_factory=dict)
    session_id: str | None = None
    history: list[dict[str, Any]] = Field(default_factory=list)


class ExplainRowRequest(BaseModel):
    run_id: str = "latest"
    page: str = "item_store_view"
    store_id: str
    item_id: str
    active_filters: dict[str, Any] = Field(default_factory=dict)
    session_id: str | None = None
