from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


STORE_ID_RE = re.compile(r"\b(?:CA|TX|WI)_\d\b", re.IGNORECASE)


@dataclass(frozen=True)
class ContextScope:
    page: str
    scope_type: str = "portfolio"
    run_id: str = "latest"
    store_id: str | None = None
    item_id: str | None = None
    cat_id: str | None = None
    dept_id: str | None = None
    forecast_origin_week: int | None = None
    horizon_weeks: int | None = 4
    allowed_store_ids: tuple[str, ...] = ()
    allowed_item_ids: tuple[str, ...] = ()
    forbidden_scope_message: str = ""

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "ContextScope":
        filters = payload.get("active_filters") or {}
        page = str(payload.get("page", "planning_snapshot"))
        scope_type = scope_type_for_page(page)
        store_id = _clean(filters.get("store_id") or payload.get("store_id"))
        item_id = _clean(filters.get("item_id") or payload.get("item_id"))
        cat_id = _clean(filters.get("cat_id"))
        dept_id = _clean(filters.get("dept_id"))
        forecast_origin_week = _to_int(filters.get("forecast_origin_week"))
        horizon_weeks = _to_int(filters.get("horizon_weeks")) or 4

        allowed_store_ids: tuple[str, ...] = ()
        allowed_item_ids: tuple[str, ...] = ()
        forbidden = "Portfolio context may discuss all stores and categories, but cannot make inventory decisions."
        if scope_type == "store":
            allowed_store_ids = (store_id,) if store_id else ()
            forbidden = (
                f"I can answer for {store_id} on this page. Switch to Planning Snapshot for portfolio-wide comparisons."
                if store_id
                else "Store View requires an active store before analyst answers are available."
            )
        elif scope_type == "item_store":
            allowed_store_ids = (store_id,) if store_id else ()
            allowed_item_ids = (item_id,) if item_id else ()
            forbidden = (
                f"I can explain {item_id} in {store_id} only. Switch to Store View for store-wide SKU rankings."
                if store_id and item_id
                else "Item-Store View requires an active store and item before analyst answers are available."
            )
        elif scope_type == "model_trust":
            allowed_store_ids = (store_id,) if store_id else ()
            forbidden = "Model Trust context discusses planner-facing forecast reliability limits; it cannot make replenishment decisions."

        return cls(
            scope_type=scope_type,
            page=page,
            run_id=str(payload.get("run_id", "latest")),
            store_id=store_id,
            item_id=item_id,
            cat_id=cat_id,
            dept_id=dept_id,
            forecast_origin_week=forecast_origin_week,
            horizon_weeks=horizon_weeks,
            allowed_store_ids=allowed_store_ids,
            allowed_item_ids=allowed_item_ids,
            forbidden_scope_message=forbidden,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "scope_type": self.scope_type,
            "page": self.page,
            "run_id": self.run_id,
            "store_id": self.store_id,
            "item_id": self.item_id,
            "cat_id": self.cat_id,
            "dept_id": self.dept_id,
            "forecast_origin_week": self.forecast_origin_week,
            "horizon_weeks": self.horizon_weeks,
            "allowed_store_ids": list(self.allowed_store_ids),
            "allowed_item_ids": list(self.allowed_item_ids),
            "forbidden_scope_message": self.forbidden_scope_message,
        }

    def active_scope_text(self) -> str:
        stores = list(self.allowed_store_ids) or ["all stores"]
        items = list(self.allowed_item_ids) or (["all items in selected store"] if self.scope_type == "store" else ["all items"])
        return (
            "Active scope:\n"
            f"page = {self.page}\n"
            f"scope_type = {self.scope_type}\n"
            f"run_id = {self.run_id}\n"
            f"forecast_origin_week = {self.forecast_origin_week or 'latest run origin'}\n"
            f"horizon_weeks = {self.horizon_weeks}\n"
            f"allowed_store_ids = {stores}\n"
            f"allowed_item_ids = {items}\n"
            f"forbidden = {self.forbidden_scope_message}"
        )

    def readiness_error(self) -> str | None:
        if self.scope_type == "store" and not self.store_id:
            return self.forbidden_scope_message
        if self.scope_type == "item_store" and (not self.store_id or not self.item_id):
            return self.forbidden_scope_message
        return None

    def mentioned_store_ids(self, text: str) -> set[str]:
        return {match.upper() for match in STORE_ID_RE.findall(text)}

    def outside_store_mentions(self, text: str) -> set[str]:
        mentioned = self.mentioned_store_ids(text)
        allowed = {store.upper() for store in self.allowed_store_ids}
        return mentioned - allowed if allowed else mentioned


def _clean(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "all"}:
        return None
    return text


def _to_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def scope_type_for_page(page: str) -> str:
    normalized = page.lower().replace(" ", "_").replace("/", "_")
    if "reliability" in normalized or "model_trust" in normalized or "calibration" in normalized:
        return "model_trust"
    if "sku" in normalized or "item" in normalized:
        return "item_store"
    if "store" in normalized:
        return "store"
    return "portfolio"
