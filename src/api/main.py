from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse

from src.api.schemas import AnalystQuery, ExplainRowRequest
from src.llm.analyst import answer_query, explain_row
from src.llm.chains import LangChainUnavailable
from src.serving import repositories as repo
from src.storage.db import connection_available


app = FastAPI(title="Demand Risk Analyst API", version="0.1.0")


def records(frame):
    return {"records": frame.to_dict(orient="records")}


@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "database_available": connection_available()}


@app.get("/dashboard/tables/{table_name}")
def dashboard_table(table_name: str) -> dict[str, object]:
    try:
        return {"records": repo.table_records(table_name)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/runs")
def runs() -> dict[str, object]:
    return records(repo.get_runs())


@app.get("/runs/latest")
def latest_run() -> dict[str, object]:
    run_id = repo.latest_run_id()
    frame = repo.get_runs()
    latest = frame[frame["run_id"] == run_id]
    return latest.iloc[0].to_dict()


@app.get("/forecast/snapshot")
def forecast_snapshot(run_id: str = "latest", limit: int = Query(500, ge=1, le=5000)) -> dict[str, object]:
    return records(repo.get_forecast_snapshot(run_id, limit))


@app.get("/forecast/item-store/{store_id}/{item_id}")
def forecast_item_store(store_id: str, item_id: str, run_id: str = "latest") -> dict[str, object]:
    return records(repo.get_item_store(run_id, store_id, item_id))


@app.get("/risk/review-queue")
def review_queue(run_id: str = "latest", store_id: str | None = None, top_k: int = Query(100, ge=1, le=1000)) -> dict[str, object]:
    return records(repo.get_review_queue(run_id, store_id, top_k))


@app.get("/risk/stores/{store_id}")
def store_risk(store_id: str, run_id: str = "latest") -> dict[str, object]:
    return records(repo.get_store_summary(run_id, store_id))


@app.get("/risk/categories")
def category_risk(run_id: str = "latest", store_id: str | None = None) -> dict[str, object]:
    return records(repo.get_category_summary(run_id, store_id))


@app.get("/calibration/summary")
def calibration_summary(run_id: str = "latest", store_id: str | None = None) -> dict[str, object]:
    return records(repo.get_calibration_summary(run_id, store_id))


@app.get("/models/registry")
def model_registry(run_id: str = "latest") -> dict[str, object]:
    return records(repo.get_model_registry(run_id))


@app.post("/analyst/query")
def analyst_query(payload: AnalystQuery) -> dict[str, object]:
    try:
        return answer_query(payload.model_dump())
    except LangChainUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/analyst/explain-row")
def analyst_explain_row(payload: ExplainRowRequest) -> dict[str, object]:
    try:
        return explain_row(payload.model_dump())
    except LangChainUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/analyst/planning-window-brief")
def planning_window_brief(payload: AnalystQuery) -> dict[str, object]:
    scoped = payload.model_dump()
    scoped["question"] = scoped.get("question") or "Summarize this 4-week calibrated demand-risk planning window."
    try:
        return answer_query(scoped)
    except LangChainUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/analyst/audit")
def analyst_audit(limit: int = Query(25, ge=1, le=200)) -> dict[str, object]:
    try:
        return records(repo.get_llm_audit_events(limit))
    except Exception as exc:
        return {"records": [], "database_available": False, "error": str(exc)}


@app.get("/analyst/tool-calls")
def analyst_tool_calls(session_id: str | None = None, limit: int = Query(25, ge=1, le=200)) -> dict[str, object]:
    try:
        return records(repo.get_llm_tool_calls(session_id, limit))
    except Exception as exc:
        return {"records": [], "database_available": False, "error": str(exc)}
