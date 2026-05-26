from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from src.api import main
from src.llm.chains import LangChainUnavailable


def test_analyst_query_returns_http_error_when_agent_runtime_fails(monkeypatch) -> None:
    def fail_answer_query(payload: dict[str, object]) -> dict[str, object]:
        raise LangChainUnavailable("agent unavailable")

    monkeypatch.setattr(main, "answer_query", fail_answer_query)
    client = TestClient(main.app)

    response = client.post(
        "/analyst/query",
        json={"page": "planning_snapshot", "question": "Summarize exposure.", "active_filters": {}},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "agent unavailable"
