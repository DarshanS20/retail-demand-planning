from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

try:
    import psycopg
except ImportError:  # pragma: no cover - exercised in bare local environments
    psycopg = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE_URL = "postgresql://demand_user:demand_pass@localhost:5432/demand_risk"


def database_url() -> str:
    return os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)


def connect():
    if psycopg is None:
        raise RuntimeError("psycopg is not installed. Install requirements.txt to use Postgres access.")
    return psycopg.connect(database_url())


def run_sql_file(path: str | Path) -> None:
    sql_path = Path(path)
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(sql_path.read_text())
        conn.commit()


def fetch_dataframe(query: str, params: tuple[Any, ...] | None = None) -> pd.DataFrame:
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)
            cols = [desc.name for desc in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=cols)


def execute_many(query: str, rows: list[tuple[Any, ...]]) -> None:
    if not rows:
        return
    with connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(query, rows)
        conn.commit()


def connection_available() -> bool:
    try:
        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return True
    except Exception:
        return False
