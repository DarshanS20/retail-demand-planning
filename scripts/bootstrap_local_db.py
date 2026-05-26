from __future__ import annotations

import argparse
from typing import Iterable

from src.serving.load_artifacts import insert_all
from src.storage.db import connect


REQUIRED_TABLES = (
    "forecast_runs",
    "forecast_item_store",
    "cqr_corrections",
    "calibration_summary",
)


def table_exists(table_name: str) -> bool:
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.tables
                    WHERE table_schema = 'public'
                      AND table_name = 'forecast_runs'
                )
                """.replace("forecast_runs", table_name)
            )
            return bool(cur.fetchone()[0])


def table_count(table_name: str) -> int:
    if not table_exists(table_name):
        return 0
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {table_name}")
            return int(cur.fetchone()[0])


def local_db_status() -> dict[str, int]:
    return {table: table_count(table) for table in REQUIRED_TABLES}


def db_needs_load(status: dict[str, int]) -> bool:
    if status.get("forecast_runs", 0) <= 0:
        return True
    if status.get("forecast_item_store", 0) <= 0:
        return True
    if status.get("cqr_corrections", 0) < 20:
        return True
    if status.get("calibration_summary", 0) <= 0:
        return True
    return False


def bootstrap(*, force: bool = False, log_mlflow: bool = False) -> None:
    try:
        status = local_db_status()
    except Exception as exc:
        raise SystemExit(
            "Could not connect to local Postgres. Start it first with:\n\n"
            "  brew services start postgresql@16\n\n"
            "Then create the local database/user if you have not already:\n\n"
            "  createuser demand_user\n"
            "  createdb demand_risk -O demand_user\n"
            "  psql -d demand_risk -c \"ALTER USER demand_user WITH PASSWORD 'demand_pass';\"\n\n"
            f"Original error: {exc}"
        ) from exc
    if not db_needs_load(status) and not force:
        print("Local serving DB already looks loaded; skipping artifact load.")
        for table, count in status.items():
            print(f"  {table}: {count:,}")
        return
    if not force:
        print("Local serving DB is missing required serving rows; reloading from artifacts.")
        for table, count in status.items():
            print(f"  {table}: {count:,}")
    print("Loading local serving DB from generated dashboard/model artifacts...")
    insert_all(reset_schema=True, log_mlflow=log_mlflow)
    print("Local serving DB is loaded.")


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Bootstrap local Postgres from generated demand-risk artifacts.")
    parser.add_argument("--force", action="store_true", help="Reload artifacts even if forecast_runs already has rows.")
    parser.add_argument("--with-mlflow", action="store_true", help="Log imported model artifacts to the configured MLflow server.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    bootstrap(force=args.force, log_mlflow=args.with_mlflow)


if __name__ == "__main__":
    main()
