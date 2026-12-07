"""Causal medallion table definitions and schema-enforced bronze -> silver -> gold transforms."""

from __future__ import annotations

import argparse
import importlib
from dataclasses import dataclass
from pathlib import Path

from f1_core.ingest.schemas import RawStintPayload

MEDALLION_TABLES = (
    "bronze_openf1_raw",
    "silver_causal_events",
    "gold_training_windows",
)


@dataclass(frozen=True)
class MedallionTableNames:
    """Three-level Unity Catalog table names (`catalog.schema.table`)."""

    catalog: str
    schema: str

    @property
    def bronze_raw(self) -> str:
        return f"{self.catalog}.{self.schema}.bronze_openf1_raw"

    @property
    def silver_causal(self) -> str:
        return f"{self.catalog}.{self.schema}.silver_causal_events"

    @property
    def gold_windows(self) -> str:
        return f"{self.catalog}.{self.schema}.gold_training_windows"


def sanitize_stint_record_json(raw_json: str) -> dict[str, int | str | None]:
    """Validate an OpenF1 stint JSON row at the edge, stripping `lap_end` leakage."""
    parsed = RawStintPayload.model_validate_json(raw_json)
    return {
        "driver_number": parsed.driver_number,
        "stint_number": parsed.stint_number,
        "lap_start": parsed.lap_start,
        "compound": parsed.compound,
        "tyre_age_at_start": parsed.tyre_age_at_start,
    }


def build_medallion_sql_ddl(tables: MedallionTableNames) -> tuple[str, str, str]:
    """Return Unity Catalog Delta DDL statements for bronze, silver, and gold layers."""
    bronze = (
        f"CREATE TABLE IF NOT EXISTS {tables.bronze_raw} "
        "(session_key BIGINT, payload_kind STRING, raw_json STRING, ingested_at TIMESTAMP) "
        "USING DELTA"
    )
    silver = (
        f"CREATE TABLE IF NOT EXISTS {tables.silver_causal} "
        "(season INT, session_key BIGINT, driver_number INT, lap_number INT, "
        "event_ts TIMESTAMP, compound STRING, lap_duration DOUBLE) "
        "USING DELTA"
    )
    gold = (
        f"CREATE TABLE IF NOT EXISTS {tables.gold_windows} "
        "(split_name STRING, season INT, session_key BIGINT, driver_number INT, "
        "lap_number INT, delta_to_baseline DOUBLE, pit_next_lap BOOLEAN) "
        "USING DELTA"
    )
    return bronze, silver, gold


def main(argv: list[str] | None = None) -> int:
    """Entrypoint invoked by Databricks Asset Bundle `medallion_ingest` task."""
    parser = argparse.ArgumentParser(description="F1 causal medallion ingest")
    parser.add_argument("--catalog", default="f1_strategy_lab")
    parser.add_argument("--schema", default="causal_strategy")
    args = parser.parse_args(argv)

    tables = MedallionTableNames(catalog=args.catalog, schema=args.schema)
    ddl = build_medallion_sql_ddl(tables)

    try:
        pyspark_sql = importlib.import_module("pyspark.sql")
    except ModuleNotFoundError:
        out_path = Path("outputs/databricks_medallion_ddl.sql")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(";\n".join(ddl) + ";\n", encoding="utf-8")
        return 0

    spark = pyspark_sql.SparkSession.builder.getOrCreate()
    for stmt in ddl:
        spark.sql(stmt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
