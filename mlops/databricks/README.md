# Databricks Free Edition MLOps Track (`f1-strategy-lab`)

Isolated production MLOps layer targeting **Databricks Free Edition** (Unity Catalog, Delta Lake Medallion tables, MLflow Model Registry, and Databricks Asset Bundles).

`src/f1_core/` and `crates/f1-core-sim/` stay **100% Spark-free and pure Python/Rust**, while `mlops/databricks/` orchestrates recurring Grand Prix weekend ingestion and regression-gated promotion.

## Architecture

1. **Medallion Delta Tables (`catalog.causal_strategy.*`):**
   - `bronze_openf1_raw`: Immutable raw OpenF1 race and practice payloads.
   - `silver_causal_events`: Schema-validated via `f1_core.ingest.schemas` (`RawLapPayload`, `RawStintPayload` — explicitly dropping `lap_end` so future stint length cannot leak).
   - `gold_training_windows`: Chronological race splits (`2023-2024` train, `2025` unseen, `2026` regulation-shift holdout).
2. **MLflow + Unity Catalog Challenger Promotion Gate (`src/promotion_gate.py`):**
   - Evaluates challenger models strictly on **both** unseen holdout seasons (`2025` and `2026`).
   - Any challenger that worsens out-of-sample LogLoss/CRPS/Brier relative to the `@champion` baseline (such as `ML-4` Safety Car GBDT vs `SCB1`) is automatically tagged `rejected` and blocked from `@champion`.

## Commands (Databricks CLI)

```bash
databricks bundle validate
databricks bundle deploy -t dev
databricks bundle run f1_causal_weekend_pipeline -t dev
```
