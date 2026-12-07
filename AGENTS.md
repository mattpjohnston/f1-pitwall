# F1 Pit Wall Repository Guide

- `src/f1_core/`: Pure Python causal F1 modeling, ingestion, simulation wrappers, and Litestar + Granian API/WebSocket server (`uv`, `ruff`, `ty`, `pytest`).
- `crates/f1-core-sim/`: Dual-target Rust crate (`--features python` via `maturin`, `--features wasm` via `wasm-bindgen` into `web/src/wasm/`).
- `web/`: TanStack Solid Start + Solid 2.0 + StyleX + Three.js WebGPU workstation (`pnpm`, `oxfmt`, `oxlint`, `tsc`, `vitest`).
  - Always run `pnpm run build` before `pnpm run typecheck` after route changes so `routeTree.gen.ts` regenerates.
  - Keep `stylex.attrs(...)` free of local arrow functions and never mix static `class` with `stylex.attrs` on the same element.
- Model promotion discipline: never promote an ML model over a classical DS baseline unless out-of-sample 2025 & 2026 holdout proper-scoring metrics improve (`outputs/eval_*.json`, `mlops/databricks/src/promotion_gate.py`).
