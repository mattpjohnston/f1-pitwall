# F1 Pit Wall (`f1-core` + WebGPU Strategy Workstation)

Strictly causal Formula 1 race strategy, Saturday qualifying intelligence, 20Hz GPS car telemetry, and multi-agent game-theoretic pit-wall optimization built on `f1-core` (Python + dual-target Rust PyO3/WASM) and a TanStack Solid Start + Three.js WebGPU workstation.

## Architecture

- **`src/f1_core/`** — Pure Formula 1 ML/DS & causal simulation engine:
  - `core/`: `lap_end`-strict causal snapshots, pit-corrected virtual positions, FIA penalty ledger.
  - `ingest/`: OpenF1 Race, Practice, Qualifying, 3D GPS `/location`, and 20Hz `/car_data` Pydantic v2 loaders (92 cached Grand Prix + 2025 Sakhir & Silverstone Qualifying telemetry).
  - `models/`:
    - `pace_bayes.py` (`M1-v2` team-clustered online Kalman state estimator)
    - `pace_hybrid.py` (`ML-1` residual GBDT + horizon-scaled `OnlineACI`)
    - `pace_cqr.py` (`ML-6` Conformalized Quantile Regression + `ML-7` Neural MLP head-to-head gate)
    - `survival_cliff.py` (`ML-5` discrete-time gradient-boosted tyre cliff survival vs classical logistic `DS0`)
    - `pit_policy.py` (`PM2` pit trigger + `CM1` next compound), `overtake.py` (`OM1` + `DB0`), `sc_hazard.py` (`SCB1`)
    - `qualifying.py` (103%-filtered within-driver Huber track evolution, kinematic clean-air garage release window optimizer, Q1/Q2/Q3 cutoff probabilities, and 20Hz distance-aligned mini-sector + braking/apex corner diagnostics)
  - `server/`: Litestar + Granian HTTP/WebSocket replay & live server (`app.py`) + deterministic tool-calling AI Strategy Engineer (`copilot.py`).
- **`crates/f1-core-sim/`** — Dual-target Rust crate (`PyO3` native Python wheel + `wasm-bindgen` browser WASM):
  - Coupled 20-car Monte Carlo (`Sim20`) with ChaCha8 Common Random Numbers (CRN) and FIA dry 2-compound rules.
  - Multi-Agent Game-Theoretic Pit Duel Solver (`solve_nash_pit_duel_json`): exact CRN bimatrix payoffs, sequential Stackelberg undercut/cover optimum, Iterative Regret Matching mixed Nash equilibrium, and cooperative 2-car teammate split optimization.
- **`web/`** — Dark-first Pit-Wall Command Center (`/`):
  - Precision 3D CAD Pit-Wall Circuit Telemetry Stage driven by real 1:1 FIA/OpenF1 GPS coordinates and elevation profiles, with radial telemetry grid, FIA Sector 1/2/3 rails, 24-mini-sector speed-delta rails, Pirelli compound halos, aerodynamic wake streaks, and pulsing pit-rejoin corridor.
  - Integrated **First-Principles DS/ML Companion** (`First-Principles Lab` tab + inline `? First Principles` explainers) covering signal decomposition, online Bayesian Kalman filtering, residual GBDT + OnlineACI/CQR, discrete-time survival, CRN Nash game theory, and within-driver qualifying econometrics with 6 interactive labs.

## 86-Race Out-of-Sample Promotion Gates (40 Train 2023–2024 → 24 Unseen 2025 → 22 Unseen 2026)

Every ML model is gated strictly out-of-sample against its classical DS baseline; candidates that fail holdout proper-scoring rules remain honestly rejected:

- **Promoted ML:** `ML-1` Hybrid Pace + OnlineACI, `ML-5` Tyre Cliff Survival (`CLIFF-GBDT` beats `DS0` on both 2025 PR-AUC `0.537` vs `0.491` & 2026 `0.562` vs `0.522`), `ML-6` Conformalized Quantile Regression (`CQR` beats `ML-1` Winkler80 on 2025 `2.021` vs `2.191` & 2026 `3.835` vs `4.050`), `PM2` Pit Trigger, `CM1` Next Compound, `OM1` Overtake.
- **Honestly Rejected (Classical DS Kept):** `DM1` Traffic GBDT (`DB0` linear kept), `ML-4` Safety Car GBDT (`SCB1` regularized prior kept), `ML-7` Neural Sequence MLP (rejected vs `ML-1` GBDT on unseen 2025 MAE `0.395` vs `0.379` & 2026 `0.644` vs `0.606`).

## Quickstart & Checks

```bash
# Python & Rust verification
uv sync
cargo test --manifest-path crates/f1-core-sim/Cargo.toml
uv run maturin develop --release --manifest-path crates/f1-core-sim/Cargo.toml --features python
uv run ruff check . && uv run ruff format --check .
uv run ty check --exclude scripts/build_f1_assets_glb.py
uv run pytest -q

# Web build, lint, typecheck & unit tests
cd web && pnpm install && pnpm run build && pnpm run typecheck && pnpm run lint && pnpm run format:check && pnpm run test

# Live Litestar + Granian Pit-Wall API + WebSocket server
PYTHONPATH=src uv run python -m f1_core.server
```
