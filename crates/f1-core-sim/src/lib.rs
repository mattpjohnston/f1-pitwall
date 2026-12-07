pub mod models;
pub mod sim;
pub mod types;

use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::models::SimSerializedModels;
use crate::sim::{
    forecast_live_field, simulate_action, solve_nash_pit_duel, sweep_joint_strategies,
    sweep_pit_window,
};
use crate::types::{SimInitialGrid, SimPerturbation, TargetPitAction};

thread_local! {
    static MODEL_CACHE: RefCell<Vec<(u64, String, Arc<SimSerializedModels>)>> =
        const { RefCell::new(Vec::new()) };
}

fn parse_models(models_json: Option<&str>) -> Result<Option<Arc<SimSerializedModels>>, String> {
    let s = match models_json {
        Some(s) if !s.trim().is_empty() => s,
        _ => return Ok(None),
    };
    let mut hasher = DefaultHasher::new();
    s.hash(&mut hasher);
    let h = hasher.finish();
    if let Some(cached) = MODEL_CACHE.with(|cell| {
        cell.borrow()
            .iter()
            .find(|(ch, cs, _)| *ch == h && cs == s)
            .map(|(_, _, m)| Arc::clone(m))
    }) {
        return Ok(Some(cached));
    }
    let parsed: SimSerializedModels =
        serde_json::from_str(s).map_err(|e| format!("Invalid models JSON: {e}"))?;
    let arc = Arc::new(parsed);
    MODEL_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.len() >= 6 {
            cache.remove(0);
        }
        cache.push((h, s.to_owned(), Arc::clone(&arc)));
    });
    Ok(Some(arc))
}

pub fn run_action_json(
    grid_json: &str,
    action_json: &str,
    pert_json: Option<&str>,
    n_rollouts: usize,
    seed: u64,
    models_json: Option<&str>,
) -> Result<String, String> {
    let grid: SimInitialGrid =
        serde_json::from_str(grid_json).map_err(|e| format!("Invalid grid JSON: {e}"))?;
    let action: TargetPitAction =
        serde_json::from_str(action_json).map_err(|e| format!("Invalid action JSON: {e}"))?;
    let pert: SimPerturbation = match pert_json {
        Some(s) if !s.trim().is_empty() => {
            serde_json::from_str(s).map_err(|e| format!("Invalid perturbation JSON: {e}"))?
        }
        _ => SimPerturbation::default(),
    };
    let models = parse_models(models_json)?;
    let summary = simulate_action(&grid, &action, &pert, models.as_deref(), n_rollouts, seed)?;
    serde_json::to_string(&summary).map_err(|e| format!("Serialize error: {e}"))
}

pub fn run_sweep_pit_json(
    grid_json: &str,
    driver_number: u16,
    candidate_laps_json: &str,
    next_compound: &str,
    actual_pit_lap: Option<i32>,
    pert_json: Option<&str>,
    n_rollouts: usize,
    seed: u64,
    include_sensitivity: bool,
    models_json: Option<&str>,
) -> Result<String, String> {
    let grid: SimInitialGrid =
        serde_json::from_str(grid_json).map_err(|e| format!("Invalid grid JSON: {e}"))?;
    let cands: Vec<Option<i32>> = serde_json::from_str(candidate_laps_json)
        .map_err(|e| format!("Invalid candidate laps JSON: {e}"))?;
    let pert: SimPerturbation = match pert_json {
        Some(s) if !s.trim().is_empty() => {
            serde_json::from_str(s).map_err(|e| format!("Invalid perturbation JSON: {e}"))?
        }
        _ => SimPerturbation::default(),
    };
    let models = parse_models(models_json)?;
    let curve = sweep_pit_window(
        &grid,
        driver_number,
        &cands,
        next_compound,
        actual_pit_lap,
        &pert,
        models.as_deref(),
        n_rollouts,
        seed,
        include_sensitivity,
    )?;
    serde_json::to_string(&curve).map_err(|e| format!("Serialize error: {e}"))
}

pub fn run_sweep_joint_json(
    grid_json: &str,
    driver_number: u16,
    stop1_laps_json: &str,
    stop1_compounds_json: &str,
    stop2_laps_json: Option<&str>,
    stop2_compounds_json: Option<&str>,
    pert_json: Option<&str>,
    n_rollouts: usize,
    seed: u64,
    top_k: usize,
    models_json: Option<&str>,
) -> Result<String, String> {
    let grid: SimInitialGrid =
        serde_json::from_str(grid_json).map_err(|e| format!("Invalid grid JSON: {e}"))?;
    let s1_laps: Vec<i32> =
        serde_json::from_str(stop1_laps_json).map_err(|e| format!("Invalid stop1_laps: {e}"))?;
    let s1_comps: Vec<String> = serde_json::from_str(stop1_compounds_json)
        .map_err(|e| format!("Invalid stop1_compounds: {e}"))?;
    let s2_laps: Option<Vec<i32>> = match stop2_laps_json {
        Some(s) if !s.trim().is_empty() && s.trim() != "null" => {
            Some(serde_json::from_str(s).map_err(|e| format!("Invalid stop2_laps: {e}"))?)
        }
        _ => None,
    };
    let s2_comps: Option<Vec<String>> = match stop2_compounds_json {
        Some(s) if !s.trim().is_empty() && s.trim() != "null" => {
            Some(serde_json::from_str(s).map_err(|e| format!("Invalid stop2_compounds: {e}"))?)
        }
        _ => None,
    };
    let pert: SimPerturbation = match pert_json {
        Some(s) if !s.trim().is_empty() => {
            serde_json::from_str(s).map_err(|e| format!("Invalid perturbation JSON: {e}"))?
        }
        _ => SimPerturbation::default(),
    };
    let models = parse_models(models_json)?;
    let opts = sweep_joint_strategies(
        &grid,
        driver_number,
        &s1_laps,
        &s1_comps,
        s2_laps.as_deref(),
        s2_comps.as_deref(),
        &pert,
        models.as_deref(),
        n_rollouts,
        seed,
        top_k,
    )?;
    serde_json::to_string(&opts).map_err(|e| format!("Serialize error: {e}"))
}

pub fn run_nash_pit_duel_json(
    grid_json: &str,
    ego_driver_number: u16,
    rival_driver_number: u16,
    candidate_laps_json: &str,
    next_compound: &str,
    pert_json: Option<&str>,
    n_rollouts: usize,
    seed: u64,
    models_json: Option<&str>,
) -> Result<String, String> {
    let grid: SimInitialGrid =
        serde_json::from_str(grid_json).map_err(|e| format!("Invalid grid JSON: {e}"))?;
    let cands: Vec<Option<i32>> = serde_json::from_str(candidate_laps_json)
        .map_err(|e| format!("Invalid candidate laps JSON: {e}"))?;
    let pert: SimPerturbation = match pert_json {
        Some(s) if !s.trim().is_empty() => {
            serde_json::from_str(s).map_err(|e| format!("Invalid perturbation JSON: {e}"))?
        }
        _ => SimPerturbation::default(),
    };
    let models = parse_models(models_json)?;
    let res = solve_nash_pit_duel(
        &grid,
        ego_driver_number,
        rival_driver_number,
        &cands,
        next_compound,
        &pert,
        models.as_deref(),
        n_rollouts,
        seed,
    )?;
    serde_json::to_string(&res).map_err(|e| format!("Serialize error: {e}"))
}

pub fn run_forecast_live_field_json(
    grid_json: &str,
    pert_json: Option<&str>,
    n_rollouts: usize,
    seed: u64,
    models_json: Option<&str>,
) -> Result<String, String> {
    let grid: SimInitialGrid =
        serde_json::from_str(grid_json).map_err(|e| format!("Invalid grid JSON: {e}"))?;
    let pert: SimPerturbation = match pert_json {
        Some(s) if !s.trim().is_empty() => {
            serde_json::from_str(s).map_err(|e| format!("Invalid perturbation JSON: {e}"))?
        }
        _ => SimPerturbation::default(),
    };
    let models = parse_models(models_json)?;
    let fc = forecast_live_field(&grid, &pert, models.as_deref(), n_rollouts, seed)?;
    serde_json::to_string(&fc).map_err(|e| format!("Serialize error: {e}"))
}

#[derive(serde::Deserialize, serde::Serialize)]
struct ModelProbeOut {
    pm2: Vec<f64>,
    cm1: Vec<[f64; 3]>,
    om1: Vec<f64>,
    db0: Vec<f64>,
    scb1: Vec<f64>,
}

pub fn eval_models_probe(
    models_json: &str,
    x_pit_json: &str,
    x_cm_json: &str,
    x_ov_json: &str,
    x_sc_json: &str,
) -> Result<String, String> {
    let models = parse_models(Some(models_json))?.ok_or("Missing models_json")?;
    let x_pit: Vec<Vec<f64>> =
        serde_json::from_str(x_pit_json).map_err(|e| format!("Invalid x_pit: {e}"))?;
    let x_cm: Vec<Vec<f64>> =
        serde_json::from_str(x_cm_json).map_err(|e| format!("Invalid x_cm: {e}"))?;
    let x_ov: Vec<Vec<f64>> =
        serde_json::from_str(x_ov_json).map_err(|e| format!("Invalid x_ov: {e}"))?;
    let x_sc: Vec<[f64; 3]> =
        serde_json::from_str(x_sc_json).map_err(|e| format!("Invalid x_sc: {e}"))?;

    let pm2 = if models.has_pit_model() {
        x_pit
            .iter()
            .map(|r| models.predict_pit_proba(r).unwrap_or(0.0))
            .collect()
    } else {
        Vec::new()
    };
    let cm1 = if models.cm1_cb.is_some() || models.cm1_xgb.is_some() || models.cm1.is_some() {
        x_cm.iter()
            .map(|r| models.predict_compound_probs(r).unwrap_or([0.2, 0.35, 0.45]))
            .collect()
    } else {
        Vec::new()
    };
    let om1 = if models.om1_cb.is_some() || models.om1.is_some() {
        x_ov
            .iter()
            .map(|r| models.predict_overtake_proba(r).unwrap_or(0.0))
            .collect()
    } else {
        Vec::new()
    };
    let db0 = match models.db0.as_ref() {
        Some(m) => x_ov
            .iter()
            .map(|r| m.predict(&[r[0], r[1]]))
            .collect(),
        None => Vec::new(),
    };
    let scb1 = match models.scb1.as_ref() {
        Some(m) => x_sc
            .iter()
            .map(|r| m.predict_per_lap_hazard(r[0], r[1], r[2]))
            .collect(),
        None => Vec::new(),
    };
    serde_json::to_string(&ModelProbeOut {
        pm2,
        cm1,
        om1,
        db0,
        scb1,
    })
    .map_err(|e| format!("Serialize probe error: {e}"))
}

#[cfg(feature = "python")]
mod py_bindings {
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    use crate::{
        eval_models_probe, run_action_json, run_forecast_live_field_json, run_nash_pit_duel_json,
        run_sweep_joint_json, run_sweep_pit_json,
    };

    #[pyfunction]
    #[pyo3(signature = (grid_json, action_json, n_rollouts=1000, seed=42, pert_json=None, models_json=None))]
    fn simulate_action_json(
        grid_json: &str,
        action_json: &str,
        n_rollouts: usize,
        seed: u64,
        pert_json: Option<&str>,
        models_json: Option<&str>,
    ) -> PyResult<String> {
        run_action_json(grid_json, action_json, pert_json, n_rollouts, seed, models_json)
            .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (grid_json, driver_number, candidate_laps_json, next_compound, actual_pit_lap=None, pert_json=None, n_rollouts=1000, seed=42, include_sensitivity=true, models_json=None))]
    fn sweep_pit_window_json(
        grid_json: &str,
        driver_number: u16,
        candidate_laps_json: &str,
        next_compound: &str,
        actual_pit_lap: Option<i32>,
        pert_json: Option<&str>,
        n_rollouts: usize,
        seed: u64,
        include_sensitivity: bool,
        models_json: Option<&str>,
    ) -> PyResult<String> {
        run_sweep_pit_json(
            grid_json,
            driver_number,
            candidate_laps_json,
            next_compound,
            actual_pit_lap,
            pert_json,
            n_rollouts,
            seed,
            include_sensitivity,
            models_json,
        )
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (grid_json, driver_number, stop1_laps_json, stop1_compounds_json, stop2_laps_json=None, stop2_compounds_json=None, pert_json=None, n_rollouts=300, seed=42, top_k=8, models_json=None))]
    fn sweep_joint_strategies_json(
        grid_json: &str,
        driver_number: u16,
        stop1_laps_json: &str,
        stop1_compounds_json: &str,
        stop2_laps_json: Option<&str>,
        stop2_compounds_json: Option<&str>,
        pert_json: Option<&str>,
        n_rollouts: usize,
        seed: u64,
        top_k: usize,
        models_json: Option<&str>,
    ) -> PyResult<String> {
        run_sweep_joint_json(
            grid_json,
            driver_number,
            stop1_laps_json,
            stop1_compounds_json,
            stop2_laps_json,
            stop2_compounds_json,
            pert_json,
            n_rollouts,
            seed,
            top_k,
            models_json,
        )
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn eval_models_probe_json(
        models_json: &str,
        x_pit_json: &str,
        x_cm_json: &str,
        x_ov_json: &str,
        x_sc_json: &str,
    ) -> PyResult<String> {
        eval_models_probe(models_json, x_pit_json, x_cm_json, x_ov_json, x_sc_json)
            .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (grid_json, ego_driver_number, rival_driver_number, candidate_laps_json, next_compound, pert_json=None, n_rollouts=200, seed=42, models_json=None))]
    fn solve_nash_pit_duel_json(
        grid_json: &str,
        ego_driver_number: u16,
        rival_driver_number: u16,
        candidate_laps_json: &str,
        next_compound: &str,
        pert_json: Option<&str>,
        n_rollouts: usize,
        seed: u64,
        models_json: Option<&str>,
    ) -> PyResult<String> {
        run_nash_pit_duel_json(
            grid_json,
            ego_driver_number,
            rival_driver_number,
            candidate_laps_json,
            next_compound,
            pert_json,
            n_rollouts,
            seed,
            models_json,
        )
        .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (grid_json, pert_json=None, n_rollouts=400, seed=42, models_json=None))]
    fn forecast_live_field_json(
        grid_json: &str,
        pert_json: Option<&str>,
        n_rollouts: usize,
        seed: u64,
        models_json: Option<&str>,
    ) -> PyResult<String> {
        run_forecast_live_field_json(grid_json, pert_json, n_rollouts, seed, models_json)
            .map_err(PyValueError::new_err)
    }

    #[pymodule]
    fn f1_core_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(simulate_action_json, m)?)?;
        m.add_function(wrap_pyfunction!(sweep_pit_window_json, m)?)?;
        m.add_function(wrap_pyfunction!(sweep_joint_strategies_json, m)?)?;
        m.add_function(wrap_pyfunction!(solve_nash_pit_duel_json, m)?)?;
        m.add_function(wrap_pyfunction!(forecast_live_field_json, m)?)?;
        m.add_function(wrap_pyfunction!(eval_models_probe_json, m)?)?;
        Ok(())
    }
}

#[cfg(feature = "wasm")]
mod wasm_bindings {
    use wasm_bindgen::prelude::*;

    use crate::{
        run_action_json, run_forecast_live_field_json, run_nash_pit_duel_json,
        run_sweep_joint_json, run_sweep_pit_json,
    };

    #[wasm_bindgen]
    pub fn simulate_action_json(
        grid_json: &str,
        action_json: &str,
        pert_json: Option<String>,
        n_rollouts: usize,
        seed: u32,
        models_json: Option<String>,
    ) -> Result<String, JsValue> {
        run_action_json(
            grid_json,
            action_json,
            pert_json.as_deref(),
            n_rollouts,
            u64::from(seed),
            models_json.as_deref(),
        )
        .map_err(|e| JsValue::from_str(&e))
    }

    #[wasm_bindgen]
    pub fn sweep_pit_window_json(
        grid_json: &str,
        driver_number: u16,
        candidate_laps_json: &str,
        next_compound: &str,
        actual_pit_lap: Option<i32>,
        pert_json: Option<String>,
        n_rollouts: usize,
        seed: u32,
        include_sensitivity: bool,
        models_json: Option<String>,
    ) -> Result<String, JsValue> {
        run_sweep_pit_json(
            grid_json,
            driver_number,
            candidate_laps_json,
            next_compound,
            actual_pit_lap,
            pert_json.as_deref(),
            n_rollouts,
            u64::from(seed),
            include_sensitivity,
            models_json.as_deref(),
        )
        .map_err(|e| JsValue::from_str(&e))
    }

    #[wasm_bindgen]
    pub fn sweep_joint_strategies_json(
        grid_json: &str,
        driver_number: u16,
        stop1_laps_json: &str,
        stop1_compounds_json: &str,
        stop2_laps_json: Option<String>,
        stop2_compounds_json: Option<String>,
        pert_json: Option<String>,
        n_rollouts: usize,
        seed: u32,
        top_k: usize,
        models_json: Option<String>,
    ) -> Result<String, JsValue> {
        run_sweep_joint_json(
            grid_json,
            driver_number,
            stop1_laps_json,
            stop1_compounds_json,
            stop2_laps_json.as_deref(),
            stop2_compounds_json.as_deref(),
            pert_json.as_deref(),
            n_rollouts,
            u64::from(seed),
            top_k,
            models_json.as_deref(),
        )
        .map_err(|e| JsValue::from_str(&e))
    }

    #[wasm_bindgen]
    pub fn solve_nash_pit_duel_json(
        grid_json: &str,
        ego_driver_number: u16,
        rival_driver_number: u16,
        candidate_laps_json: &str,
        next_compound: &str,
        pert_json: Option<String>,
        n_rollouts: usize,
        seed: u32,
        models_json: Option<String>,
    ) -> Result<String, JsValue> {
        run_nash_pit_duel_json(
            grid_json,
            ego_driver_number,
            rival_driver_number,
            candidate_laps_json,
            next_compound,
            pert_json.as_deref(),
            n_rollouts,
            u64::from(seed),
            models_json.as_deref(),
        )
        .map_err(|e| JsValue::from_str(&e))
    }

    #[wasm_bindgen]
    pub fn forecast_live_field_json(
        grid_json: &str,
        pert_json: Option<String>,
        n_rollouts: usize,
        seed: u32,
        models_json: Option<String>,
    ) -> Result<String, JsValue> {
        run_forecast_live_field_json(
            grid_json,
            pert_json.as_deref(),
            n_rollouts,
            u64::from(seed),
            models_json.as_deref(),
        )
        .map_err(|e| JsValue::from_str(&e))
    }
}
