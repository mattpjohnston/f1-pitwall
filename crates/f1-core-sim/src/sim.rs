use std::collections::{BTreeMap, BTreeSet};

use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};

use crate::models::{SimCalibrationParams, SimSerializedModels, shift_binary_prob};
use crate::types::{
    JointStrategyOption, LiveDriverForecast, LiveRaceFieldForecast, NashDuelCell,
    NashPitDuelResult, PitWindowRegretCurve, SensitivityEntry, SimInitialGrid, SimPerturbation,
    SimRolloutSummary, TargetPitAction, compound_code,
};

const FIA_POINTS: [f64; 10] = [25.0, 18.0, 15.0, 12.0, 10.0, 8.0, 6.0, 4.0, 2.0, 1.0];
const SC_PACE_ADD_S: f64 = 35.0;
const VSC_PACE_ADD_S: f64 = 24.0;
const SC_PIT_DISCOUNT: f64 = 0.58;
const MIN_BLOCKED_GAP_S: f64 = 0.35;
const DRIVE_THROUGH_PENALTY_S: f64 = 20.0;
const FIA_TWO_COMPOUND_PENALTY_S: f64 = 30.0;
const TWO_COMPOUND_FINAL_STOP_LAPS: f64 = 25.0;
const DRY_COMPOUNDS: [&str; 3] = ["SOFT", "MEDIUM", "HARD"];

#[inline]
fn viable_laps_for_code(cc: i32, circuit_viable: &[f64; 3]) -> f64 {
    match cc {
        0 => circuit_viable[0],
        1 => circuit_viable[1],
        2 => circuit_viable[2],
        _ => 26.0,
    }
}

struct FastRng {
    inner: ChaCha8Rng,
    spare_norm: Option<f64>,
}

impl FastRng {
    fn from_seed(seed: u64) -> Self {
        Self {
            inner: ChaCha8Rng::seed_from_u64(seed),
            spare_norm: None,
        }
    }

    #[inline]
    fn uniform_01(&mut self) -> f64 {
        // 53-bit uniform in [0, 1)
        let bits = self.inner.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn normal(&mut self, mean: f64, std: f64) -> f64 {
        if std <= 0.0 {
            return mean;
        }
        if let Some(z) = self.spare_norm.take() {
            return mean + std * z;
        }
        let u1 = self.uniform_01().max(1e-12);
        let u2 = self.uniform_01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare_norm = Some(r * theta.sin());
        mean + std * (r * theta.cos())
    }
}

struct CrnWorkspace {
    n_rollouts: usize,
    n_laps: usize,
    n_cars: usize,
    alpha_draws: Vec<f64>,       // (R * C)
    alpha_fresh_draws: Vec<f64>, // (R * C)
    beta_init_draws: Vec<f64>,   // (R * C)
    beta_new_draws: Vec<f64>,    // (R * C * 3)
    lap_noise: Vec<f32>,         // (R * L * C)
    pit_noise: Vec<f32>,         // (R * L * C)
    out_lap_noise: Vec<f32>,     // (R * L * C)
    u_pit: Vec<f32>,             // (R * L * C)
    u_comp: Vec<f32>,            // (R * L * C)
    u_pass: Vec<f32>,            // (R * L * C)
    u_sc: Vec<f32>,              // (R * L)
    u_sc_kind: Vec<f32>,         // (R * L)
    u_sc_dur: Vec<f32>,          // (R * L)
    u_dnf: Vec<f32>,             // (R * L * C)
    u_weather: Vec<f32>,         // (R * L)
}

impl CrnWorkspace {
    fn sample_calibrated(
        grid: &SimInitialGrid,
        n_rollouts: usize,
        n_laps: usize,
        seed: u64,
        pert: &SimPerturbation,
        cal: &SimCalibrationParams,
    ) -> Self {
        let mut rng = FastRng::from_seed(seed);
        let n_cars = grid.cars.len();
        let mut alpha_draws = vec![0.0_f64; n_rollouts * n_cars];
        let mut alpha_fresh_draws = vec![0.0_f64; n_rollouts * n_cars];
        let mut beta_init_draws = vec![0.0_f64; n_rollouts * n_cars];
        let a_scale = cal.alpha_std_scale.clamp(0.1, 5.0);
        let b_scale = cal.beta_std_scale.clamp(0.1, 5.0);

        for (c_idx, car) in grid.cars.iter().enumerate() {
            let eff_as = car.alpha_std * a_scale;
            let eff_bs = car.beta_std * b_scale;
            let var_a = (eff_as * eff_as).max(1e-6);
            let var_b = (eff_bs * eff_bs).max(1e-6);
            let max_cov = 0.95 * (var_a * var_b).sqrt();
            let cov_ab = (car.alpha_beta_cov * a_scale * b_scale).clamp(-max_cov, max_cov);

            // Cholesky 2x2: [[l00, 0], [l10, l11]]
            let l00 = var_a.sqrt();
            let l10 = cov_ab / l00;
            let l11 = (var_b - l10 * l10).max(1e-8).sqrt();

            let age0 = car.tyre_age as f64;
            let comp_c = compound_code(&car.compound);
            let is_dry = comp_c < 3;
            let comp_off = grid
                .compound_offset_vs_medium
                .get(&car.compound)
                .copied()
                .unwrap_or(match comp_c {
                    0 => -0.35,
                    2 => 0.35,
                    _ => 0.0,
                });
            let pooled_init = grid
                .pooled_compound_slope_mean
                .get(&car.compound)
                .copied()
                .unwrap_or(0.06);
            let fresh_mean = match car.latent_pace_s {
                Some(lp) if lp > 40.0 => lp + comp_off,
                _ if is_dry => (car.alpha_mean + car.beta_mean * age0) - pooled_init * age0,
                _ => car.alpha_mean,
            };
            let pace_now_var = var_a + age0 * age0 * var_b + 2.0 * age0 * cov_ab;
            let fresh_sd = pace_now_var.max(1e-4).sqrt().min(0.12);

            let corr = 0.7_f64;
            let ortho_sd = (1.0 - corr * corr).sqrt() * fresh_sd;
            for r in 0..n_rollouts {
                let z0 = rng.normal(0.0, 1.0);
                let z1 = rng.normal(0.0, 1.0);
                let z_fresh = rng.normal(0.0, 1.0);
                let a = car.alpha_mean + l00 * z0;
                let b = (car.beta_mean + l10 * z0 + l11 * z1).clamp(-0.15, 0.35);
                let stint1_resid = (a - car.alpha_mean) + (b - car.beta_mean) * age0;
                let idx = r * n_cars + c_idx;
                alpha_draws[idx] = a;
                beta_init_draws[idx] = b;
                alpha_fresh_draws[idx] = if is_dry || car.latent_pace_s.is_some_and(|lp| lp > 40.0) {
                    fresh_mean + corr * stint1_resid + ortho_sd * z_fresh
                } else {
                    a
                };
            }
        }

        let mut beta_new_draws = vec![0.0_f64; n_rollouts * n_cars * 3];
        let between_car_sd: f64 = 0.012;
        for (comp_idx, comp) in DRY_COMPOUNDS.iter().enumerate() {
            let sm = grid
                .pooled_compound_slope_mean
                .get(*comp)
                .copied()
                .unwrap_or(0.06);
            let total_sd = grid
                .pooled_compound_slope_std
                .get(*comp)
                .copied()
                .unwrap_or(0.03);
            let total_var = total_sd * total_sd;
            let car_var = (between_car_sd * between_car_sd).min(0.35 * total_var);
            let shared_sd = (total_var - car_var).max(1e-6).sqrt();
            let car_sd = car_var.max(1e-6).sqrt();

            for r in 0..n_rollouts {
                let shared = rng.normal(sm, shared_sd);
                for c in 0..n_cars {
                    let resid = rng.normal(0.0, car_sd);
                    let idx = (r * n_cars + c) * 3 + comp_idx;
                    beta_new_draws[idx] = (shared + resid).clamp(-0.05, 0.35);
                }
            }
        }

        let lap_sd = grid.obs_std_s * cal.lap_noise_scale.clamp(0.1, 5.0);
        let pit_sd = grid.pit_stop_std_s * pert.stop_std_multiplier;
        let out_sd = grid.out_lap_penalty_std_s * pert.stop_std_multiplier;
        let total_rlc = n_rollouts * n_laps * n_cars;
        let total_rl = n_rollouts * n_laps;

        let mut lap_noise = Vec::with_capacity(total_rlc);
        let mut pit_noise = Vec::with_capacity(total_rlc);
        let mut out_lap_noise = Vec::with_capacity(total_rlc);
        let mut u_pit = Vec::with_capacity(total_rlc);
        let mut u_comp = Vec::with_capacity(total_rlc);
        let mut u_pass = Vec::with_capacity(total_rlc);
        for _ in 0..total_rlc {
            lap_noise.push(rng.normal(0.0, lap_sd) as f32);
            pit_noise.push(rng.normal(0.0, pit_sd) as f32);
            out_lap_noise.push(rng.normal(0.0, out_sd) as f32);
            u_pit.push(rng.uniform_01() as f32);
            u_comp.push(rng.uniform_01() as f32);
            u_pass.push(rng.uniform_01() as f32);
        }

        let mut u_sc = Vec::with_capacity(total_rl);
        let mut u_sc_kind = Vec::with_capacity(total_rl);
        let mut u_sc_dur = Vec::with_capacity(total_rl);
        for _ in 0..total_rl {
            u_sc.push(rng.uniform_01() as f32);
            u_sc_kind.push(rng.uniform_01() as f32);
            u_sc_dur.push(rng.uniform_01() as f32);
        }
        let mut u_dnf = Vec::with_capacity(total_rlc);
        for _ in 0..total_rlc {
            u_dnf.push(rng.uniform_01() as f32);
        }
        let mut u_weather = Vec::with_capacity(total_rl);
        for _ in 0..total_rl {
            u_weather.push(rng.uniform_01() as f32);
        }

        Self {
            n_rollouts,
            n_laps,
            n_cars,
            alpha_draws,
            alpha_fresh_draws,
            beta_init_draws,
            beta_new_draws,
            lap_noise,
            pit_noise,
            out_lap_noise,
            u_pit,
            u_comp,
            u_pass,
            u_sc,
            u_sc_kind,
            u_sc_dur,
            u_dnf,
            u_weather,
        }
    }
}

struct RolloutMetrics {
    target_positions: Vec<usize>,
    rival_positions: Vec<usize>,
    target_gap_winner_s: Vec<f64>,
    target_traffic_delay_s: Vec<f64>,
    target_sc_pit_discount: Vec<bool>,
    rival_cover_rate: Vec<bool>,
    all_car_positions: Vec<usize>,
    all_car_gaps_s: Vec<f64>,
    all_car_stops_added: Vec<u16>,
    rollout_had_sc: Vec<bool>,
}

fn points_for_rank(pos: usize) -> f64 {
    if pos >= 1 && pos <= FIA_POINTS.len() {
        FIA_POINTS[pos - 1]
    } else {
        0.0
    }
}

fn percentile_sorted(sorted_vals: &[f64], p: f64) -> f64 {
    if sorted_vals.is_empty() {
        return 1.0;
    }
    let idx_f = (p / 100.0) * ((sorted_vals.len() - 1) as f64);
    let lo = idx_f.floor() as usize;
    let hi = idx_f.ceil() as usize;
    let frac = idx_f - (lo as f64);
    sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac
}

#[inline]
fn fallback_overtake(
    gap_start: f64,
    pace_delta: f64,
    tyre_age_delta: f64,
    circuit_rate: f64,
    in_drs_train: f64,
) -> (f64, f64) {
    let r = circuit_rate.max(1e-3).min(1.0 - 1e-3);
    let base_logit = (r / (1.0 - r)).ln();
    let z = (base_logit
        - 1.3 * (gap_start - 0.8)
        + 1.6 * pace_delta
        + 0.04 * tyre_age_delta
        - 0.65 * in_drs_train)
        .clamp(-20.0, 20.0);
    let p_pass = 1.0 / (1.0 + (-z).exp());
    let delay = (0.25 + 0.45 * pace_delta.max(0.0)).clamp(0.05, 1.8);
    (p_pass, delay)
}

#[inline]
fn fallback_rival_pit_prob(
    tyre_age: f64,
    comp_code: i32,
    used_two: bool,
    laps_rem: f64,
    is_neut: bool,
) -> f64 {
    let age_center = match comp_code {
        0 => 16.0,
        1 => 23.0,
        _ => 32.0,
    };
    let need_two = if !used_two && laps_rem <= 20.0 {
        1.1
    } else {
        0.0
    };
    let sc_boost = if is_neut && tyre_age >= 8.0 { 0.8 } else { 0.0 };
    let z = (-4.2 + 0.16 * (tyre_age - age_center) + need_two + sc_boost).clamp(-20.0, 20.0);
    1.0 / (1.0 + (-z).exp())
}

fn run_coupled_rollouts_raw(
    grid: &SimInitialGrid,
    crn: &CrnWorkspace,
    models: Option<&SimSerializedModels>,
    target_idx: usize,
    stop1_lap: Option<i32>,
    stop1_comp_code: Option<i32>,
    stop2: Option<(i32, i32)>,
    rival_override: Option<(usize, Option<i32>, Option<i32>)>,
    allow_subsequent_stops: bool,
    horizon_end_lap: i32,
    pert: &SimPerturbation,
    free_all_cars: bool,
    collect_all_cars: bool,
) -> RolloutMetrics {
    let n_rollouts = crn.n_rollouts;
    let n_cars = crn.n_cars;
    let n_laps = (horizon_end_lap - grid.decision_lap) as usize;

    let comp_off_arr = [
        grid.compound_offset_vs_medium
            .get("SOFT")
            .copied()
            .unwrap_or(-0.35),
        grid.compound_offset_vs_medium
            .get("MEDIUM")
            .copied()
            .unwrap_or(0.0),
        grid.compound_offset_vs_medium
            .get("HARD")
            .copied()
            .unwrap_or(0.35),
        0.0,
        0.0,
    ];
    let mut comp_off_shifted = comp_off_arr;
    for v in &mut comp_off_shifted[..3] {
        *v += pert.compound_offset_shift_s;
    }

    let forced_pit_lap = stop1_lap.unwrap_or(-1);
    let forced_next_comp = stop1_comp_code.unwrap_or(-1);
    let (s2_lap, s2_code) = stop2.unwrap_or((-1, -1));
    let (rival_idx_opt, rival_pit_lap, rival_next_comp) = match rival_override {
        Some((r_idx, r_lap, r_comp)) => (Some(r_idx), r_lap.unwrap_or(-1), r_comp.unwrap_or(-1)),
        None => (None, -1, -1),
    };

    let init_cum: Vec<f64> = grid.cars.iter().map(|c| c.cum_time_s).collect();
    let init_comp: Vec<i32> = grid.cars.iter().map(|c| compound_code(&c.compound)).collect();
    let init_comp_off_base: Vec<f64> = grid
        .cars
        .iter()
        .map(|c| comp_off_arr[compound_code(&c.compound).clamp(0, 4) as usize])
        .collect();
    let init_age_arr: Vec<f64> = grid.cars.iter().map(|c| c.tyre_age as f64).collect();
    let init_stint_arr: Vec<f64> = grid.cars.iter().map(|c| c.stint_number as f64).collect();
    let init_st_speed: Vec<f64> = grid.cars.iter().map(|c| c.st_speed_kph).collect();
    let mut team_id_map: BTreeMap<&str, usize> = BTreeMap::new();
    let mut init_team_id = Vec::with_capacity(n_cars);
    for c in &grid.cars {
        let next_id = team_id_map.len();
        let tid = *team_id_map.entry(c.team_name.as_str()).or_insert(next_id);
        init_team_id.push(tid);
    }
    let init_start_comp: Vec<i32> = grid
        .cars
        .iter()
        .map(|c| compound_code(&c.start_compound))
        .collect();
    let init_pace_drop: Vec<f64> = grid.cars.iter().map(|c| c.pace_drop_last_3).collect();
    let init_stuck: Vec<f64> = grid
        .cars
        .iter()
        .map(|c| c.stuck_in_traffic_laps as f64)
        .collect();
    let init_last_pit: Vec<i32> = grid.cars.iter().map(|c| c.last_pit_lap).collect();
    let init_has_pitted: Vec<bool> = grid.cars.iter().map(|c| c.stint_number > 1).collect();
    let init_dnf_rate: Vec<f64> = grid.cars.iter().map(|c| c.dnf_rate_per_lap).collect();
    let init_rem_soft: Vec<i32> = grid.cars.iter().map(|c| c.rem_new_soft).collect();
    let init_rem_med: Vec<i32> = grid.cars.iter().map(|c| c.rem_new_medium).collect();
    let init_rem_hard: Vec<i32> = grid.cars.iter().map(|c| c.rem_new_hard).collect();
    let cal = models.map(|m| m.sim_cal.clone()).unwrap_or_default();
    let p_sc_given_dnf = models.map_or(0.35, |m| m.p_sc_given_dnf);
    let heavy_rain_init = grid.rainfall > 0
        && (init_comp.iter().any(|&c| c >= 3)
            || (n_cars > 0
                && grid.cars.iter().filter(|c| c.used_wet_ever).count() * 3 >= n_cars));

    let mut init_ord0: Vec<usize> = (0..n_cars).collect();
    init_ord0.sort_unstable_by(|&a, &b| {
        init_cum[a]
            .partial_cmp(&init_cum[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut init_sorted0 = vec![0.0_f64; n_cars];
    let mut init_gap0 = vec![30.0_f64; n_cars];
    for p in 0..n_cars {
        init_sorted0[p] = init_cum[init_ord0[p]];
        if p > 0 {
            init_gap0[init_ord0[p]] = (init_sorted0[p] - init_sorted0[p - 1]).clamp(0.0, 30.0);
        }
    }

    let init_used_soft: Vec<bool> = grid.cars.iter().map(|c| c.used_soft).collect();
    let init_used_med: Vec<bool> = grid.cars.iter().map(|c| c.used_medium).collect();
    let init_used_hard: Vec<bool> = grid.cars.iter().map(|c| c.used_hard).collect();
    let init_used_wet: Vec<bool> = grid
        .cars
        .iter()
        .map(|c| c.used_wet_ever || compound_code(&c.compound) >= 3)
        .collect();
    let init_unserved_pen: Vec<f64> = grid.cars.iter().map(|c| c.unserved_penalty_s).collect();
    let init_unserved_dt: Vec<bool> = grid
        .cars
        .iter()
        .map(|c| c.has_unserved_drive_through)
        .collect();

    let mut target_positions = Vec::with_capacity(n_rollouts);
    let mut rival_positions = Vec::with_capacity(if rival_idx_opt.is_some() {
        n_rollouts
    } else {
        0
    });
    let mut target_gap_winner_s = Vec::with_capacity(n_rollouts);
    let mut target_traffic_delay_s = Vec::with_capacity(n_rollouts);
    let mut target_sc_pit_discount = Vec::with_capacity(n_rollouts);
    let mut rival_cover_rate = Vec::with_capacity(n_rollouts);
    let mut all_car_positions = Vec::with_capacity(if collect_all_cars {
        n_rollouts * n_cars
    } else {
        0
    });
    let mut all_car_gaps_s = Vec::with_capacity(if collect_all_cars {
        n_rollouts * n_cars
    } else {
        0
    });
    let mut all_car_stops_added = Vec::with_capacity(if collect_all_cars {
        n_rollouts * n_cars
    } else {
        0
    });
    let mut rollout_had_sc = Vec::with_capacity(if collect_all_cars { n_rollouts } else { 0 });
    let mut stops_added_roll = vec![0_u16; n_cars];
    let mut final_order: Vec<usize> = (0..n_cars).collect();
    let mut final_ranks = vec![0_usize; n_cars];

    // Scratch buffers reused per rollout for cache locality and zero inner-loop heap allocations.
    let mut cum_time = vec![0.0_f64; n_cars];
    let mut comp_code = vec![0_i32; n_cars];
    let mut init_comp_off = vec![0.0_f64; n_cars];
    let mut tyre_age = vec![0.0_f64; n_cars];
    let mut eff_age = vec![0.0_f64; n_cars];
    let mut stint_num = vec![0.0_f64; n_cars];
    let mut stint_lap = vec![1.0_f64; n_cars];
    let mut used_soft = vec![false; n_cars];
    let mut used_med = vec![false; n_cars];
    let mut used_hard = vec![false; n_cars];
    let mut used_wet = vec![false; n_cars];
    let mut last_pit = vec![-99_i32; n_cars];
    let mut has_pitted_ever = vec![false; n_cars];
    let mut stuck_cnt = vec![0.0_f64; n_cars];
    let mut pace_drop_roll = vec![0.0_f64; n_cars];
    let mut prev_gap_ahead = vec![30.0_f64; n_cars];
    let mut prev_order: Vec<usize> = (0..n_cars).collect();
    let mut prev_sorted_t = vec![0.0_f64; n_cars];
    let mut gap_ahead = vec![30.0_f64; n_cars];
    let mut gap_behind = vec![15.0_f64; n_cars];
    let mut inv_order = vec![0_usize; n_cars];
    let mut unserved_pen = vec![0.0_f64; n_cars];
    let mut unserved_dt = vec![false; n_cars];
    let mut alpha_fresh = vec![0.0_f64; n_cars];
    let mut alpha_curr = vec![0.0_f64; n_cars];
    let mut beta_curr = vec![0.0_f64; n_cars];
    let mut just_pitted_prev = vec![false; n_cars];
    let mut pits_this_lap = vec![false; n_cars];
    let mut serve_dt_now = vec![false; n_cars];
    let mut clean_lap = vec![0.0_f64; n_cars];
    let mut lap_dur = vec![0.0_f64; n_cars];
    let mut cand_finish = vec![0.0_f64; n_cars];
    let mut pre_fin = vec![0.0_f64; n_cars];
    let mut order: Vec<usize> = (0..n_cars).collect();
    let mut is_dnf = vec![false; n_cars];
    let mut rem_soft = vec![0_i32; n_cars];
    let mut rem_med = vec![0_i32; n_cars];
    let mut rem_hard = vec![0_i32; n_cars];

    for r in 0..n_rollouts {
        let base_rc = r * n_cars;
        cum_time.copy_from_slice(&init_cum);
        is_dnf.fill(false);
        rem_soft.copy_from_slice(&init_rem_soft);
        rem_med.copy_from_slice(&init_rem_med);
        rem_hard.copy_from_slice(&init_rem_hard);
        comp_code.copy_from_slice(&init_comp);
        init_comp_off.copy_from_slice(&init_comp_off_base);
        tyre_age.copy_from_slice(&init_age_arr);
        stint_num.copy_from_slice(&init_stint_arr);
        for c_i in 0..n_cars {
            stint_lap[c_i] = (init_age_arr[c_i] + 1.0).max(1.0);
        }
        used_soft.copy_from_slice(&init_used_soft);
        used_med.copy_from_slice(&init_used_med);
        used_hard.copy_from_slice(&init_used_hard);
        used_wet.copy_from_slice(&init_used_wet);
        last_pit.copy_from_slice(&init_last_pit);
        has_pitted_ever.copy_from_slice(&init_has_pitted);
        stuck_cnt.copy_from_slice(&init_stuck);
        pace_drop_roll.copy_from_slice(&init_pace_drop);
        prev_gap_ahead.copy_from_slice(&init_gap0);
        prev_order.copy_from_slice(&init_ord0);
        prev_sorted_t.copy_from_slice(&init_sorted0);
        unserved_pen.copy_from_slice(&init_unserved_pen);
        unserved_dt.copy_from_slice(&init_unserved_dt);

        alpha_fresh.copy_from_slice(&crn.alpha_fresh_draws[base_rc..base_rc + n_cars]);
        alpha_curr.copy_from_slice(&crn.alpha_draws[base_rc..base_rc + n_cars]);
        beta_curr.copy_from_slice(&crn.beta_init_draws[base_rc..base_rc + n_cars]);
        just_pitted_prev.fill(false);

        let prior_w = 4.0_f64;
        let mut hard_pit_cnt = prior_w * grid.field_hard_pit_share;
        let mut med_pit_cnt = prior_w * grid.field_medium_pit_share;
        let mut tot_dry_pit_cnt = prior_w;

        let mut neut_rem: i32 = if grid.is_neutralized_now { 2 } else { 0 };
        let mut neut_kind: i32 = if grid.is_neutralized_now { 2 } else { 0 };
        let mut wet_state: i32 = if grid.wetness_state > 0 {
            grid.wetness_state.clamp(0, 2)
        } else if grid.rainfall > 0 && heavy_rain_init {
            2
        } else if grid.rainfall > 0 || heavy_rain_init {
            1
        } else {
            0
        };
        let mut prev_sc_cnt: i32 = grid.prev_sc_count;
        let mut last_sc_lap: Option<i32> = if grid.prev_sc_count > 0 {
            grid.laps_since_sc.map(|d| grid.decision_lap - d)
        } else {
            None
        };
        let mut r_traffic_delay = 0.0_f64;
        let mut r_sc_disc = false;
        let mut r_covered = false;
        let mut r_had_sc = false;
        stops_added_roll.fill(0);

        for step in 0..n_laps {
            let ln = grid.decision_lap + 1 + (step as i32);
            let lap_frac = ((ln as f64) / (grid.total_laps.max(1) as f64)).clamp(0.0, 1.0);
            let laps_rem = ((grid.total_laps - ln).max(0)) as f64;
            let step_rl = r * crn.n_laps + step;
            let step_rlc = step_rl * n_cars;

            // 0. 3-state Markov wetness transition (0=DRY, 1=DAMP_CROSSOVER, 2=WET).
            let u_w = crn.u_weather[step_rl] as f64;
            if wet_state == 0 {
                if grid.rain_transition_prob > 0.0 && u_w < grid.rain_transition_prob {
                    wet_state = if u_w < 0.35 * grid.rain_transition_prob { 2 } else { 1 };
                }
            } else {
                let row = &grid.wet_trans_matrix[wet_state.clamp(0, 2) as usize];
                let p0 = row[0].clamp(0.0, 1.0);
                let p1 = row[1].clamp(0.0, 1.0);
                if u_w < p0 {
                    wet_state = 0;
                } else if u_w < p0 + p1 {
                    wet_state = 1;
                } else {
                    wet_state = 2;
                }
            }
            let rainfall_now: i32 = if wet_state == 2 { 1 } else { 0 };
            let active_wet_weather: bool = wet_state == 2;

            // 2a. Lap-start ordering, gaps, and pack tightness (used by SC-HAWKES v2).
            for (idx, item) in order.iter_mut().enumerate() {
                *item = idx;
            }
            order.sort_unstable_by(|&a, &b| {
                cum_time[a]
                    .partial_cmp(&cum_time[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut tight_pairs = 0usize;
            let mut active_pairs = 0usize;
            for (pos, &c_i) in order.iter().enumerate() {
                inv_order[c_i] = pos;
                gap_ahead[c_i] = if pos > 0 {
                    (cum_time[c_i] - cum_time[order[pos - 1]]).clamp(0.0, 30.0)
                } else {
                    30.0
                };
                if pos > 0 && !is_dnf[c_i] && !is_dnf[order[pos - 1]] {
                    active_pairs += 1;
                    if gap_ahead[c_i] <= 1.5 {
                        tight_pairs += 1;
                    }
                }
                gap_behind[c_i] = if pos + 1 < n_cars {
                    (cum_time[order[pos + 1]] - cum_time[c_i]).clamp(0.0, 15.0)
                } else {
                    15.0
                };
            }
            let pack_tightness = if active_pairs > 0 {
                (tight_pairs as f64) / (active_pairs as f64)
            } else {
                0.35
            };

            // 0b. Causal per-lap DNF attrition.
            let mut any_dnf_this_lap = false;
            if cal.dnf_rate_scale > 0.0 {
                for c_i in 0..n_cars {
                    if is_dnf[c_i] || init_dnf_rate[c_i] <= 0.0 {
                        continue;
                    }
                    let mult = if rainfall_now > 0 { 1.35 } else { 1.0 };
                    let p_dnf = (init_dnf_rate[c_i] * cal.dnf_rate_scale * mult).clamp(0.0, 0.08);
                    if (crn.u_dnf[step_rlc + c_i] as f64) < p_dnf {
                        is_dnf[c_i] = true;
                        cum_time[c_i] += 10000.0 + laps_rem * 100.0;
                        any_dnf_this_lap = true;
                    }
                }
            }

            // 1. Neutralization hazard (DNF-coupled + NeuralHawkes / SC-HAWKES v2 / SCB1).
            if neut_rem == 0 && pert.sc_hazard_multiplier > 0.0 {
                let sc_base = if let Some(hawkes) = models.and_then(|m| m.sc_hawkes.as_ref()) {
                    let laps_since = last_sc_lap.map(|l| (ln - l).max(1));
                    let h_now = hawkes.predict_per_lap_hazard(
                        ln,
                        grid.total_laps,
                        grid.circuit_sc_rate,
                        rainfall_now,
                        prev_sc_cnt,
                        laps_since,
                        pack_tightness,
                    );
                    if let Some(&nh) = grid.neural_sc_lap_hazards.get(step) {
                        if nh > 0.0 {
                            let init_since = if grid.prev_sc_count > 0 {
                                grid.laps_since_sc.map(|d| (d + (step as i32) + 1).max(1))
                            } else {
                                None
                            };
                            let h_init = hawkes.predict_per_lap_hazard(
                                ln,
                                grid.total_laps,
                                grid.circuit_sc_rate,
                                grid.rainfall,
                                grid.prev_sc_count,
                                init_since,
                                0.35,
                            );
                            (nh * (h_now / h_init.max(1e-4))).clamp(0.001, 0.65)
                        } else {
                            h_now
                        }
                    } else {
                        h_now
                    }
                } else if let Some(&nh) = grid.neural_sc_lap_hazards.get(step) {
                    if nh > 0.0 {
                        nh.clamp(0.001, 0.65)
                    } else {
                        grid.sc_base_per_lap
                    }
                } else if let Some(scb1) = models.and_then(|m| m.scb1.as_ref()) {
                    let is_open = if ln <= 3 { 1.0 } else { 0.0 };
                    scb1.predict_per_lap_hazard(grid.circuit_sc_rate, is_open, rainfall_now as f64)
                } else {
                    grid.sc_base_per_lap
                };
                let mut p_sc = sc_base * pert.sc_hazard_multiplier;
                if any_dnf_this_lap {
                    p_sc = p_sc.max(p_sc_given_dnf * pert.sc_hazard_multiplier);
                }
                if (crn.u_sc[step_rl] as f64) < p_sc.clamp(0.0, 0.75) {
                    let ud = crn.u_sc_dur[step_rl];
                    neut_rem = if ud < 0.5 {
                        2
                    } else if ud < 0.85 {
                        3
                    } else {
                        4
                    };
                    neut_kind = if crn.u_sc_kind[step_rl] < 0.55 { 2 } else { 1 };
                    prev_sc_cnt += 1;
                    last_sc_lap = Some(ln + neut_rem - 1);
                }
            }
            let is_neut = neut_rem > 0;
            let is_sc = is_neut && neut_kind == 2;
            if is_neut {
                r_had_sc = true;
            }

            // 3. Pit stops for target + optional controlled rival + stochastic midfield.
            pits_this_lap.fill(false);
            if forced_pit_lap == ln || s2_lap == ln {
                pits_this_lap[target_idx] = true;
            }
            if let Some(r_idx) = rival_idx_opt {
                if rival_pit_lap == ln {
                    pits_this_lap[r_idx] = true;
                }
            }
            for c_i in 0..n_cars {
                serve_dt_now[c_i] = unserved_dt[c_i] && step >= 1 && !pits_this_lap[c_i];
            }

            if laps_rem >= 2.0 {
                let target_locked = if free_all_cars {
                    false
                } else if allow_subsequent_stops {
                    (forced_pit_lap < 0 || ln <= forced_pit_lap + 5)
                        || (s2_lap > 0 && ln <= s2_lap + 5)
                } else {
                    true
                };
                let rival_locked = if free_all_cars {
                    false
                } else if allow_subsequent_stops {
                    rival_pit_lap < 0 || ln <= rival_pit_lap + 5
                } else {
                    true
                };
                for c_i in 0..n_cars {
                    if is_dnf[c_i] {
                        continue;
                    }
                    if c_i == target_idx && target_locked {
                        continue;
                    }
                    if rival_idx_opt == Some(c_i) && rival_locked {
                        continue;
                    }
                    if just_pitted_prev[c_i] || stint_num[c_i] > 3.5 || serve_dt_now[c_i] {
                        continue;
                    }
                    let weather_switch = (active_wet_weather && comp_code[c_i] <= 2)
                        || (!active_wet_weather && comp_code[c_i] >= 3);
                    let min_age_ok = if weather_switch {
                        tyre_age[c_i] >= 1.0
                    } else if is_neut {
                        tyre_age[c_i] >= 5.0
                    } else {
                        tyre_age[c_i] >= 9.0
                    };
                    if !min_age_ok {
                        continue;
                    }
                    let used_two =
                        (used_soft[c_i] as i32 + used_med[c_i] as i32 + used_hard[c_i] as i32) >= 2;
                    if laps_rem <= 4.0 && used_two && !is_neut && !weather_switch {
                        continue;
                    }
                    let mut base_p_pit = if models.is_some_and(|m| m.has_pit_model()) {
                        let m_ref = models.expect("checked is_some_and");
                            let cc = comp_code[c_i];
                            let pos_s = inv_order[c_i];
                            let rival_ahead_pitted = if pos_s > 0
                                && (ln - last_pit[order[pos_s - 1]]) <= 1
                            {
                                1.0
                            } else {
                                0.0
                            };
                            let mut rival_behind_pitted = 0.0_f64;
                            if let Some(p_i) = prev_order.iter().position(|&c| c == c_i) {
                                let my_t_prev = prev_sorted_t[p_i];
                                for q_i in (p_i + 1)..n_cars {
                                    if prev_sorted_t[q_i] - my_t_prev > 4.5 {
                                        break;
                                    }
                                    if (ln - last_pit[prev_order[q_i]]) <= 1 {
                                        rival_behind_pitted = 1.0;
                                        break;
                                    }
                                }
                            }
                            let mut teammate_pitted = 0.0_f64;
                            let tid = init_team_id[c_i];
                            for o_c in 0..n_cars {
                                if o_c != c_i
                                    && init_team_id[o_c] == tid
                                    && (ln - last_pit[o_c]) <= 1
                                {
                                    teammate_pitted = 1.0;
                                    break;
                                }
                            }
                            let sc_k = init_start_comp[c_i];
                            let mut same_tot = 0_usize;
                            let mut same_pit = 0_usize;
                            let my_t_now = cum_time[c_i];
                            let mut rj_cars = 0_usize;
                            let mut min_pack_dist = 20.0_f64;
                            for o_c in 0..n_cars {
                                if o_c == c_i || is_dnf[o_c] {
                                    continue;
                                }
                                if init_start_comp[o_c] == sc_k {
                                    same_tot += 1;
                                    if has_pitted_ever[o_c] {
                                        same_pit += 1;
                                    }
                                }
                                let g_rj = cum_time[o_c] - my_t_now;
                                if g_rj >= (grid.pit_lane_loss_s - 3.0)
                                    && g_rj <= (grid.pit_lane_loss_s + 2.5)
                                {
                                    rj_cars += 1;
                                }
                                min_pack_dist =
                                    min_pack_dist.min((g_rj - grid.pit_lane_loss_s).abs());
                            }
                            let field_same_comp = if same_tot > 0 {
                                (same_pit as f64) / (same_tot as f64)
                            } else {
                                0.0
                            };
                            let stops_comp_now = (stint_num[c_i] - 1.0).max(0.0);
                            let proj_end_age = tyre_age[c_i] + laps_rem;
                            let viable_ceil = viable_laps_for_code(cc, &grid.viable_laps_dry);
                            let viable_flag = if (used_two || cc >= 3) && proj_end_age <= viable_ceil {
                                1.0
                            } else {
                                0.0
                            };
                            let over_viable = (proj_end_age - viable_ceil).max(0.0);
                            let u_threat = if (gap_behind[c_i] <= 3.0 && rival_behind_pitted > 0.5)
                                || (gap_behind[c_i] <= 2.2 && tyre_age[c_i] >= 12.0)
                            {
                                1.0
                            } else {
                                0.0
                            };
                            let feat: [f64; 31] = [
                                tyre_age[c_i],
                                stint_lap[c_i],
                                stint_num[c_i],
                                lap_frac,
                                laps_rem,
                                if cc == 0 { 1.0 } else { 0.0 },
                                if cc == 1 { 1.0 } else { 0.0 },
                                if cc == 2 { 1.0 } else { 0.0 },
                                if cc >= 3 { 1.0 } else { 0.0 },
                                if used_two { 1.0 } else { 0.0 },
                                beta_curr[c_i],
                                pace_drop_roll[c_i],
                                if is_neut { 1.0 } else { 0.0 },
                                rainfall_now as f64,
                                grid.track_temp,
                                (pos_s + 1) as f64,
                                gap_ahead[c_i],
                                gap_ahead[c_i] - prev_gap_ahead[c_i],
                                stuck_cnt[c_i],
                                gap_behind[c_i],
                                rival_ahead_pitted,
                                rival_behind_pitted,
                                teammate_pitted,
                                field_same_comp,
                                (rj_cars.min(5)) as f64,
                                stops_comp_now,
                                proj_end_age,
                                viable_flag,
                                over_viable,
                                u_threat,
                                min_pack_dist.clamp(0.0, 20.0),
                            ];
                            m_ref.predict_pit_proba(&feat).unwrap_or(0.0)
                    } else {
                        fallback_rival_pit_prob(
                            tyre_age[c_i],
                            comp_code[c_i],
                            used_two,
                            laps_rem,
                            is_neut,
                        )
                    };
                    if wet_state == 2 && comp_code[c_i] <= 2 {
                        base_p_pit = base_p_pit.max(0.65);
                    } else if wet_state == 0 && comp_code[c_i] >= 3 {
                        base_p_pit = base_p_pit.max(0.55);
                    } else if wet_state == 1 && grid.rainfall == 0 && comp_code[c_i] >= 3 {
                        base_p_pit = base_p_pit.max(0.22);
                    }
                    let p_pit = (base_p_pit * cal.pit_prob_scale * pert.rival_pit_multiplier)
                        .clamp(0.0, 1.0);
                    if (crn.u_pit[step_rlc + c_i] as f64) < p_pit {
                        pits_this_lap[c_i] = true;
                    }
                }
            }

            if forced_pit_lap > 0 && ln >= forced_pit_lap + 1 && ln <= forced_pit_lap + 2 {
                let t_target = cum_time[target_idx];
                for c_i in 0..n_cars {
                    if c_i != target_idx
                        && pits_this_lap[c_i]
                        && (cum_time[c_i] - t_target).abs() <= 6.0
                    {
                        r_covered = true;
                        break;
                    }
                }
            }

            // 4. Clean-air lap times.
            let fuel_term = grid.fuel_burn_s_per_lap * (ln as f64);
            let neut_add = if is_sc {
                SC_PACE_ADD_S
            } else if is_neut {
                VSC_PACE_ADD_S
            } else {
                0.0
            };
            for c_i in 0..n_cars {
                if is_dnf[c_i] {
                    clean_lap[c_i] = 180.0;
                    lap_dur[c_i] = 0.0;
                    cand_finish[c_i] = cum_time[c_i];
                    continue;
                }
                let ea = if comp_code[c_i] >= 3 && beta_curr[c_i] < 0.0 {
                    tyre_age[c_i].min(init_age_arr[c_i] + 5.0)
                } else {
                    tyre_age[c_i]
                };
                eff_age[c_i] = ea;
                let rain_slick_pen = if wet_state == 2 && comp_code[c_i] <= 2 {
                    5.0
                } else if wet_state == 0 && comp_code[c_i] >= 3 {
                    3.2
                } else if wet_state == 1 {
                    if comp_code[c_i] <= 2 { 0.9 } else { 0.35 }
                } else {
                    0.0
                };
                let cl = (alpha_curr[c_i]
                    + beta_curr[c_i] * ea
                    - fuel_term
                    + rain_slick_pen
                    + (crn.lap_noise[step_rlc + c_i] as f64))
                    .clamp(55.0, 180.0);
                clean_lap[c_i] = cl;

                let out_pen = if just_pitted_prev[c_i] {
                    (grid.out_lap_penalty_s + (crn.out_lap_noise[step_rlc + c_i] as f64)).max(0.0)
                } else {
                    0.0
                };
                let mut ld = cl + out_pen + neut_add;
                if pits_this_lap[c_i] {
                    let pit_base = grid.pit_lane_loss_s + (crn.pit_noise[step_rlc + c_i] as f64);
                    let pit_cost = (if is_neut {
                        pit_base * SC_PIT_DISCOUNT
                    } else {
                        pit_base
                    })
                    .max(8.0)
                        + unserved_pen[c_i];
                    ld += pit_cost;
                    unserved_pen[c_i] = 0.0;
                    if c_i == target_idx && is_neut {
                        r_sc_disc = true;
                    }
                }
                if serve_dt_now[c_i] {
                    ld += (grid.pit_lane_loss_s - 2.5).max(10.0);
                    unserved_dt[c_i] = false;
                }
                lap_dur[c_i] = ld;
                cand_finish[c_i] = cum_time[c_i] + ld;
            }

            // 5. Coupled overtaking + traffic-blocking on green laps (pre-snapshotted finish times).
            if !is_neut {
                pre_fin.copy_from_slice(&cand_finish);
                for bp in 0..(n_cars - 1) {
                    let def_c = order[bp];
                    let att_c = order[bp + 1];
                    if is_dnf[def_c]
                        || is_dnf[att_c]
                        || pits_this_lap[def_c]
                        || serve_dt_now[def_c]
                        || pits_this_lap[att_c]
                        || serve_dt_now[att_c]
                    {
                        continue;
                    }
                    let gap_pair = cum_time[att_c] - cum_time[def_c];
                    let pace_delta = clean_lap[def_c] - clean_lap[att_c];
                    let would_cross = pre_fin[att_c] < (pre_fin[def_c] + MIN_BLOCKED_GAP_S);
                    let in_battle = gap_pair <= 1.0
                        || would_cross
                        || (gap_pair <= 1.8 && pace_delta > 0.1);
                    if !in_battle {
                        continue;
                    }
                    let gap_b = gap_pair.clamp(0.05, 4.0);
                    let pace_b = pace_delta.clamp(-4.0, 4.0);
                    let age_d_b = tyre_age[def_c] - tyre_age[att_c];
                    let def_gap_ahead = if bp > 0 {
                        (cum_time[def_c] - cum_time[order[bp - 1]]).clamp(0.0, 15.0)
                    } else {
                        10.0
                    };
                    let in_drs = if bp > 0 && def_gap_ahead <= 1.0 {
                        1.0
                    } else {
                        0.0
                    };
                    let comp_d_b = comp_off_arr[comp_code[def_c].clamp(0, 4) as usize]
                        - comp_off_arr[comp_code[att_c].clamp(0, 4) as usize];
                    let spd_d_b = init_st_speed[att_c] - init_st_speed[def_c];
                    let (fb_pass, fb_delay) = fallback_overtake(
                        gap_b,
                        pace_b,
                        age_d_b,
                        grid.circuit_overtake_rate,
                        in_drs,
                    );
                    let p_pass = if let Some(m_ref) = models.filter(|m| m.om1_cb.is_some() || m.om1.is_some()) {
                        let x_ov: [f64; 11] = [
                            gap_b,
                            pace_b,
                            age_d_b,
                            comp_d_b,
                            spd_d_b,
                            in_drs,
                            def_gap_ahead,
                            if gap_b <= 1.0 { 1.0 } else { 0.0 },
                            grid.circuit_overtake_rate,
                            lap_frac,
                            rainfall_now as f64,
                        ];
                        shift_binary_prob(
                            m_ref.predict_overtake_proba(&x_ov).unwrap_or(fb_pass),
                            cal.overtake_logit_shift,
                        )
                    } else {
                        shift_binary_prob(fb_pass, cal.overtake_logit_shift)
                    };
                    let delay = match models.and_then(|m| m.db0.as_ref()) {
                        Some(db0) => db0.predict(&[gap_b, pace_b]).clamp(0.0, 2.5),
                        None => fb_delay,
                    };
                    let passed = (crn.u_pass[step_rlc + att_c] as f64) < p_pass;
                    if !passed {
                        let min_behind = cand_finish[def_c] + MIN_BLOCKED_GAP_S;
                        let with_delay =
                            (cand_finish[att_c] + delay.clamp(0.0, 2.2)).max(min_behind);
                        let added = (with_delay - cand_finish[att_c]).max(0.0);
                        cand_finish[att_c] = with_delay;
                        if att_c == target_idx {
                            r_traffic_delay += added;
                        }
                    }
                }
            } else if is_sc {
                let mut sc_order: Vec<usize> =
                    order.iter().copied().filter(|&c| !is_dnf[c]).collect();
                sc_order.sort_unstable_by(|&a, &b| {
                    cand_finish[a]
                        .partial_cmp(&cand_finish[b])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                if !sc_order.is_empty() {
                    let mut orig_prev = cand_finish[sc_order[0]];
                    let mut comp_prev = orig_prev;
                    let sc_cf = cal.sc_compress_factor.clamp(0.1, 1.0);
                    for &c_i in &sc_order[1..] {
                        let cur_orig = cand_finish[c_i];
                        let g = (cur_orig - orig_prev).max(0.0);
                        let comp_g = if g > 0.8 {
                            0.8 + sc_cf * (g - 0.8)
                        } else {
                            g
                        };
                        comp_prev += comp_g;
                        cand_finish[c_i] = comp_prev;
                        orig_prev = cur_orig;
                    }
                }
            }

            prev_order.copy_from_slice(&order);
            for (pos, &c_i) in order.iter().enumerate() {
                prev_sorted_t[pos] = cum_time[c_i];
            }
            cum_time.copy_from_slice(&cand_finish);
            prev_gap_ahead.copy_from_slice(&gap_ahead);
            for c_i in 0..n_cars {
                if gap_ahead[c_i] < 1.5 && !pits_this_lap[c_i] && !just_pitted_prev[c_i] {
                    stuck_cnt[c_i] = (stuck_cnt[c_i] + 1.0).min(15.0);
                } else {
                    stuck_cnt[c_i] = 0.0;
                }
                pace_drop_roll[c_i] =
                    0.5 * pace_drop_roll[c_i] + 0.5 * (3.0 * beta_curr[c_i]).clamp(-0.5, 2.0);
            }

            // 6. Compound switches & tyre state advance.
            for c_i in 0..n_cars {
                if is_dnf[c_i] {
                    continue;
                }
                if pits_this_lap[c_i] {
                    let prev_comp = comp_code[c_i];
                    let new_c = if c_i == target_idx && ln == forced_pit_lap && forced_next_comp >= 0
                    {
                        forced_next_comp
                    } else if c_i == target_idx && ln == s2_lap && s2_code >= 0 {
                        s2_code
                    } else if rival_idx_opt == Some(c_i)
                        && ln == rival_pit_lap
                        && rival_next_comp >= 0
                    {
                        rival_next_comp
                    } else if active_wet_weather {
                        3
                    } else {
                        let used_two =
                            (used_soft[c_i] as i32 + used_med[c_i] as i32 + used_hard[c_i] as i32)
                                >= 2;
                        let mut probs =
                            if let Some(m_ref) = models.filter(|m| m.cm1_cb.is_some() || m.cm1.is_some())
                            {
                                let x_cm: [f64; 17] = [
                                    if prev_comp == 0 { 1.0 } else { 0.0 },
                                    if prev_comp == 1 { 1.0 } else { 0.0 },
                                    if prev_comp == 2 { 1.0 } else { 0.0 },
                                    laps_rem,
                                    lap_frac,
                                    stint_num[c_i],
                                    if used_two { 1.0 } else { 0.0 },
                                    if used_soft[c_i] { 1.0 } else { 0.0 },
                                    if used_med[c_i] { 1.0 } else { 0.0 },
                                    if used_hard[c_i] { 1.0 } else { 0.0 },
                                    beta_curr[c_i],
                                    grid.track_temp,
                                    hard_pit_cnt / tot_dry_pit_cnt.max(1.0),
                                    med_pit_cnt / tot_dry_pit_cnt.max(1.0),
                                    (rem_soft[c_i].max(0)) as f64,
                                    (rem_med[c_i].max(0)) as f64,
                                    (rem_hard[c_i].max(0)) as f64,
                                ];
                                m_ref
                                    .predict_compound_probs(&x_cm)
                                    .unwrap_or([0.20_f64, 0.35, 0.45])
                            } else {
                                [0.20_f64, 0.35, 0.45]
                            };
                        if rainfall_now == 0
                            && laps_rem <= TWO_COMPOUND_FINAL_STOP_LAPS
                            && !used_two
                            && !used_wet[c_i]
                            && prev_comp >= 0
                            && prev_comp <= 2
                        {
                            probs[prev_comp as usize] = 0.0;
                            let sum = probs[0] + probs[1] + probs[2];
                            if sum > 0.0 {
                                for p in &mut probs {
                                    *p /= sum;
                                }
                            }
                        }
                        let uc = crn.u_comp[step_rlc + c_i] as f64;
                        if uc < probs[0] {
                            0
                        } else if uc < probs[0] + probs[1] {
                            1
                        } else {
                            2
                        }
                    };
                    if new_c <= 2 {
                        tot_dry_pit_cnt += 1.0;
                        if new_c == 0 {
                            rem_soft[c_i] = (rem_soft[c_i] - 1).max(0);
                        } else if new_c == 1 {
                            med_pit_cnt += 1.0;
                            rem_med[c_i] = (rem_med[c_i] - 1).max(0);
                        } else if new_c == 2 {
                            hard_pit_cnt += 1.0;
                            rem_hard[c_i] = (rem_hard[c_i] - 1).max(0);
                        }
                    }
                    comp_code[c_i] = new_c;
                    tyre_age[c_i] = 0.0;
                    stint_lap[c_i] = 1.0;
                    stint_num[c_i] += 1.0;
                    stops_added_roll[c_i] = stops_added_roll[c_i].saturating_add(1);
                    last_pit[c_i] = ln;
                    has_pitted_ever[c_i] = true;
                    if new_c == 0 {
                        used_soft[c_i] = true;
                    } else if new_c == 1 {
                        used_med[c_i] = true;
                    } else if new_c == 2 {
                        used_hard[c_i] = true;
                    } else if new_c >= 3 {
                        used_wet[c_i] = true;
                    }
                    let nu = (new_c as usize).min(2);
                    if prev_comp >= 3 && new_c <= 2 {
                        let curr_pace = alpha_curr[c_i] + beta_curr[c_i] * eff_age[c_i];
                        let drying_prog = (((ln - grid.decision_lap) as f64) / 5.0).clamp(0.20, 1.0);
                        let crossover_shift = if wet_state == 0 {
                            grid.wet_to_dry_pace_gain_s
                        } else if wet_state == 1 {
                            0.65 * grid.wet_to_dry_pace_gain_s * drying_prog
                        } else {
                            1.8
                        };
                        let wet_next = curr_pace + crossover_shift + comp_off_shifted[nu];
                        let dry_prior = alpha_fresh[c_i] + comp_off_shifted[nu];
                        let blended = if grid.cars[c_i].latent_pace_s.is_some() && wet_state <= 1 {
                            0.45 * dry_prior + 0.55 * wet_next
                        } else {
                            wet_next
                        };
                        alpha_curr[c_i] = blended;
                        alpha_fresh[c_i] = blended - comp_off_shifted[nu];
                        init_comp_off[c_i] = 0.0;
                    } else if new_c >= 3 && prev_comp <= 2 {
                        alpha_curr[c_i] = alpha_fresh[c_i] + 3.0;
                    } else {
                        alpha_curr[c_i] =
                            alpha_fresh[c_i] + (comp_off_shifted[nu] - init_comp_off[c_i]);
                    }
                    beta_curr[c_i] = crn.beta_new_draws[(base_rc + c_i) * 3 + nu];
                } else {
                    tyre_age[c_i] += 1.0;
                    stint_lap[c_i] += 1.0;
                }
                just_pitted_prev[c_i] = pits_this_lap[c_i];
            }

            if neut_rem > 0 {
                neut_rem -= 1;
                if neut_rem == 0 {
                    neut_kind = 0;
                }
            }
        }

        // 7. Final race classification with unserved & FIA 2-compound penalties.
        let mut min_t = f64::INFINITY;
        for c_i in 0..n_cars {
            let dt_pen = if unserved_dt[c_i] {
                DRIVE_THROUGH_PENALTY_S
            } else {
                0.0
            };
            let used_two_end =
                (used_soft[c_i] as i32 + used_med[c_i] as i32 + used_hard[c_i] as i32) >= 2;
            let fia_comp_pen = if grid.rainfall == 0 && !used_two_end && !used_wet[c_i] {
                FIA_TWO_COMPOUND_PENALTY_S
            } else {
                0.0
            };
            cum_time[c_i] += unserved_pen[c_i] + dt_pen + fia_comp_pen;
            if cum_time[c_i] < min_t {
                min_t = cum_time[c_i];
            }
        }
        let target_fin = cum_time[target_idx];
        let mut rank = 1usize;
        for c_i in 0..n_cars {
            if c_i != target_idx && cum_time[c_i] < target_fin {
                rank += 1;
            }
        }
        target_positions.push(rank);
        if let Some(r_idx) = rival_idx_opt {
            let rival_fin = cum_time[r_idx];
            let mut r_rank = 1usize;
            for c_i in 0..n_cars {
                if c_i != r_idx && cum_time[c_i] < rival_fin {
                    r_rank += 1;
                }
            }
            rival_positions.push(r_rank);
        }
        target_gap_winner_s.push((target_fin - min_t).max(0.0));
        target_traffic_delay_s.push(r_traffic_delay);
        target_sc_pit_discount.push(r_sc_disc);
        rival_cover_rate.push(r_covered);

        if collect_all_cars {
            for (idx, slot) in final_order.iter_mut().enumerate() {
                *slot = idx;
            }
            final_order.sort_unstable_by(|&a, &b| {
                cum_time[a]
                    .partial_cmp(&cum_time[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
            for (pos, &c_i) in final_order.iter().enumerate() {
                final_ranks[c_i] = pos + 1;
            }
            for c_i in 0..n_cars {
                all_car_positions.push(final_ranks[c_i]);
                all_car_gaps_s.push((cum_time[c_i] - min_t).max(0.0));
                all_car_stops_added.push(stops_added_roll[c_i]);
            }
            rollout_had_sc.push(r_had_sc);
        }
    }

    RolloutMetrics {
        target_positions,
        rival_positions,
        target_gap_winner_s,
        target_traffic_delay_s,
        target_sc_pit_discount,
        rival_cover_rate,
        all_car_positions,
        all_car_gaps_s,
        all_car_stops_added,
        rollout_had_sc,
    }
}

fn summarize_metrics(
    grid: &SimInitialGrid,
    target_idx: usize,
    action: &TargetPitAction,
    horizon_end_lap: i32,
    runtime_ms: f64,
    metrics: &RolloutMetrics,
) -> SimRolloutSummary {
    let n = metrics.target_positions.len();
    let nf = n as f64;
    let car = &grid.cars[target_idx];
    let mut pos_f: Vec<f64> = metrics.target_positions.iter().map(|&p| p as f64).collect();
    pos_f.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let mut pos_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut sum_pos = 0.0;
    let mut sum_pts = 0.0;
    let mut n_win = 0usize;
    let mut n_pod = 0usize;
    let mut n_pts = 0usize;
    for &p in &metrics.target_positions {
        *pos_counts.entry(p).or_insert(0) += 1;
        sum_pos += p as f64;
        sum_pts += points_for_rank(p);
        if p == 1 {
            n_win += 1;
        }
        if p <= 3 {
            n_pod += 1;
        }
        if p <= 10 {
            n_pts += 1;
        }
    }
    let finish_pos_probs = pos_counts
        .into_iter()
        .map(|(p, c)| (p, (c as f64) / nf))
        .collect();

    let sum_gap: f64 = metrics.target_gap_winner_s.iter().sum();
    let sum_traf: f64 = metrics.target_traffic_delay_s.iter().sum();
    let n_sc = metrics.target_sc_pit_discount.iter().filter(|&&b| b).count();
    let n_cov = metrics.rival_cover_rate.iter().filter(|&&b| b).count();

    SimRolloutSummary {
        driver_number: car.driver_number,
        driver_code: car.driver_code.clone(),
        action_label: action.label.clone(),
        candidate_pit_lap: action.pit_lap,
        next_compound: action.next_compound.clone(),
        n_rollouts: n,
        horizon_end_lap,
        runtime_ms: (runtime_ms * 100.0).round() / 100.0,
        expected_finish_pos: sum_pos / nf,
        p10_finish_pos: percentile_sorted(&pos_f, 10.0),
        p50_finish_pos: percentile_sorted(&pos_f, 50.0),
        p90_finish_pos: percentile_sorted(&pos_f, 90.0),
        expected_points: sum_pts / nf,
        prob_win: (n_win as f64) / nf,
        prob_podium: (n_pod as f64) / nf,
        prob_points: (n_pts as f64) / nf,
        finish_pos_probs,
        expected_gap_to_winner_s: sum_gap / nf,
        expected_traffic_delay_s: sum_traf / nf,
        prob_sc_pit_discount: (n_sc as f64) / nf,
        rival_cover_rate: (n_cov as f64) / nf,
    }
}

pub fn simulate_action(
    grid: &SimInitialGrid,
    action: &TargetPitAction,
    pert: &SimPerturbation,
    models: Option<&SimSerializedModels>,
    n_rollouts: usize,
    seed: u64,
) -> Result<SimRolloutSummary, String> {
    if n_rollouts == 0 {
        return Err("n_rollouts must be >= 1".to_owned());
    }
    let target_idx = grid
        .cars
        .iter()
        .position(|c| c.driver_number == action.driver_number)
        .ok_or_else(|| format!("Target driver {} missing from grid", action.driver_number))?;
    let default_cal = SimCalibrationParams::default();
    let cal_ref = models.map_or(&default_cal, |m| &m.sim_cal);
    let end_lap = grid.total_laps;
    if end_lap <= grid.decision_lap {
        return Err("total_laps must be > decision_lap".to_owned());
    }
    let n_laps = (end_lap - grid.decision_lap) as usize;
    let crn = CrnWorkspace::sample_calibrated(grid, n_rollouts, n_laps, seed, pert, cal_ref);
    let comp_c = action.next_compound.as_deref().map(compound_code);
    let metrics = run_coupled_rollouts_raw(
        grid,
        &crn,
        models,
        target_idx,
        action.pit_lap,
        comp_c,
        None,
        None,
        true,
        end_lap,
        pert,
        false,
        false,
    );
    Ok(summarize_metrics(grid, target_idx, action, end_lap, 0.0, &metrics))
}

pub fn sweep_pit_window(
    grid: &SimInitialGrid,
    driver_number: u16,
    candidate_pit_laps: &[Option<i32>],
    next_compound: &str,
    actual_pit_lap: Option<i32>,
    pert: &SimPerturbation,
    models: Option<&SimSerializedModels>,
    n_rollouts: usize,
    seed: u64,
    include_sensitivity: bool,
) -> Result<PitWindowRegretCurve, String> {
    if n_rollouts == 0 {
        return Err("n_rollouts must be >= 1".to_owned());
    }
    let target_idx = grid
        .cars
        .iter()
        .position(|c| c.driver_number == driver_number)
        .ok_or_else(|| format!("Target driver {driver_number} missing from grid"))?;
    let end_lap = grid.total_laps;
    if end_lap <= grid.decision_lap {
        return Err("total_laps must be > decision_lap".to_owned());
    }
    let valid_cands: Vec<Option<i32>> = candidate_pit_laps
        .iter()
        .copied()
        .filter(|pl| match pl {
            None => true,
            Some(l) => *l > grid.decision_lap && *l < end_lap,
        })
        .collect();
    if valid_cands.is_empty() {
        return Err("No valid candidate pit laps in (decision_lap, total_laps)".to_owned());
    }

    let default_cal = SimCalibrationParams::default();
    let cal_ref = models.map_or(&default_cal, |m| &m.sim_cal);
    let n_laps = (end_lap - grid.decision_lap) as usize;
    let run_sweep = |p: &SimPerturbation, n_mc: usize| -> (Vec<SimRolloutSummary>, Vec<Vec<usize>>) {
        let crn = CrnWorkspace::sample_calibrated(grid, n_mc, n_laps, seed, p, cal_ref);
        let mut opts = Vec::with_capacity(valid_cands.len());
        let mut pos_vecs = Vec::with_capacity(valid_cands.len());
        for &pl in &valid_cands {
            let lbl = match (actual_pit_lap, pl) {
                (Some(a), Some(c)) if a == c => "ACTUAL_PIT_LAP_SIMULATED",
                _ => "SIMULATED_COUNTERFACTUAL",
            };
            let nc = if pl.is_some() {
                Some(next_compound.to_owned())
            } else {
                None
            };
            let act = TargetPitAction {
                driver_number,
                pit_lap: pl,
                next_compound: nc.clone(),
                label: lbl.to_owned(),
            };
            let comp_c = nc.as_deref().map(compound_code);
            let m = run_coupled_rollouts_raw(
                grid, &crn, models, target_idx, pl, comp_c, None, None, true, end_lap, p, false,
                false,
            );
            opts.push(summarize_metrics(grid, target_idx, &act, end_lap, 0.0, &m));
            pos_vecs.push(m.target_positions);
        }
        (opts, pos_vecs)
    };

    let (options, pos_arrays) = run_sweep(pert, n_rollouts);
    let best_idx = options
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            a.expected_points
                .partial_cmp(&b.expected_points)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.expected_finish_pos
                        .partial_cmp(&a.expected_finish_pos)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        })
        .map(|(i, _)| i)
        .unwrap_or(0);
    let best_pts = options[best_idx].expected_points;
    let best_pit_lap = options[best_idx].candidate_pit_lap;
    let regret: Vec<f64> = options
        .iter()
        .map(|o| (best_pts - o.expected_points).max(0.0))
        .collect();

    let actual_idx = actual_pit_lap
        .and_then(|ap| valid_cands.iter().position(|&c| c == Some(ap)))
        .unwrap_or(best_idx);
    let actual_pos = &pos_arrays[actual_idx];
    let prob_better: Vec<f64> = pos_arrays
        .iter()
        .map(|arr| {
            let better = arr
                .iter()
                .zip(actual_pos.iter())
                .filter(|(p, a)| *p < *a)
                .count();
            (better as f64) / (arr.len() as f64)
        })
        .collect();

    let mut sensitivity = Vec::new();
    if include_sensitivity {
        let sens_n = n_rollouts.min(400);
        let (sens_base_lap, sens_base_pts) = if sens_n == n_rollouts {
            (best_pit_lap, best_pts)
        } else {
            let (sb_opts, _) = run_sweep(pert, sens_n);
            let sb_best = sb_opts
                .iter()
                .max_by(|a, b| {
                    a.expected_points
                        .partial_cmp(&b.expected_points)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| {
                            b.expected_finish_pos
                                .partial_cmp(&a.expected_finish_pos)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                })
                .unwrap_or(&sb_opts[0]);
            (sb_best.candidate_pit_lap, sb_best.expected_points)
        };
        let specs: [(&str, SimPerturbation); 5] = [
            (
                "new_compound_0.25s_slower",
                SimPerturbation {
                    compound_offset_shift_s: pert.compound_offset_shift_s + 0.25,
                    ..*pert
                },
            ),
            (
                "new_compound_0.25s_faster",
                SimPerturbation {
                    compound_offset_shift_s: pert.compound_offset_shift_s - 0.25,
                    ..*pert
                },
            ),
            (
                "sc_vsc_hazard_disabled",
                SimPerturbation {
                    sc_hazard_multiplier: 0.0,
                    ..*pert
                },
            ),
            (
                "rival_pit_aggression_1.35x",
                SimPerturbation {
                    rival_pit_multiplier: pert.rival_pit_multiplier * 1.35,
                    ..*pert
                },
            ),
            (
                "pit_stop_variance_1.5x",
                SimPerturbation {
                    stop_std_multiplier: pert.stop_std_multiplier * 1.5,
                    ..*pert
                },
            ),
        ];
        for (name, p_spec) in specs {
            let (p_opts, _) = run_sweep(&p_spec, sens_n);
            let p_best = p_opts
                .iter()
                .max_by(|a, b| {
                    a.expected_points
                        .partial_cmp(&b.expected_points)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| {
                            b.expected_finish_pos
                                .partial_cmp(&a.expected_finish_pos)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                })
                .unwrap_or(&p_opts[0]);
            let shift = match (p_best.candidate_pit_lap, sens_base_lap) {
                (Some(a), Some(b)) => a - b,
                _ => 0,
            };
            sensitivity.push(SensitivityEntry {
                perturbation: name.to_owned(),
                best_pit_lap: p_best.candidate_pit_lap,
                best_expected_points: p_best.expected_points,
                delta_best_points_vs_baseline: p_best.expected_points - sens_base_pts,
                optimal_lap_shift: shift,
            });
        }
    }

    let car = &grid.cars[target_idx];
    Ok(PitWindowRegretCurve {
        session_key: grid.session_key,
        year: grid.year,
        circuit: grid.circuit.clone(),
        driver_number: car.driver_number,
        driver_code: car.driver_code.clone(),
        decision_lap: grid.decision_lap,
        actual_pit_lap,
        horizon_end_lap: end_lap,
        n_rollouts,
        best_pit_lap,
        best_expected_points: best_pts,
        options,
        regret_points_by_option: regret,
        prob_better_pos_than_actual_by_option: prob_better,
        sensitivity,
    })
}

pub fn sweep_joint_strategies(
    grid: &SimInitialGrid,
    driver_number: u16,
    stop1_laps: &[i32],
    stop1_compounds: &[String],
    stop2_laps: Option<&[i32]>,
    stop2_compounds: Option<&[String]>,
    pert: &SimPerturbation,
    models: Option<&SimSerializedModels>,
    n_rollouts: usize,
    seed: u64,
    top_k: usize,
) -> Result<Vec<JointStrategyOption>, String> {
    if n_rollouts == 0 {
        return Err("n_rollouts must be >= 1".to_owned());
    }
    let target_idx = grid
        .cars
        .iter()
        .position(|c| c.driver_number == driver_number)
        .ok_or_else(|| format!("Target driver {driver_number} missing from grid"))?;
    let end_lap = grid.total_laps;
    if end_lap <= grid.decision_lap + 2 {
        return Err("total_laps must leave room after decision_lap".to_owned());
    }

    let car = &grid.cars[target_idx];
    let mut init_used = BTreeSet::new();
    if car.used_soft {
        init_used.insert("SOFT".to_owned());
    }
    if car.used_medium {
        init_used.insert("MEDIUM".to_owned());
    }
    if car.used_hard {
        init_used.insert("HARD".to_owned());
    }

    let mut seen = BTreeSet::new();
    let mut candidates: Vec<(String, i32, String, Option<i32>, Option<String>)> = Vec::new();

    let skip_dry_two = grid.rainfall != 0 || car.used_wet_ever;
    for &s1 in stop1_laps {
        if !(s1 > grid.decision_lap && s1 < end_lap - 1) {
            continue;
        }
        for c1 in stop1_compounds {
            let mut used = init_used.clone();
            used.insert(c1.clone());
            if !skip_dry_two && used.len() < 2 {
                continue;
            }
            let key = (s1, c1.clone(), None::<i32>, None::<String>);
            if seen.insert(key) {
                candidates.push((format!("1-stop ({c1})"), s1, c1.clone(), None, None));
            }
        }
    }

    if let (Some(s2_list), Some(c2_list)) = (stop2_laps, stop2_compounds) {
        for &s1 in stop1_laps {
            if !(s1 > grid.decision_lap && s1 < end_lap - 9) {
                continue;
            }
            for c1 in stop1_compounds {
                for &s2 in s2_list {
                    if s2 < s1 + 8 || s2 >= end_lap - 1 {
                        continue;
                    }
                    for c2 in c2_list {
                        let mut used = init_used.clone();
                        used.insert(c1.clone());
                        used.insert(c2.clone());
                        if !skip_dry_two && used.len() < 2 {
                            continue;
                        }
                        let key = (s1, c1.clone(), Some(s2), Some(c2.clone()));
                        if seen.insert(key) {
                            candidates.push((
                                format!("2-stop ({c1} -> {c2})"),
                                s1,
                                c1.clone(),
                                Some(s2),
                                Some(c2.clone()),
                            ));
                        }
                    }
                }
            }
        }
    }

    let default_cal = SimCalibrationParams::default();
    let cal_ref = models.map_or(&default_cal, |m| &m.sim_cal);
    let n_laps = (end_lap - grid.decision_lap) as usize;
    let crn = CrnWorkspace::sample_calibrated(grid, n_rollouts, n_laps, seed, pert, cal_ref);
    let mut out = Vec::with_capacity(candidates.len());

    for (label, s1, c1, s2_opt, c2_opt) in candidates {
        let s2_pair = s2_opt
            .zip(c2_opt.as_deref())
            .map(|(l, c)| (l, compound_code(c)));
        let metrics = run_coupled_rollouts_raw(
            grid,
            &crn,
            models,
            target_idx,
            Some(s1),
            Some(compound_code(&c1)),
            s2_pair,
            None,
            false,
            end_lap,
            pert,
            false,
            false,
        );
        let nf = n_rollouts as f64;
        let sum_pos: f64 = metrics.target_positions.iter().map(|&p| p as f64).sum();
        let sum_pts: f64 = metrics
            .target_positions
            .iter()
            .map(|&p| points_for_rank(p))
            .sum();
        let n_pod = metrics
            .target_positions
            .iter()
            .filter(|&&p| p <= 3)
            .count();
        let sum_traf: f64 = metrics.target_traffic_delay_s.iter().sum();

        out.push(JointStrategyOption {
            plan_label: label,
            stop1_lap: s1,
            stop1_compound: c1,
            stop2_lap: s2_opt,
            stop2_compound: c2_opt,
            expected_finish_pos: sum_pos / nf,
            expected_points: sum_pts / nf,
            prob_podium: (n_pod as f64) / nf,
            expected_traffic_delay_s: sum_traf / nf,
        });
    }

    out.sort_by(|a, b| {
        b.expected_points
            .partial_cmp(&a.expected_points)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.expected_finish_pos
                    .partial_cmp(&b.expected_finish_pos)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| {
                b.prob_podium
                    .partial_cmp(&a.prob_podium)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    out.truncate(top_k);
    Ok(out)
}

/// Solve a coupled 20-car bimatrix pit-strategy duel between Ego and Rival:
/// - Exact Common Random Numbers (CRN) payoff matrix over candidate pit laps
/// - Sequential Stackelberg Leader/Follower best response (undercut vs cover)
/// - Mixed-Strategy Nash Equilibrium via Iterative Regret Matching
/// - Cooperative Constructor-Points maximizing split (for teammate coordination)
pub fn solve_nash_pit_duel(
    grid: &SimInitialGrid,
    ego_driver_number: u16,
    rival_driver_number: u16,
    candidate_pit_laps: &[Option<i32>],
    next_compound: &str,
    pert: &SimPerturbation,
    models: Option<&SimSerializedModels>,
    n_rollouts: usize,
    seed: u64,
) -> Result<NashPitDuelResult, String> {
    if n_rollouts == 0 {
        return Err("n_rollouts must be >= 1".to_owned());
    }
    if ego_driver_number == rival_driver_number {
        return Err("ego_driver_number and rival_driver_number must be distinct".to_owned());
    }
    let ego_idx = grid
        .cars
        .iter()
        .position(|c| c.driver_number == ego_driver_number)
        .ok_or_else(|| format!("Ego driver {ego_driver_number} missing from grid"))?;
    let rival_idx = grid
        .cars
        .iter()
        .position(|c| c.driver_number == rival_driver_number)
        .ok_or_else(|| format!("Rival driver {rival_driver_number} missing from grid"))?;
    let end_lap = grid.total_laps;
    if end_lap <= grid.decision_lap {
        return Err("total_laps must be > decision_lap".to_owned());
    }
    let valid_cands: Vec<Option<i32>> = candidate_pit_laps
        .iter()
        .copied()
        .filter(|pl| match pl {
            None => true,
            Some(l) => *l > grid.decision_lap && *l < end_lap,
        })
        .collect();
    if valid_cands.is_empty() {
        return Err("No valid candidate pit laps for Nash duel".to_owned());
    }

    let default_cal = SimCalibrationParams::default();
    let cal_ref = models.map_or(&default_cal, |m| &m.sim_cal);
    let k = valid_cands.len();
    let n_laps = (end_lap - grid.decision_lap) as usize;
    let crn = CrnWorkspace::sample_calibrated(grid, n_rollouts, n_laps, seed, pert, cal_ref);
    let comp_c = compound_code(next_compound);
    let nf = n_rollouts as f64;

    let mut cells = Vec::with_capacity(k * k);
    let mut u_ego = vec![0.0_f64; k * k];
    let mut u_riv = vec![0.0_f64; k * k];
    let mut p_ahead = vec![0.0_f64; k * k];

    for (i, &ego_lap) in valid_cands.iter().enumerate() {
        let ego_comp = ego_lap.map(|_| comp_c);
        for (j, &riv_lap) in valid_cands.iter().enumerate() {
            let riv_comp = riv_lap.map(|_| comp_c);
            let m = run_coupled_rollouts_raw(
                grid,
                &crn,
                models,
                ego_idx,
                ego_lap,
                ego_comp,
                None,
                Some((rival_idx, riv_lap, riv_comp)),
                true,
                end_lap,
                pert,
                false,
                false,
            );
            let mut sum_ego_pts = 0.0_f64;
            let mut sum_riv_pts = 0.0_f64;
            let mut sum_ego_pos = 0.0_f64;
            let mut sum_riv_pos = 0.0_f64;
            let mut ahead_cnt = 0_usize;
            for r in 0..n_rollouts {
                let ep = m.target_positions[r];
                let rp = m.rival_positions[r];
                sum_ego_pts += points_for_rank(ep);
                sum_riv_pts += points_for_rank(rp);
                sum_ego_pos += ep as f64;
                sum_riv_pos += rp as f64;
                if ep < rp {
                    ahead_cnt += 1;
                }
            }
            let e_pts = sum_ego_pts / nf;
            let r_pts = sum_riv_pts / nf;
            let pr_ahead = (ahead_cnt as f64) / nf;
            let idx = i * k + j;
            u_ego[idx] = e_pts;
            u_riv[idx] = r_pts;
            p_ahead[idx] = pr_ahead;
            cells.push(NashDuelCell {
                ego_pit_lap: ego_lap,
                rival_pit_lap: riv_lap,
                ego_expected_points: e_pts,
                rival_expected_points: r_pts,
                combined_points: e_pts + r_pts,
                ego_expected_pos: sum_ego_pos / nf,
                rival_expected_pos: sum_riv_pos / nf,
                prob_ego_ahead: pr_ahead,
            });
        }
    }

    // 1. Sequential Stackelberg solution: Ego picks i maximizing U_ego[i, br_rival(i)]
    let mut stack_best_i = 0usize;
    let mut stack_best_j = 0usize;
    let mut stack_best_u = f64::NEG_INFINITY;
    for i in 0..k {
        let mut br_j = 0usize;
        let mut br_u = f64::NEG_INFINITY;
        for j in 0..k {
            let v = u_riv[i * k + j];
            if v > br_u {
                br_u = v;
                br_j = j;
            }
        }
        let ego_val = u_ego[i * k + br_j];
        if ego_val > stack_best_u {
            stack_best_u = ego_val;
            stack_best_i = i;
            stack_best_j = br_j;
        }
    }

    // 2. Cooperative Constructor-Points optimum (teammate split strategy)
    let mut coop_best_i = 0usize;
    let mut coop_best_j = 0usize;
    let mut coop_best_sum = f64::NEG_INFINITY;
    for i in 0..k {
        for j in 0..k {
            let comb = u_ego[i * k + j] + u_riv[i * k + j];
            if comb > coop_best_sum {
                coop_best_sum = comb;
                coop_best_i = i;
                coop_best_j = j;
            }
        }
    }

    // 3. Mixed-Strategy Nash Equilibrium via Iterative Regret Matching (300 steps)
    let mut reg_e = vec![0.0_f64; k];
    let mut reg_r = vec![0.0_f64; k];
    let mut sum_p = vec![0.0_f64; k];
    let mut sum_q = vec![0.0_f64; k];
    let mut cur_p = vec![1.0 / (k as f64); k];
    let mut cur_q = vec![1.0 / (k as f64); k];

    let iters = 300usize;
    for _ in 0..iters {
        let mut e_pay = vec![0.0_f64; k];
        for i in 0..k {
            let mut s = 0.0;
            for j in 0..k {
                s += u_ego[i * k + j] * cur_q[j];
            }
            e_pay[i] = s;
        }
        let e_exp: f64 = (0..k).map(|i| cur_p[i] * e_pay[i]).sum();

        let mut r_pay = vec![0.0_f64; k];
        for j in 0..k {
            let mut s = 0.0;
            for i in 0..k {
                s += u_riv[i * k + j] * cur_p[i];
            }
            r_pay[j] = s;
        }
        let r_exp: f64 = (0..k).map(|j| cur_q[j] * r_pay[j]).sum();

        for i in 0..k {
            reg_e[i] += (e_pay[i] - e_exp).max(0.0);
            reg_r[i] += (r_pay[i] - r_exp).max(0.0);
        }
        let sum_re: f64 = reg_e.iter().sum();
        let sum_rr: f64 = reg_r.iter().sum();
        for i in 0..k {
            cur_p[i] = if sum_re > 1e-9 {
                reg_e[i] / sum_re
            } else {
                1.0 / (k as f64)
            };
            cur_q[i] = if sum_rr > 1e-9 {
                reg_r[i] / sum_rr
            } else {
                1.0 / (k as f64)
            };
            sum_p[i] += cur_p[i];
            sum_q[i] += cur_q[i];
        }
    }

    let nash_p: Vec<f64> = sum_p.iter().map(|&v| v / (iters as f64)).collect();
    let nash_q: Vec<f64> = sum_q.iter().map(|&v| v / (iters as f64)).collect();
    let mut nash_e_pts = 0.0_f64;
    let mut nash_r_pts = 0.0_f64;
    for i in 0..k {
        for j in 0..k {
            let w = nash_p[i] * nash_q[j];
            nash_e_pts += w * u_ego[i * k + j];
            nash_r_pts += w * u_riv[i * k + j];
        }
    }

    let ego_car = &grid.cars[ego_idx];
    let riv_car = &grid.cars[rival_idx];
    Ok(NashPitDuelResult {
        session_key: grid.session_key,
        circuit: grid.circuit.clone(),
        decision_lap: grid.decision_lap,
        ego_driver_number,
        ego_driver_code: ego_car.driver_code.clone(),
        rival_driver_number,
        rival_driver_code: riv_car.driver_code.clone(),
        same_team: ego_car.team_name == riv_car.team_name,
        next_compound: next_compound.to_ascii_uppercase(),
        n_rollouts,
        runtime_ms: 0.0,
        candidate_laps: valid_cands.clone(),
        cells,
        nash_ego_weights: nash_p,
        nash_rival_weights: nash_q,
        nash_ego_expected_points: nash_e_pts,
        nash_rival_expected_points: nash_r_pts,
        stackelberg_ego_lap: valid_cands[stack_best_i],
        stackelberg_rival_response_lap: valid_cands[stack_best_j],
        stackelberg_ego_points: stack_best_u,
        stackelberg_prob_ego_ahead: p_ahead[stack_best_i * k + stack_best_j],
        cooperative_ego_lap: valid_cands[coop_best_i],
        cooperative_rival_lap: valid_cands[coop_best_j],
        cooperative_combined_points: coop_best_sum,
    })
}

/// Real-time coupled 20-car Grand Prix outcome forecast from any mid-race lap to checkered flag.
/// All 20 cars run autonomously under the fused ML suite (Kalman pace/wear posterior, ML-2A pit
/// trigger, ML-2B compound choice, ML-3/SC-HAWKES Safety Car hazard, ML-4 overtaking, ML-5 traffic).
pub fn forecast_live_field(
    grid: &SimInitialGrid,
    pert: &SimPerturbation,
    models: Option<&SimSerializedModels>,
    n_rollouts: usize,
    seed: u64,
) -> Result<LiveRaceFieldForecast, String> {
    if n_rollouts == 0 {
        return Err("n_rollouts must be >= 1".to_owned());
    }
    let n_cars = grid.cars.len();
    if n_cars == 0 {
        return Err("grid.cars must not be empty".to_owned());
    }

    let mut models_active = vec![
        "ML-1 Kalman pace".to_owned(),
        "SC-HAWKES timing".to_owned(),
    ];
    if let Some(m) = models {
        if m.pm2.is_some() {
            models_active.push("ML-2A pit trigger".to_owned());
        }
        if m.cm1.is_some() {
            models_active.push("ML-2B compound".to_owned());
        }
        if m.om1.is_some() {
            models_active.push("ML-4 overtaking".to_owned());
        }
        if m.db0.is_some() {
            models_active.push("ML-5 traffic".to_owned());
        }
        if m.sc_hawkes.is_some() {
            models_active.push("SC-HAWKES v2".to_owned());
        }
    }
    if grid.cars.iter().any(|c| c.dnf_rate_per_lap > 0.0) {
        models_active.push("DNF hazard".to_owned());
    }

    // Current live track order & gaps at decision_lap.
    let mut cur_order: Vec<usize> = (0..n_cars).collect();
    cur_order.sort_unstable_by(|&a, &b| {
        grid.cars[a]
            .cum_time_s
            .partial_cmp(&grid.cars[b].cum_time_s)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let min_init_t = grid.cars[cur_order[0]].cum_time_s;
    let leader_code = grid.cars[cur_order[0]].driver_code.clone();
    let mut cur_pos = vec![1usize; n_cars];
    for (p, &c_i) in cur_order.iter().enumerate() {
        cur_pos[c_i] = p + 1;
    }

    let laps_remaining = (grid.total_laps - grid.decision_lap).max(0);

    // Checkered flag (0 laps left): settle directly with unserved & FIA 2-compound penalties.
    if laps_remaining == 0 {
        let mut fin_times = Vec::with_capacity(n_cars);
        for car in &grid.cars {
            let used_two =
                (car.used_soft as i32 + car.used_medium as i32 + car.used_hard as i32) >= 2;
            let used_wet = car.used_wet_ever || compound_code(&car.compound) >= 3;
            let dt_pen = if car.has_unserved_drive_through {
                DRIVE_THROUGH_PENALTY_S
            } else {
                0.0
            };
            let comp_pen = if grid.rainfall == 0 && !used_two && !used_wet {
                FIA_TWO_COMPOUND_PENALTY_S
            } else {
                0.0
            };
            fin_times.push(car.cum_time_s + car.unserved_penalty_s + dt_pen + comp_pen);
        }
        let mut fin_order: Vec<usize> = (0..n_cars).collect();
        fin_order.sort_unstable_by(|&a, &b| {
            fin_times[a]
                .partial_cmp(&fin_times[b])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        let min_fin = fin_times[fin_order[0]];
        let mut drivers = Vec::with_capacity(n_cars);
        for (idx, &c_i) in fin_order.iter().enumerate() {
            let rank = idx + 1;
            let car = &grid.cars[c_i];
            let used_two =
                (car.used_soft as i32 + car.used_medium as i32 + car.used_hard as i32) >= 2;
            let used_wet = car.used_wet_ever || compound_code(&car.compound) >= 3;
            let pw = if rank == 1 { 1.0 } else { 0.0 };
            drivers.push(LiveDriverForecast {
                driver_number: car.driver_number,
                driver_code: car.driver_code.clone(),
                team_name: car.team_name.clone(),
                current_position: cur_pos[c_i],
                current_gap_to_leader_s: (car.cum_time_s - min_init_t).max(0.0),
                compound: car.compound.clone(),
                tyre_age: car.tyre_age,
                stops_completed: car.stops_completed,
                needs_mandatory_stop: grid.rainfall == 0 && !used_two && !used_wet,
                expected_finish_pos: rank as f64,
                p10_finish_pos: rank as f64,
                p50_finish_pos: rank as f64,
                p90_finish_pos: rank as f64,
                expected_points: points_for_rank(rank),
                expected_gap_to_winner_s: (fin_times[c_i] - min_fin).max(0.0),
                expected_stops_remaining: 0.0,
                prob_win: pw,
                prob_podium: if rank <= 3 { 1.0 } else { 0.0 },
                prob_points: if rank <= 10 { 1.0 } else { 0.0 },
                prob_win_green: pw,
                prob_win_sc: pw,
                position_delta_vs_now: (cur_pos[c_i] as f64) - (rank as f64),
            });
        }
        let winner_code = drivers[0].driver_code.clone();
        return Ok(LiveRaceFieldForecast {
            session_key: grid.session_key,
            year: grid.year,
            circuit: grid.circuit.clone(),
            current_lap: grid.decision_lap,
            total_laps: grid.total_laps,
            laps_remaining: 0,
            n_rollouts,
            runtime_ms: 0.0,
            sc_rollout_rate: 0.0,
            models_active,
            leader_code,
            projected_winner_code: winner_code,
            projected_winner_prob: 1.0,
            drivers,
        });
    }

    let default_cal = SimCalibrationParams::default();
    let cal_ref = models.map_or(&default_cal, |m| &m.sim_cal);
    let n_laps = laps_remaining as usize;
    let crn = CrnWorkspace::sample_calibrated(grid, n_rollouts, n_laps, seed, pert, cal_ref);
    let metrics = run_coupled_rollouts_raw(
        grid,
        &crn,
        models,
        0,
        None,
        None,
        None,
        None,
        true,
        grid.total_laps,
        pert,
        true,
        true,
    );

    let nf = n_rollouts as f64;
    let n_sc_rolls = metrics.rollout_had_sc.iter().filter(|&&b| b).count();
    let n_green_rolls = n_rollouts - n_sc_rolls;
    let sc_rollout_rate = (n_sc_rolls as f64) / nf;

    let mut drivers = Vec::with_capacity(n_cars);
    let mut pos_buf = Vec::with_capacity(n_rollouts);

    for c_i in 0..n_cars {
        pos_buf.clear();
        let mut sum_pos = 0.0_f64;
        let mut sum_pts = 0.0_f64;
        let mut sum_gap = 0.0_f64;
        let mut sum_stops = 0.0_f64;
        let mut n_win = 0usize;
        let mut n_pod = 0usize;
        let mut n_pts = 0usize;
        let mut n_win_green = 0usize;
        let mut n_win_sc = 0usize;

        for r in 0..n_rollouts {
            let idx = r * n_cars + c_i;
            let rank = metrics.all_car_positions[idx];
            let had_sc = metrics.rollout_had_sc[r];
            pos_buf.push(rank as f64);
            sum_pos += rank as f64;
            sum_pts += points_for_rank(rank);
            sum_gap += metrics.all_car_gaps_s[idx];
            sum_stops += metrics.all_car_stops_added[idx] as f64;
            if rank == 1 {
                n_win += 1;
                if had_sc {
                    n_win_sc += 1;
                } else {
                    n_win_green += 1;
                }
            }
            if rank <= 3 {
                n_pod += 1;
            }
            if rank <= 10 {
                n_pts += 1;
            }
        }
        pos_buf.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let car = &grid.cars[c_i];
        let used_two =
            (car.used_soft as i32 + car.used_medium as i32 + car.used_hard as i32) >= 2;
        let used_wet = car.used_wet_ever || compound_code(&car.compound) >= 3;
        let prob_win = (n_win as f64) / nf;
        let prob_win_green = if n_green_rolls > 0 {
            (n_win_green as f64) / (n_green_rolls as f64)
        } else {
            prob_win
        };
        let prob_win_sc = if n_sc_rolls > 0 {
            (n_win_sc as f64) / (n_sc_rolls as f64)
        } else {
            prob_win
        };
        let exp_pos = sum_pos / nf;

        drivers.push(LiveDriverForecast {
            driver_number: car.driver_number,
            driver_code: car.driver_code.clone(),
            team_name: car.team_name.clone(),
            current_position: cur_pos[c_i],
            current_gap_to_leader_s: (car.cum_time_s - min_init_t).max(0.0),
            compound: car.compound.clone(),
            tyre_age: car.tyre_age,
            stops_completed: car.stops_completed,
            needs_mandatory_stop: grid.rainfall == 0 && !used_two && !used_wet,
            expected_finish_pos: exp_pos,
            p10_finish_pos: percentile_sorted(&pos_buf, 10.0),
            p50_finish_pos: percentile_sorted(&pos_buf, 50.0),
            p90_finish_pos: percentile_sorted(&pos_buf, 90.0),
            expected_points: sum_pts / nf,
            expected_gap_to_winner_s: sum_gap / nf,
            expected_stops_remaining: sum_stops / nf,
            prob_win,
            prob_podium: (n_pod as f64) / nf,
            prob_points: (n_pts as f64) / nf,
            prob_win_green,
            prob_win_sc,
            position_delta_vs_now: (cur_pos[c_i] as f64) - exp_pos,
        });
    }

    drivers.sort_by(|a, b| {
        a.expected_finish_pos
            .partial_cmp(&b.expected_finish_pos)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.prob_win
                    .partial_cmp(&a.prob_win)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    let winner = drivers
        .iter()
        .max_by(|a, b| {
            a.prob_win
                .partial_cmp(&b.prob_win)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.expected_finish_pos
                        .partial_cmp(&a.expected_finish_pos)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        })
        .unwrap_or(&drivers[0]);

    Ok(LiveRaceFieldForecast {
        session_key: grid.session_key,
        year: grid.year,
        circuit: grid.circuit.clone(),
        current_lap: grid.decision_lap,
        total_laps: grid.total_laps,
        laps_remaining,
        n_rollouts,
        runtime_ms: 0.0,
        sc_rollout_rate,
        models_active,
        leader_code,
        projected_winner_code: winner.driver_code.clone(),
        projected_winner_prob: winner.prob_win,
        drivers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SimCarInitialState;

    fn sample_grid(total_laps: i32, decision_lap: i32, rainfall: i32) -> SimInitialGrid {
        let mut cars = Vec::new();
        for i in 0..20 {
            let dn = (i + 1) as u16;
            cars.push(SimCarInitialState {
                driver_number: dn,
                driver_code: format!("D{dn:02}"),
                team_name: format!("Team{}", i / 2),
                lap_number: decision_lap,
                cum_time_s: (i as f64) * 1.4,
                compound: if rainfall == 1 {
                    "INTERMEDIATE".to_owned()
                } else {
                    "MEDIUM".to_owned()
                },
                tyre_age: 10,
                stint_number: 1,
                stops_completed: 0,
                used_soft: false,
                used_medium: rainfall == 0,
                used_hard: false,
                used_wet_ever: rainfall == 1,
                start_compound: if rainfall == 1 {
                    "INTERMEDIATE".to_owned()
                } else {
                    "MEDIUM".to_owned()
                },
                alpha_mean: 91.5 + (i as f64) * 0.12,
                alpha_std: 0.35,
                beta_mean: 0.07,
                beta_std: 0.02,
                alpha_beta_cov: -0.004,
                unserved_penalty_s: 0.0,
                has_unserved_drive_through: false,
                st_speed_kph: 318.0,
                pace_drop_last_3: 0.1,
                stuck_in_traffic_laps: 0,
                last_pit_lap: -99,
                latent_pace_s: None,
                dnf_rate_per_lap: 0.0,
                rem_new_soft: 1,
                rem_new_medium: 1,
                rem_new_hard: 1,
            });
        }
        let mut offsets = BTreeMap::new();
        offsets.insert("SOFT".to_owned(), -0.35);
        offsets.insert("MEDIUM".to_owned(), 0.0);
        offsets.insert("HARD".to_owned(), 0.35);
        let mut s_mean = BTreeMap::new();
        s_mean.insert("SOFT".to_owned(), 0.11);
        s_mean.insert("MEDIUM".to_owned(), 0.07);
        s_mean.insert("HARD".to_owned(), 0.045);
        let mut s_std = BTreeMap::new();
        s_std.insert("SOFT".to_owned(), 0.03);
        s_std.insert("MEDIUM".to_owned(), 0.02);
        s_std.insert("HARD".to_owned(), 0.015);

        SimInitialGrid {
            session_key: 10014,
            year: 2025,
            circuit: "Sakhir".to_owned(),
            decision_lap,
            total_laps,
            track_temp: 32.0,
            rainfall,
            is_neutralized_now: false,
            laps_since_neutralized: 0,
            circuit_overtake_rate: 0.14,
            circuit_sc_rate: 0.03,
            pit_lane_loss_s: 22.0,
            out_lap_penalty_s: 1.8,
            pit_stop_std_s: 0.6,
            out_lap_penalty_std_s: 0.5,
            fuel_burn_s_per_lap: 0.06,
            obs_std_s: 0.30,
            sc_base_per_lap: 0.025,
            wet_to_dry_pace_gain_s: -4.0,
            field_hard_pit_share: 0.50,
            field_medium_pit_share: 0.35,
            compound_offset_vs_medium: offsets,
            pooled_compound_slope_mean: s_mean,
            pooled_compound_slope_std: s_std,
            prev_sc_count: 0,
            laps_since_sc: None,
            rain_transition_prob: 0.0,
            dry_transition_prob: 0.03,
            viable_laps_dry: [22.0, 32.0, 42.0],
            wetness_state: if rainfall > 0 { 2 } else { 0 },
            wet_trans_matrix: [
                [0.996, 0.003, 0.001],
                [0.140, 0.780, 0.080],
                [0.015, 0.095, 0.890],
            ],
            neural_sc_lap_hazards: Vec::new(),
            cars,
        }
    }

    #[test]
    fn crn_determinism_and_probability_conservation() {
        let grid = sample_grid(57, 11, 0);
        let cands = vec![Some(13), Some(15), Some(17), Some(19)];
        let c1 = sweep_pit_window(
            &grid,
            1,
            &cands,
            "HARD",
            Some(15),
            &SimPerturbation::default(),
            None,
            200,
            42,
            true,
        )
        .expect("sweep ok");
        let c2 = sweep_pit_window(
            &grid,
            1,
            &cands,
            "HARD",
            Some(15),
            &SimPerturbation::default(),
            None,
            200,
            42,
            true,
        )
        .expect("repeat sweep ok");
        assert_eq!(c1.best_pit_lap, c2.best_pit_lap);
        assert_eq!(c1.sensitivity.len(), 5);
        for opt in &c1.options {
            let p_sum: f64 = opt.finish_pos_probs.values().sum();
            assert!((p_sum - 1.0).abs() < 1e-6);
            assert!(opt.expected_finish_pos >= 1.0 && opt.expected_finish_pos <= 20.0);
        }
    }

    #[test]
    fn joint_strategy_respects_fia_two_compound_rule() {
        let grid = sample_grid(57, 11, 0);
        let opts = sweep_joint_strategies(
            &grid,
            1,
            &[15, 20],
            &["MEDIUM".to_owned(), "HARD".to_owned()],
            Some(&[35, 42]),
            Some(&["MEDIUM".to_owned(), "HARD".to_owned()]),
            &SimPerturbation::default(),
            None,
            120,
            7,
            10,
        )
        .expect("joint sweep ok");
        assert!(!opts.is_empty());
        assert!(!opts.iter().any(|o| o.stop2_lap.is_none() && o.stop1_compound == "MEDIUM"));
        assert!(!opts.iter().any(|o| {
            o.stop2_lap.is_some()
                && o.stop1_compound == "MEDIUM"
                && o.stop2_compound.as_deref() == Some("MEDIUM")
        }));
    }

    #[test]
    fn wet_to_dry_crossover_stays_finite() {
        let grid = sample_grid(52, 39, 0);
        let wet_grid = {
            let mut g = grid;
            for c in &mut g.cars {
                c.compound = "INTERMEDIATE".to_owned();
                c.start_compound = "INTERMEDIATE".to_owned();
                c.tyre_age = 24;
                c.beta_mean = -0.14;
                c.used_medium = false;
            }
            g
        };
        let act = TargetPitAction {
            driver_number: 1,
            pit_lap: Some(44),
            next_compound: Some("MEDIUM".to_owned()),
            label: "SIMULATED_COUNTERFACTUAL".to_owned(),
        };
        let s = simulate_action(&wet_grid, &act, &SimPerturbation::default(), None, 100, 19)
            .expect("wet crossover ok");
        assert!(s.expected_finish_pos.is_finite());
        assert!(s.expected_finish_pos >= 1.0 && s.expected_finish_pos <= 20.0);
    }

    #[test]
    fn nash_pit_duel_solver_is_deterministic_and_normalized() {
        let grid = sample_grid(57, 11, 0);
        let cands = vec![Some(13), Some(15), Some(17)];
        let d1 = solve_nash_pit_duel(
            &grid,
            1,
            2,
            &cands,
            "HARD",
            &SimPerturbation::default(),
            None,
            120,
            42,
        )
        .expect("nash duel ok");
        let d2 = solve_nash_pit_duel(
            &grid,
            1,
            2,
            &cands,
            "HARD",
            &SimPerturbation::default(),
            None,
            120,
            42,
        )
        .expect("repeat nash duel ok");
        assert_eq!(d1.cells.len(), 9);
        assert_eq!(d1.stackelberg_ego_lap, d2.stackelberg_ego_lap);
        let sp: f64 = d1.nash_ego_weights.iter().sum();
        let sq: f64 = d1.nash_rival_weights.iter().sum();
        assert!((sp - 1.0).abs() < 1e-6);
        assert!((sq - 1.0).abs() < 1e-6);
        assert!(d1.same_team);
        assert!(d1.cooperative_combined_points > 0.0);
    }

    #[test]
    fn live_field_forecast_conserves_probabilities_and_splits_sc() {
        let grid = sample_grid(57, 15, 0);
        let fc1 = forecast_live_field(&grid, &SimPerturbation::default(), None, 200, 42)
            .expect("live field forecast ok");
        let fc2 = forecast_live_field(&grid, &SimPerturbation::default(), None, 200, 42)
            .expect("repeat live field forecast ok");
        assert_eq!(fc1.drivers.len(), 20);
        assert_eq!(fc1.projected_winner_code, fc2.projected_winner_code);
        let sum_win: f64 = fc1.drivers.iter().map(|d| d.prob_win).sum();
        let sum_pod: f64 = fc1.drivers.iter().map(|d| d.prob_podium).sum();
        let sum_pts: f64 = fc1.drivers.iter().map(|d| d.prob_points).sum();
        assert!((sum_win - 1.0).abs() < 1e-6);
        assert!((sum_pod - 3.0).abs() < 1e-6);
        assert!((sum_pts - 10.0).abs() < 1e-6);
        for d in &fc1.drivers {
            assert!(d.prob_win_green >= 0.0 && d.prob_win_green <= 1.0);
            assert!(d.prob_win_sc >= 0.0 && d.prob_win_sc <= 1.0);
            assert!(d.expected_stops_remaining >= 0.0);
        }

        // Checkered flag (0 laps remaining) settles cleanly to exact final classification
        let final_grid = sample_grid(57, 57, 0);
        let fin = forecast_live_field(&final_grid, &SimPerturbation::default(), None, 100, 42)
            .expect("final lap forecast ok");
        assert_eq!(fin.laps_remaining, 0);
        assert!((fin.projected_winner_prob - 1.0).abs() < 1e-6);
    }
}
