use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SimCarInitialState {
    pub driver_number: u16,
    pub driver_code: String,
    pub team_name: String,
    pub lap_number: i32,
    pub cum_time_s: f64,
    pub compound: String,
    pub tyre_age: i32,
    pub stint_number: i32,
    pub stops_completed: i32,
    pub used_soft: bool,
    pub used_medium: bool,
    pub used_hard: bool,
    #[serde(default)]
    pub used_wet_ever: bool,
    pub start_compound: String,
    pub alpha_mean: f64,
    pub alpha_std: f64,
    pub beta_mean: f64,
    pub beta_std: f64,
    pub alpha_beta_cov: f64,
    pub unserved_penalty_s: f64,
    #[serde(default)]
    pub has_unserved_drive_through: bool,
    #[serde(default = "default_st_speed")]
    pub st_speed_kph: f64,
    #[serde(default)]
    pub pace_drop_last_3: f64,
    #[serde(default)]
    pub stuck_in_traffic_laps: i32,
    #[serde(default = "default_last_pit_lap")]
    pub last_pit_lap: i32,
    #[serde(default)]
    pub latent_pace_s: Option<f64>,
    #[serde(default)]
    pub dnf_rate_per_lap: f64,
    #[serde(default = "default_one_i32")]
    pub rem_new_soft: i32,
    #[serde(default = "default_one_i32")]
    pub rem_new_medium: i32,
    #[serde(default = "default_one_i32")]
    pub rem_new_hard: i32,
}

fn default_st_speed() -> f64 {
    315.0
}

fn default_last_pit_lap() -> i32 {
    -99
}

fn default_one_i32() -> i32 {
    1
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SimInitialGrid {
    pub session_key: i64,
    pub year: i32,
    pub circuit: String,
    pub decision_lap: i32,
    pub total_laps: i32,
    pub track_temp: f64,
    pub rainfall: i32,
    #[serde(default)]
    pub is_neutralized_now: bool,
    #[serde(default)]
    pub laps_since_neutralized: i32,
    #[serde(default = "default_overtake_rate")]
    pub circuit_overtake_rate: f64,
    #[serde(default = "default_sc_rate")]
    pub circuit_sc_rate: f64,
    pub pit_lane_loss_s: f64,
    pub out_lap_penalty_s: f64,
    pub pit_stop_std_s: f64,
    pub out_lap_penalty_std_s: f64,
    pub fuel_burn_s_per_lap: f64,
    pub obs_std_s: f64,
    #[serde(default = "default_sc_base")]
    pub sc_base_per_lap: f64,
    #[serde(default = "default_wet_to_dry")]
    pub wet_to_dry_pace_gain_s: f64,
    #[serde(default = "default_hard_share")]
    pub field_hard_pit_share: f64,
    #[serde(default = "default_med_share")]
    pub field_medium_pit_share: f64,
    pub compound_offset_vs_medium: BTreeMap<String, f64>,
    pub pooled_compound_slope_mean: BTreeMap<String, f64>,
    pub pooled_compound_slope_std: BTreeMap<String, f64>,
    #[serde(default)]
    pub prev_sc_count: i32,
    #[serde(default)]
    pub laps_since_sc: Option<i32>,
    #[serde(default)]
    pub rain_transition_prob: f64,
    #[serde(default = "default_dry_trans")]
    pub dry_transition_prob: f64,
    #[serde(default = "default_viable_laps")]
    pub viable_laps_dry: [f64; 3],
    #[serde(default)]
    pub wetness_state: i32,
    #[serde(default = "default_wet_trans_matrix")]
    pub wet_trans_matrix: [[f64; 3]; 3],
    #[serde(default)]
    pub neural_sc_lap_hazards: Vec<f64>,
    pub cars: Vec<SimCarInitialState>,
}

fn default_dry_trans() -> f64 {
    0.03
}

fn default_viable_laps() -> [f64; 3] {
    [22.0, 32.0, 42.0]
}

fn default_wet_trans_matrix() -> [[f64; 3]; 3] {
    [
        [0.996, 0.003, 0.001],
        [0.140, 0.780, 0.080],
        [0.015, 0.095, 0.890],
    ]
}

fn default_overtake_rate() -> f64 {
    0.08
}
fn default_sc_rate() -> f64 {
    0.03
}
fn default_sc_base() -> f64 {
    0.025
}
fn default_wet_to_dry() -> f64 {
    -4.0
}
fn default_hard_share() -> f64 {
    0.50
}
fn default_med_share() -> f64 {
    0.35
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TargetPitAction {
    pub driver_number: u16,
    #[serde(default)]
    pub pit_lap: Option<i32>,
    #[serde(default)]
    pub next_compound: Option<String>,
    #[serde(default = "default_action_label")]
    pub label: String,
}

fn default_action_label() -> String {
    "SIMULATED_COUNTERFACTUAL".to_owned()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SimPerturbation {
    #[serde(default)]
    pub compound_offset_shift_s: f64,
    #[serde(default = "default_one")]
    pub sc_hazard_multiplier: f64,
    #[serde(default = "default_one")]
    pub rival_pit_multiplier: f64,
    #[serde(default = "default_one")]
    pub stop_std_multiplier: f64,
}

fn default_one() -> f64 {
    1.0
}

impl Default for SimPerturbation {
    fn default() -> Self {
        Self {
            compound_offset_shift_s: 0.0,
            sc_hazard_multiplier: 1.0,
            rival_pit_multiplier: 1.0,
            stop_std_multiplier: 1.0,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SimRolloutSummary {
    pub driver_number: u16,
    pub driver_code: String,
    pub action_label: String,
    pub candidate_pit_lap: Option<i32>,
    pub next_compound: Option<String>,
    pub n_rollouts: usize,
    pub horizon_end_lap: i32,
    pub runtime_ms: f64,
    pub expected_finish_pos: f64,
    pub p10_finish_pos: f64,
    pub p50_finish_pos: f64,
    pub p90_finish_pos: f64,
    pub expected_points: f64,
    pub prob_win: f64,
    pub prob_podium: f64,
    pub prob_points: f64,
    pub finish_pos_probs: BTreeMap<usize, f64>,
    pub expected_gap_to_winner_s: f64,
    pub expected_traffic_delay_s: f64,
    pub prob_sc_pit_discount: f64,
    pub rival_cover_rate: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SensitivityEntry {
    pub perturbation: String,
    pub best_pit_lap: Option<i32>,
    pub best_expected_points: f64,
    pub delta_best_points_vs_baseline: f64,
    pub optimal_lap_shift: i32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PitWindowRegretCurve {
    pub session_key: i64,
    pub year: i32,
    pub circuit: String,
    pub driver_number: u16,
    pub driver_code: String,
    pub decision_lap: i32,
    pub actual_pit_lap: Option<i32>,
    pub horizon_end_lap: i32,
    pub n_rollouts: usize,
    pub best_pit_lap: Option<i32>,
    pub best_expected_points: f64,
    pub options: Vec<SimRolloutSummary>,
    pub regret_points_by_option: Vec<f64>,
    pub prob_better_pos_than_actual_by_option: Vec<f64>,
    pub sensitivity: Vec<SensitivityEntry>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct JointStrategyOption {
    pub plan_label: String,
    pub stop1_lap: i32,
    pub stop1_compound: String,
    pub stop2_lap: Option<i32>,
    pub stop2_compound: Option<String>,
    pub expected_finish_pos: f64,
    pub expected_points: f64,
    pub prob_podium: f64,
    pub expected_traffic_delay_s: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NashDuelCell {
    pub ego_pit_lap: Option<i32>,
    pub rival_pit_lap: Option<i32>,
    pub ego_expected_points: f64,
    pub rival_expected_points: f64,
    pub combined_points: f64,
    pub ego_expected_pos: f64,
    pub rival_expected_pos: f64,
    pub prob_ego_ahead: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NashPitDuelResult {
    pub session_key: i64,
    pub circuit: String,
    pub decision_lap: i32,
    pub ego_driver_number: u16,
    pub ego_driver_code: String,
    pub rival_driver_number: u16,
    pub rival_driver_code: String,
    pub same_team: bool,
    pub next_compound: String,
    pub n_rollouts: usize,
    pub runtime_ms: f64,
    pub candidate_laps: Vec<Option<i32>>,
    pub cells: Vec<NashDuelCell>,
    pub nash_ego_weights: Vec<f64>,
    pub nash_rival_weights: Vec<f64>,
    pub nash_ego_expected_points: f64,
    pub nash_rival_expected_points: f64,
    pub stackelberg_ego_lap: Option<i32>,
    pub stackelberg_rival_response_lap: Option<i32>,
    pub stackelberg_ego_points: f64,
    pub stackelberg_prob_ego_ahead: f64,
    pub cooperative_ego_lap: Option<i32>,
    pub cooperative_rival_lap: Option<i32>,
    pub cooperative_combined_points: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LiveDriverForecast {
    pub driver_number: u16,
    pub driver_code: String,
    pub team_name: String,
    pub current_position: usize,
    pub current_gap_to_leader_s: f64,
    pub compound: String,
    pub tyre_age: i32,
    pub stops_completed: i32,
    pub needs_mandatory_stop: bool,
    pub expected_finish_pos: f64,
    pub p10_finish_pos: f64,
    pub p50_finish_pos: f64,
    pub p90_finish_pos: f64,
    pub expected_points: f64,
    pub expected_gap_to_winner_s: f64,
    pub expected_stops_remaining: f64,
    pub prob_win: f64,
    pub prob_podium: f64,
    pub prob_points: f64,
    pub prob_win_green: f64,
    pub prob_win_sc: f64,
    pub position_delta_vs_now: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LiveRaceFieldForecast {
    pub session_key: i64,
    pub year: i32,
    pub circuit: String,
    pub current_lap: i32,
    pub total_laps: i32,
    pub laps_remaining: i32,
    pub n_rollouts: usize,
    pub runtime_ms: f64,
    pub sc_rollout_rate: f64,
    pub models_active: Vec<String>,
    pub leader_code: String,
    pub projected_winner_code: String,
    pub projected_winner_prob: f64,
    pub drivers: Vec<LiveDriverForecast>,
}

pub fn compound_code(name: &str) -> i32 {
    match name.to_ascii_uppercase().as_str() {
        "SOFT" => 0,
        "MEDIUM" => 1,
        "HARD" => 2,
        "INTERMEDIATE" => 3,
        "WET" => 4,
        _ => 1,
    }
}
