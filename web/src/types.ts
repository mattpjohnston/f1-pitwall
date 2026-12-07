export type TrackStatus = "GREEN" | "YELLOW" | "SC" | "VSC" | "RED";
export type DryCompound = "SOFT" | "MEDIUM" | "HARD";
export type CameraMode = "3d" | "chase" | "top";
export type ViewMode = "broadcast" | "engineer";
export type NavSection = "replay" | "learn";

export interface BenchmarkCardMetric {
  model_id: string;
  task: string;
  split_2025: string;
  split_2026: string;
  verdict: string;
}

export interface CaseStudyIndexEntry {
  slug: string;
  title: string;
  subtitle: string;
  narrative_tag: string;
  filename: string;
  year: number;
  circuit: string;
  target_driver_code: string;
}

export interface BenchmarkManifestBundle {
  schema_version: string;
  n_races_train: number;
  n_races_2025: number;
  n_races_2026: number;
  sim20_1000_rollouts_median_ms: number;
  models: BenchmarkCardMetric[];
  case_studies: CaseStudyIndexEntry[];
}

export interface LapTimelineCarFrame {
  driver_number: number;
  driver_code: string;
  team_name: string;
  live_position: number;
  pit_corrected_position: number;
  stops_completed: number;
  compound: string;
  tyre_age: number;
  gap_to_leader_s: number;
  unserved_penalty_s: number;
  has_unserved_drive_through: boolean;
  deg_slope_mean: number | null;
  pred_lap_h1_s: number | null;
  pred_lap_h5_s: number | null;
  pred_lap_h5_hw80_s: number | null;
  pit_next_lap_prob: number | null;
}

export interface LapTimelineFrame {
  lap_number: number;
  track_status: TrackStatus;
  track_temp: number;
  rainfall: number;
  sc_hazard_next5: number | null;
  cars: LapTimelineCarFrame[];
}

export interface ScoredExAnteLapPoint {
  issue_lap: number;
  target_lap: number;
  compound: string;
  actual_lap_s: number;
  m1_pred_s: number;
  hybrid_pred_s: number;
  aci_lo80_s: number;
  aci_hi80_s: number;
  inside_80: boolean;
}

export interface KeyRaceEvent {
  lap_number: number;
  kind: "PENALTY" | "SAFETY_CAR" | "PIT_STOP";
  label: string;
}

export interface SimRolloutSummary {
  driver_number: number;
  driver_code: string;
  action_label: "ACTUAL_PIT_LAP_SIMULATED" | "SIMULATED_COUNTERFACTUAL";
  candidate_pit_lap: number | null;
  next_compound: DryCompound | null;
  n_rollouts: number;
  horizon_end_lap: number;
  runtime_ms: number;
  expected_finish_pos: number;
  p10_finish_pos: number;
  p50_finish_pos: number;
  p90_finish_pos: number;
  expected_points: number;
  prob_win: number;
  prob_podium: number;
  prob_points: number;
  finish_pos_probs: Record<string, number>;
  expected_gap_to_winner_s: number;
  expected_traffic_delay_s: number;
  prob_sc_pit_discount: number;
  rival_cover_rate: number;
}

export interface SensitivityEntry {
  perturbation: string;
  best_pit_lap: number | null;
  best_expected_points: number;
  delta_best_points_vs_baseline: number;
  optimal_lap_shift: number;
}

export interface PitWindowRegretCurve {
  session_key: number;
  year: number;
  circuit: string;
  driver_number: number;
  driver_code: string;
  decision_lap: number;
  actual_pit_lap: number | null;
  horizon_end_lap: number;
  n_rollouts: number;
  best_pit_lap: number | null;
  best_expected_points: number;
  options: SimRolloutSummary[];
  regret_points_by_option: number[];
  prob_better_pos_than_actual_by_option: number[];
  sensitivity: SensitivityEntry[];
}

export interface JointStrategyOption {
  plan_label: string;
  stop1_lap: number;
  stop1_compound: DryCompound;
  stop2_lap: number | null;
  stop2_compound: DryCompound | null;
  expected_finish_pos: number;
  expected_points: number;
  prob_podium: number;
  expected_traffic_delay_s: number;
}

export interface SimCarInitialState {
  driver_number: number;
  driver_code: string;
  team_name: string;
  lap_number: number;
  cum_time_s: number;
  compound: string;
  tyre_age: number;
  stint_number: number;
  stops_completed: number;
  used_soft: boolean;
  used_medium: boolean;
  used_hard: boolean;
  used_wet_ever?: boolean;
  start_compound: string;
  alpha_mean: number;
  alpha_std: number;
  beta_mean: number;
  beta_std: number;
  alpha_beta_cov: number;
  unserved_penalty_s: number;
  has_unserved_drive_through: boolean;
  st_speed_kph: number;
  pace_drop_last_3: number;
  stuck_in_traffic_laps: number;
  last_pit_lap: number;
}

export interface SimInitialGrid {
  session_key: number;
  year: number;
  circuit: string;
  decision_lap: number;
  total_laps: number;
  track_temp: number;
  rainfall: number;
  is_neutralized_now: boolean;
  laps_since_neutralized: number;
  circuit_overtake_rate: number;
  circuit_sc_rate: number;
  pit_lane_loss_s: number;
  out_lap_penalty_s: number;
  pit_stop_std_s: number;
  out_lap_penalty_std_s: number;
  fuel_burn_s_per_lap: number;
  obs_std_s: number;
  sc_base_per_lap: number;
  wet_to_dry_pace_gain_s: number;
  field_hard_pit_share: number;
  field_medium_pit_share: number;
  compound_offset_vs_medium: Record<string, number>;
  pooled_compound_slope_mean: Record<string, number>;
  pooled_compound_slope_std: Record<string, number>;
  cars: SimCarInitialState[];
}

export interface SimPerturbation {
  compound_offset_shift_s: number;
  sc_hazard_multiplier: number;
  rival_pit_multiplier: number;
  stop_std_multiplier: number;
}

export interface CaseStudyAuditBundle {
  schema_version: string;
  slug: string;
  title: string;
  subtitle: string;
  narrative_tag: string;
  session_key: number;
  year: number;
  circuit: string;
  total_laps: number;
  has_rain: boolean;
  target_driver_number: number;
  target_driver_code: string;
  target_team_name: string;
  decision_lap: number;
  actual_pit_lap: number;
  actual_finish_position: number;
  scored_section_tag: "SCORED_EX_ANTE_VS_ACTUAL";
  scored_target_h5: ScoredExAnteLapPoint[];
  scored_h5_summary: Record<string, number>;
  simulated_section_tag: "SIMULATED_COUNTERFACTUAL_NOT_OBSERVED";
  regret_curve: PitWindowRegretCurve;
  joint_strategy_options: JointStrategyOption[];
  sim_grid: SimInitialGrid | null;
  lap_timeline: LapTimelineFrame[];
  key_events: KeyRaceEvent[];
}

export interface NashDuelCell {
  ego_pit_lap: number | null;
  rival_pit_lap: number | null;
  ego_expected_points: number;
  rival_expected_points: number;
  combined_points: number;
  ego_expected_pos: number;
  rival_expected_pos: number;
  prob_ego_ahead: number;
}

export interface NashPitDuelResult {
  session_key: number;
  circuit: string;
  decision_lap: number;
  ego_driver_number: number;
  ego_driver_code: string;
  rival_driver_number: number;
  rival_driver_code: string;
  same_team: boolean;
  next_compound: string;
  n_rollouts: number;
  runtime_ms: number;
  candidate_laps: (number | null)[];
  cells: NashDuelCell[];
  nash_ego_weights: number[];
  nash_rival_weights: number[];
  nash_ego_expected_points: number;
  nash_rival_expected_points: number;
  stackelberg_ego_lap: number | null;
  stackelberg_rival_response_lap: number | null;
  stackelberg_ego_points: number;
  stackelberg_prob_ego_ahead: number;
  cooperative_ego_lap: number | null;
  cooperative_rival_lap: number | null;
  cooperative_combined_points: number;
}

export interface GpsTrackPoint {
  s_norm: number;
  x: number;
  y: number;
  z: number;
  elevation_m: number;
  curvature: number;
}

export interface TrackEvolutionPoint {
  elapsed_min: number;
  track_temp_c: number;
  evo_delta_s: number;
  segment: string;
}

export interface TrackEvolutionReport {
  slope_s_per_min: number;
  temp_coef_s_per_c: number;
  total_session_gain_s: number;
  n_clean_laps: number;
  holdout_q3_rmse_s: number;
  naive_zero_evo_q3_rmse_s: number;
  curve: TrackEvolutionPoint[];
}

export interface ReleaseWindowSlot {
  release_offset_s: number;
  clean_air_score: number;
  min_gap_ahead_s: number;
  impeding_risk: number;
  dirty_air_loss_s: number;
  track_evo_gain_s: number;
  net_delta_s: number;
}

export interface RivalTrafficBubble {
  driver_number: number;
  driver_code: string;
  team_name: string;
  phase_norm: number;
  mode: "PUSH" | "OUT_LAP" | "COOL_DOWN" | string;
  gap_to_ego_s: number;
}

export interface ReleaseWindowReport {
  reference_lap_s: number;
  optimal_release_offset_s: number;
  optimal_clean_air_score: number;
  optimal_net_delta_s: number;
  slots: ReleaseWindowSlot[];
  rival_bubbles: RivalTrafficBubble[];
}

export interface QualiDriverStanding {
  position: number;
  driver_number: number;
  driver_code: string;
  team_name: string;
  best_lap_s: number;
  gap_to_pole_s: number;
  q1_best_s: number | null;
  q2_best_s: number | null;
  q3_best_s: number | null;
  soft_sets_used: number;
  prob_advance_q2: number;
  prob_advance_q3: number;
  prob_pole: number;
  tyre_advice: string;
}

export interface CutoffForecastReport {
  pole_lap_s: number;
  q1_cutoff_p15_s: number;
  q2_cutoff_p10_s: number;
  predicted_final_q3_evolution_s: number;
  standings: QualiDriverStanding[];
}

export interface TelemetrySamplePoint {
  s_norm: number;
  dist_m: number;
  speed_a: number;
  speed_b: number;
  throttle_a: number;
  throttle_b: number;
  brake_a: number;
  brake_b: number;
  gear_a: number;
  gear_b: number;
  drs_a: number;
  drs_b: number;
  delta_t_s: number;
}

export interface MiniSectorDelta {
  sector_idx: number;
  s_start: number;
  s_end: number;
  delta_s: number;
  winner: "A" | "B" | "EVEN" | string;
  avg_speed_a_kph: number;
  avg_speed_b_kph: number;
}

export interface CornerDiagnostic {
  corner_index: number;
  s_norm: number;
  entry_speed_a_kph: number;
  entry_speed_b_kph: number;
  apex_speed_a_kph: number;
  apex_speed_b_kph: number;
  apex_delta_kph: number;
  braking_point_delta_m: number;
  corner_time_delta_s: number;
}

export interface TelemetryComparisonReport {
  driver_a_code: string;
  driver_a_team: string;
  driver_a_lap_s: number;
  driver_b_code: string;
  driver_b_team: string;
  driver_b_lap_s: number;
  lap_delta_s: number;
  track_length_m: number;
  full_throttle_pct_a: number;
  full_throttle_pct_b: number;
  top_speed_a_kph: number;
  top_speed_b_kph: number;
  samples: TelemetrySamplePoint[];
  mini_sectors: MiniSectorDelta[];
  corners: CornerDiagnostic[];
}

export interface QualifyingIntelligenceBundle {
  slug: string;
  session_key: number;
  year: number;
  circuit: string;
  gps_spline: GpsTrackPoint[];
  track_evolution: TrackEvolutionReport;
  release_window: ReleaseWindowReport;
  cutoffs: CutoffForecastReport;
  telemetry_comparison: TelemetryComparisonReport | null;
}

export interface CopilotToolReceipt {
  tool_name: string;
  runtime_ms: number;
  inputs: Record<string, string | number | boolean | null>;
  outputs: Record<string, string | number | boolean | null>;
}

export interface CopilotResponse {
  intent: string;
  headline: string;
  recommendation_badge: string;
  answer: string;
  tool_receipts: CopilotToolReceipt[];
}

export type PitWallMode = "replay" | "live";
export type WeekendSessionKind = "practice" | "qualifying" | "prerace" | "race";

export interface LapHazardPoint {
  lap: number;
  per_lap_prob: number;
  first_arrival_prob: number;
  cum_prob_by_lap: number;
}

export interface SafetyCarForecast {
  circuit: string;
  current_lap: number;
  total_laps: number;
  prev_sc_count: number;
  laps_since_last_sc: number | null;
  rainfall: number;
  circuit_prior_rate: number;
  prob_any_remaining: number;
  prob_next_5_laps: number;
  expected_remaining_sc: number;
  most_likely_lap: number | null;
  median_next_lap: number | null;
  expected_next_lap: number | null;
  lap_profile: LapHazardPoint[];
}

export interface SCTimingModelBundle {
  global_lap_rate: number;
  circuit_sc_rates: Record<string, number>;
  feature_names: string[];
  scaler_mean: number[];
  scaler_scale: number[];
  coef: number[];
  intercept: number;
  restart_decay_tau: number;
}

export interface PreRaceDriverForecast {
  grid_position: number;
  driver_number: number;
  driver_code: string;
  team_name: string;
  start_compound: string;
  fp2_long_run_pace_s: number | null;
  fp2_wear_slope_s: number;
  expected_finish_pos: number;
  expected_points: number;
  prob_win: number;
  prob_podium: number;
  prob_points: number;
  p10_finish_pos: number;
  p50_finish_pos: number;
  p90_finish_pos: number;
  grid_delta: number;
}

export interface PreRaceSimulationBundle {
  slug: string;
  year: number;
  circuit: string;
  total_laps: number;
  data_source_label: string;
  n_rollouts: number;
  runtime_ms: number;
  pole_driver_code: string;
  sc_forecast: SafetyCarForecast;
  driver_forecasts: PreRaceDriverForecast[];
  pole_strategies: JointStrategyOption[];
  prerace_grid: SimInitialGrid;
}

export interface LiveDriverForecast {
  driver_number: number;
  driver_code: string;
  team_name: string;
  current_position: number;
  current_gap_to_leader_s: number;
  compound: string;
  tyre_age: number;
  stops_completed: number;
  needs_mandatory_stop: boolean;
  expected_finish_pos: number;
  p10_finish_pos: number;
  p50_finish_pos: number;
  p90_finish_pos: number;
  expected_points: number;
  expected_gap_to_winner_s: number;
  expected_stops_remaining: number;
  prob_win: number;
  prob_podium: number;
  prob_points: number;
  prob_win_green: number;
  prob_win_sc: number;
  position_delta_vs_now: number;
}

export interface LiveRaceFieldForecast {
  session_key: number;
  year: number;
  circuit: string;
  current_lap: number;
  total_laps: number;
  laps_remaining: number;
  n_rollouts: number;
  runtime_ms: number;
  sc_rollout_rate: number;
  models_active: string[];
  leader_code: string;
  projected_winner_code: string;
  projected_winner_prob: number;
  drivers: LiveDriverForecast[];
}

export interface LiveWinTimelinePoint {
  lap: number;
  winProbs: Record<string, number>;
}

export interface PracticeStandingRow {
  position: number;
  driver_number: number;
  driver_code: string;
  team_name: string;
  best_lap_s: number;
  gap_to_best_s: number;
  best_compound: string;
  laps_completed: number;
  best_s1_s: number | null;
  best_s2_s: number | null;
  best_s3_s: number | null;
  top_speed_kph: number | null;
  long_run_pace_s: number | null;
  long_run_compound: string | null;
  long_run_deg_s_per_lap: number | null;
}

export interface PracticeLongRunStint {
  driver_number: number;
  driver_code: string;
  team_name: string;
  compound: string;
  stint_laps: number;
  mean_lap_s: number;
  deg_slope_s_per_lap: number;
  fuel_adj_pace_s: number;
}

export interface PracticeCompoundSummary {
  compound: string;
  n_long_stints: number;
  median_long_run_pace_s: number;
  median_deg_s_per_lap: number;
}

export interface PracticeTimelineFrame {
  elapsed_min: number;
  active_cars: number;
  leader_code: string;
  leader_lap_s: number;
  standings: PracticeStandingRow[];
}

export interface PracticeIntelligenceBundle {
  slug: string;
  session_key: number;
  session_name: string;
  year: number;
  circuit: string;
  duration_min: number;
  standings: PracticeStandingRow[];
  long_runs: PracticeLongRunStint[];
  compound_summary: PracticeCompoundSummary[];
  timeline: PracticeTimelineFrame[];
}

export type IncidentScenarioId =
  | "baseline"
  | "sc_now"
  | "rival_boxes_now"
  | "slow_stop"
  | "deg_spike";

export interface LiveSessionInfo {
  session_key: number;
  year: number;
  circuit: string;
  country: string;
  session_name: string;
  session_type: string;
  session_category?: WeekendSessionKind;
  date_start: string;
  date_end: string | null;
  scheduled_laps: number;
}

export interface LiveStatusResponse {
  state: "live_active" | "live_auth_required" | "idle" | "offline";
  checked_at_utc: string;
  openf1_authenticated: boolean;
  message: string;
  active_session: LiveSessionInfo | null;
  next_session: LiveSessionInfo | null;
  latest_completed_session: LiveSessionInfo | null;
  poll_interval_s: number;
}

export interface LiveAlert {
  id: string;
  lap: number;
  severity: "critical" | "warn" | "info";
  tag: string;
  message: string;
}

export interface RejoinProjection {
  projectedPosition: number;
  carAheadCode: string | null;
  gapToCarAheadS: number | null;
  carBehindCode: string | null;
  gapToCarBehindS: number | null;
  inTraffic: boolean;
  summary: string;
}

export interface RadioCallSummary {
  stamp: string;
  tone: "papaya" | "amber" | "green" | "blue";
  rationale: string;
  deltaPtsVsStayOut: number;
  recommendedLap: number | null;
  finishRange: string;
  probAheadPct: number | null;
  rejoin: RejoinProjection | null;
  runtimeMs: number;
}
