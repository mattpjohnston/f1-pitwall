import type {
  LapTimelineCarFrame,
  LapTimelineFrame,
  LiveStatusResponse,
} from "../types";
import { isLiveServerPresent } from "./raceBundles";

interface RawServerCarSnapshot {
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
  deg_slope_mean: number | null;
  pred_lap_h1_s: number | null;
  pred_lap_h5_s: number | null;
  pred_lap_h5_hw80_s: number | null;
  pit_next_lap_prob: number | null;
}

interface RawServerRaceSnapshot {
  leader_lap: number;
  track_status: LapTimelineFrame["track_status"];
  track_temp: number;
  rainfall: number;
  sc_hazard_next5: number | null;
  cars: RawServerCarSnapshot[];
}

export function adaptServerSnapshotToFrame(
  snap: RawServerRaceSnapshot,
): LapTimelineFrame {
  const cars: LapTimelineCarFrame[] = (snap.cars ?? []).map((c) => ({
    driver_number: c.driver_number,
    driver_code: c.driver_code,
    team_name: c.team_name,
    live_position: c.live_position,
    pit_corrected_position: c.pit_corrected_position,
    stops_completed: c.stops_completed,
    compound: c.compound,
    tyre_age: c.tyre_age,
    gap_to_leader_s: c.gap_to_leader_s,
    unserved_penalty_s: c.unserved_penalty_s,
    has_unserved_drive_through: false,
    deg_slope_mean: c.deg_slope_mean,
    pred_lap_h1_s: c.pred_lap_h1_s,
    pred_lap_h5_s: c.pred_lap_h5_s,
    pred_lap_h5_hw80_s: c.pred_lap_h5_hw80_s,
    pit_next_lap_prob: c.pit_next_lap_prob,
  }));
  return {
    lap_number: Math.max(1, snap.leader_lap || 1),
    track_status: snap.track_status ?? "GREEN",
    track_temp: snap.track_temp ?? 30,
    rainfall: snap.rainfall ?? 0,
    sc_hazard_next5: snap.sc_hazard_next5 ?? null,
    cars,
  };
}

/**
 * Connects to /ws/live/openf1 only when the live Python server is present and reports
 * an active FIA session. Returns a clean teardown function.
 */
export function connectLiveOpenF1Stream(
  status: LiveStatusResponse | null,
  callbacks: {
    onFrame: (frame: LapTimelineFrame) => void;
    onStatus?: (status: LiveStatusResponse) => void;
  },
): () => void {
  if (
    typeof window === "undefined" ||
    !isLiveServerPresent() ||
    status?.state !== "live_active"
  ) {
    return () => {};
  }

  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${window.location.host}/ws/live/openf1`);

  ws.onmessage = (ev) => {
    try {
      const msg = JSON.parse(String(ev.data)) as {
        kind?: string;
        status?: LiveStatusResponse;
        snapshot?: RawServerRaceSnapshot;
      };
      if (msg.kind === "status" && msg.status) {
        callbacks.onStatus?.(msg.status);
      } else if (msg.kind === "snapshot" && msg.snapshot) {
        callbacks.onFrame(adaptServerSnapshotToFrame(msg.snapshot));
      }
    } catch {
      // Ignore malformed heartbeat payloads
    }
  };

  return () => {
    if (
      ws.readyState === WebSocket.OPEN ||
      ws.readyState === WebSocket.CONNECTING
    ) {
      ws.close(1000);
    }
  };
}
