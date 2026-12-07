import type {
  LapTimelineCarFrame,
  LapTimelineFrame,
  PitWindowRegretCurve,
} from "../types";

export function compoundLetter(compound: string): string {
  const c = compound.toUpperCase();
  if (c.startsWith("S")) return "S";
  if (c.startsWith("M")) return "M";
  if (c.startsWith("H")) return "H";
  if (c.startsWith("I")) return "I";
  if (c.startsWith("W")) return "W";
  return "?";
}

export function compoundColor(compound: string): string {
  const c = compound.toUpperCase();
  if (c.startsWith("S")) return "#e8002d";
  if (c.startsWith("M")) return "#facc15";
  if (c.startsWith("H")) return "#e5e7eb";
  if (c.startsWith("I")) return "#22c55e";
  if (c.startsWith("W")) return "#3b82f6";
  return "#9ca3af";
}

export function formatTimingGap(
  car: LapTimelineCarFrame,
  index: number,
  cars: LapTimelineCarFrame[],
  gapMode: "leader" | "interval",
): string {
  if (index === 0) return "Leader";
  if (gapMode === "interval") {
    const prev = cars[index - 1];
    return `+${Math.max(0, car.gap_to_leader_s - prev.gap_to_leader_s).toFixed(1)}s`;
  }
  return `+${car.gap_to_leader_s.toFixed(1)}s`;
}

export function summarizeWhatIfPit(
  curve: PitWindowRegretCurve,
  pitLap: number,
): { label: string; delayS: number; expPos: number; expPts: number } | null {
  const opt = curve.options.find((o) => o.candidate_pit_lap === pitLap);
  if (!opt) return null;
  const tag =
    opt.action_label === "ACTUAL_PIT_LAP_SIMULATED" ? " (Actual)" : "";
  const comp = opt.next_compound ?? "MEDIUM";
  return {
    label: `Counterfactual Box L${pitLap} (${comp})${tag}: est. finish P${opt.expected_finish_pos.toFixed(1)} (likely P${Math.round(opt.p10_finish_pos)}-P${Math.round(opt.p90_finish_pos)}), E[pts] ${opt.expected_points.toFixed(1)}, traffic lost ~${opt.expected_traffic_delay_s.toFixed(1)}s.`,
    delayS: opt.expected_traffic_delay_s,
    expPos: opt.expected_finish_pos,
    expPts: opt.expected_points,
  };
}

export interface StintSegment {
  compound: string;
  startLap: number;
  endLap: number;
}

export function buildCausalStints(
  frames: LapTimelineFrame[],
  upToIdx: number,
): Map<number, StintSegment[]> {
  const out = new Map<number, StintSegment[]>();
  const slice = frames.slice(0, upToIdx + 1);
  for (const frame of slice) {
    for (const c of frame.cars) {
      let arr = out.get(c.driver_number);
      if (!arr) {
        arr = [];
        out.set(c.driver_number, arr);
      }
      const last = arr[arr.length - 1];
      if (!last || last.compound !== c.compound) {
        arr.push({
          compound: c.compound,
          startLap: frame.lap_number,
          endLap: frame.lap_number,
        });
      } else {
        last.endLap = frame.lap_number;
      }
    }
  }
  return out;
}
