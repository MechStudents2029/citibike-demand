/** Top-K dispatch: rank stations by calibrated risk and score the picks against what happened. */

import type { Risk, Win } from "./data";

/** Same rule as citibike.metrics: net flow in one hour of at least 20% of dock capacity. */
export function isRisk(risk: Risk, net: number, capacity: number, threshold: number): boolean {
  const ratio = net / capacity;
  return risk === "drain" ? ratio <= -threshold : ratio >= threshold;
}

/** Station indices by descending score. Ties keep station order, like the stable sort in Python. */
export function rankHour(scores: number[]): number[] {
  return scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b);
}

export interface DispatchResult {
  picks: number[];
  /** Per station: did the risk event happen this hour? */
  truth: boolean[];
  hits: number;
  positives: number;
  precision: number;
  /** null when no station had the event */
  recall: number | null;
}

export function dispatch(win: Win, capacities: number[], risk: Risk, hour: number, k: number, threshold: number): DispatchResult {
  const p = win.series[risk === "drain" ? "p_drain" : "p_fill"];
  const truth = capacities.map((c, s) => isRisk(risk, win.series.net[s][hour], c, threshold));
  const picks = rankHour(p.map((row) => row[hour])).slice(0, k);
  const hits = picks.filter((s) => truth[s]).length;
  const positives = truth.filter(Boolean).length;
  return { picks, truth, hits, positives, precision: hits / picks.length, recall: positives ? hits / positives : null };
}
