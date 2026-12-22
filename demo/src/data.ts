/** Types for the exported bundles (see docs/demo-notes.md) and their loaders. */

export type Risk = "drain" | "fill";
export type Target = "net" | "dep";
export type LayerId = "risk" | "forecast" | "width" | "error";

export interface Station {
  id: string;
  name: string;
  lat: number;
  lon: number;
  capacity: number;
  rank: number;
  borough: string;
  neighborhood: string;
}

export interface TopKCurve {
  n_hours: number;
  n_active_hours: number;
  precision: number[];
  precision_active: number[];
  recall: number[];
  hit_rate: number[];
}

export type SeriesKey =
  | "net" | "net_pred" | "net_lo" | "net_hi"
  | "dep" | "dep_pred" | "dep_lo" | "dep_hi"
  | "p_drain" | "p_fill";

export interface Win {
  id: string;
  label: string;
  range: string;
  start: string;
  end: string;
  n_hours: number;
  hours: string[];
  weather: { temp_c: number[]; precip_mm: number[]; wind_kmh: number[] };
  topk: Record<Risk, TopKCurve>;
  /** stations x hours */
  series: Record<SeriesKey, number[][]>;
}

export interface Bin {
  bin_lower: number;
  bin_upper: number;
  count: number;
  mean_pred: number | null;
  empirical_rate: number | null;
}

export interface Coverage {
  coverage: number;
  mean_width: number;
  n: number;
}

export interface RiskRow {
  pr_auc: number;
  roc_auc: number;
  brier: number | null;
  ece: number | null;
  f1_tuned: number;
  p10: number;
  r10: number;
}

export interface Bundle {
  schema_version: number;
  model: {
    risk_threshold: number;
    conformal: Record<Target, { q: number; n_cal: number }>;
  };
  stations: Station[];
  windows: { id: string; file: string; label: string; range: string }[];
  summary: {
    base_rates: { drain_risk: number; fill_risk: number; drain_positives: number; fill_positives: number };
    point_models: { id: string; day: number; dep_mae: number; arr_mae: number; net_mae: number }[];
    risk_models: ({ id: string } & Record<Risk, RiskRow>)[];
    reliability_1h: Record<Risk, Record<"raw" | "platt" | "isotonic", Bin[]>>;
    conformal_90_1h: Record<
      "net_flow" | "departures",
      Record<"global" | "capacity", { overall: Coverage; slices: Record<string, Record<string, Coverage>> }>
    >;
  };
  topk_test: Record<Risk, TopKCurve>;
  window: Win;
}

const DATA = import.meta.env.BASE_URL + "data/";

export async function loadJson<T>(file: string): Promise<T> {
  const res = await fetch(DATA + file);
  if (!res.ok) throw new Error(file + " returned HTTP " + res.status);
  return (await res.json()) as T;
}
