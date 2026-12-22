/** Colour scales per map layer. Palettes are sampled from colourblind-safe maps: inferno, cividis, viridis, berlin and RdBu. */

import type { LayerId, Risk, Target, Win } from "./data";
import palettes from "./palettes.json";

export type Theme = "dark" | "light";
type RGB = [number, number, number];

const parse = (h: string): RGB => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)) as RGB;
const RAMPS = Object.fromEntries(Object.entries(palettes).map(([k, v]) => [k, v.map(parse)])) as Record<
  keyof typeof palettes,
  RGB[]
>;

export function ramp(name: keyof typeof palettes, t: number): RGB {
  const r = RAMPS[name];
  const u = Math.min(1, Math.max(0, t)) * (r.length - 1);
  const i = Math.min(r.length - 2, Math.floor(u));
  const f = u - i;
  return [0, 1, 2].map((c) => Math.round(r[i][c] + (r[i + 1][c] - r[i][c]) * f)) as RGB;
}

export const css = (c: RGB) => "rgb(" + c.join(" ") + ")";

export interface Scale {
  /** value to 0..1 along the ramp */
  t(v: number): number;
  /** 0..1 emphasis for marker size */
  size(v: number): number;
  color(t: number, theme: Theme): string;
  ticks: number[];
  format(v: number): string;
  title: string;
}

export function quantile(values: number[], q: number): number {
  const s = [...values].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))];
}

/** Round up to 1, 2, 2.5 or 5 times a power of ten. */
export function niceCeil(v: number): number {
  const p = 10 ** Math.floor(Math.log10(Math.max(v, 1e-9)));
  return [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].map((m) => m * p).find((m) => m >= v - 1e-9) ?? 10 * p;
}

const signed = (v: number) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(Math.round(v * 10) / 10);

/** Values for one layer, stations x hours. */
export function layerValues(win: Win, layer: LayerId, risk: Risk, target: Target): number[][] {
  const s = win.series;
  if (layer === "risk") return s[risk === "drain" ? "p_drain" : "p_fill"];
  if (layer === "forecast") return target === "net" ? s.net_pred : s.dep_pred;
  const lo = target === "net" ? s.net_lo : s.dep_lo;
  const hi = target === "net" ? s.net_hi : s.dep_hi;
  if (layer === "width") return hi.map((row, i) => row.map((v, h) => v - lo[i][h]));
  const y = target === "net" ? s.net : s.dep;
  const p = target === "net" ? s.net_pred : s.dep_pred;
  return y.map((row, i) => row.map((v, h) => v - p[i][h]));
}

/** Domains use the whole window, so a colour means the same thing at every hour. */
export function makeScale(values: number[][], layer: LayerId, risk: Risk, target: Target): Scale {
  const flat = values.flat();
  if (layer === "risk") {
    const max = 0.6;
    const t = (v: number) => Math.sqrt(Math.min(v, max) / max);
    return {
      t, size: t,
      color: (u, th) => css(ramp(th === "dark" ? "infernoD" : "infernoL", u)),
      ticks: [0, 0.02, 0.1, 0.25, 0.6],
      format: (v) => Math.round(v * 100) + (v >= max ? "%+" : "%"),
      title: risk === "drain" ? "Probability of draining" : "Probability of filling",
    };
  }
  if (layer === "error" || (layer === "forecast" && target === "net")) {
    const m = niceCeil(quantile(flat.map(Math.abs), 0.99));
    const t = (v: number) => (Math.min(m, Math.max(-m, v)) / m + 1) / 2;
    return {
      t, size: (v) => Math.sqrt(Math.min(Math.abs(v), m) / m),
      color: (u, th) => css(ramp(th === "dark" ? "berlin" : "rdbu", u)),
      ticks: [-m, -m / 2, 0, m / 2, m],
      format: signed,
      title: layer === "error"
        ? "Observed minus predicted " + (target === "net" ? "net flow" : "departures")
        : "Predicted net bikes per hour",
    };
  }
  if (layer === "forecast") {
    const m = niceCeil(quantile(flat, 0.995));
    const t = (v: number) => Math.sqrt(Math.min(Math.max(v, 0), m) / m);
    return {
      t, size: t,
      color: (u, th) => css(ramp(th === "dark" ? "cividisD" : "cividisL", u)),
      ticks: [0, m / 16, m / 4, (m * 9) / 16, m],
      format: (v) => String(Math.round(v * 10) / 10),
      title: "Predicted departures per hour",
    };
  }
  const lo = Math.min(...flat);
  const hi = Math.max(...flat);
  const t = (v: number) => (hi > lo ? (v - lo) / (hi - lo) : 0.5);
  return {
    t, size: t,
    color: (u, th) => css(ramp(th === "dark" ? "viridisD" : "viridisL", u)),
    ticks: [0, 0.25, 0.5, 0.75, 1].map((f) => lo + f * (hi - lo)),
    format: (v) => v.toFixed(0),
    title: "90% band width, bikes per hour",
  };
}
