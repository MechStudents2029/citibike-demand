export const esc = (s: string) =>
  s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);

export function $<T extends Element = HTMLElement>(sel: string, root: ParentNode = document): T {
  const el = root.querySelector<T>(sel);
  if (!el) throw new Error("missing element " + sel);
  return el;
}

/** Real minus sign and fixed decimals, for tabular figures. */
export const num = (v: number, nd = 1) => {
  const s = Math.abs(v).toFixed(nd);
  return (v < 0 && Number(s) !== 0 ? "−" : "") + s;
};
export const pct = (v: number, nd = 0) => (v * 100).toFixed(nd) + "%";
/** Probabilities below 1% keep a decimal so they do not read as zero. */
export const prob = (p: number) => (p < 0.0005 ? "<0.1%" : pct(p, p < 0.0995 ? 1 : 0));

const DOW = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const HOLIDAYS: Record<string, string> = { "2026-11-26": "Thanksgiving Day", "2026-11-27": "Day after Thanksgiving" };

export interface HourInfo {
  hour: number;
  clock: string;
  day: string;
  dayShort: string;
  weekday: boolean;
  /** commute peak as defined in the Day 3 evaluation: weekdays, 7-9 and 17-19 */
  peak: boolean;
  context: string;
}

/** Labels are NYC wall-clock hours, so they are read as plain fields and never shifted by the viewer's zone. */
export function hourInfo(iso: string): HourInfo {
  const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
  const hour = Number(iso.slice(11, 13));
  const dow = new Date(Date.UTC(y, m - 1, d)).getUTCDay();
  const weekday = dow > 0 && dow < 6;
  const am = hour >= 7 && hour <= 9;
  const pm = hour >= 17 && hour <= 19;
  const holiday = HOLIDAYS[iso.slice(0, 10)];
  return {
    hour,
    clock: String(hour).padStart(2, "0") + ":00",
    day: DOW[dow] + ", " + MON[m - 1] + " " + d,
    dayShort: DOW[dow].slice(0, 3) + " " + MON[m - 1] + " " + d,
    weekday,
    peak: weekday && (am || pm),
    context: holiday ?? (weekday && am ? "Morning commute" : weekday && pm ? "Evening commute" : "Off-peak"),
  };
}

/** Linear map from one range to another. */
export const lin = (d0: number, d1: number, r0: number, r1: number) => (v: number) =>
  r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);

/** SVG path through points; coordinates are rounded to keep the markup short. */
export const path = (pts: [number, number][]) =>
  pts.map(([x, y], i) => (i ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1)).join("");
