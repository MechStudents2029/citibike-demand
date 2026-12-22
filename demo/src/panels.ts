/** HTML and SVG for the side panels, timeline and model results. Pure functions of state, returning markup. */

import type { Bundle, Coverage, Risk, Station, Target, TopKCurve, Win } from "./data";
import type { DispatchResult } from "./topk";
import { esc, hourInfo, lin, num, path, pct, prob } from "./util";
import { niceCeil } from "./scales";

export const RISK_NOUN: Record<Risk, string> = { drain: "drain", fill: "fill" };
const EVENT: Record<Risk, string> = { drain: "drained", fill: "filled" };
export const UNIT: Record<Target, string> = { net: "net flow", dep: "departures" };

/** Precision and recall against K over the whole test set, with the current K marked. */
export function topkChart(curve: TopKCurve, k: number): string {
  const W = 272;
  const H = 104;
  const x = lin(1, curve.precision.length, 26, W - 8);
  const max = Math.ceil(Math.max(...curve.recall) * 5) / 5;
  const y = lin(0, max, H - 18, 8);
  const pts = (v: number[]) => v.map((d, i) => [x(i + 1), y(d)] as [number, number]);
  const grid = [0, max / 2, max].map((v) =>
    '<line class="grid" x1="26" x2="' + (W - 8) + '" y1="' + y(v) + '" y2="' + y(v) + '"/><text x="22" y="' + (y(v) + 3.5) + '" text-anchor="end">' + Math.round(v * 100) + "</text>").join("");
  const ticks = [1, 10, 20, 30, 40, 50].map((v) => '<text x="' + x(v) + '" y="' + (H - 4) + '" text-anchor="middle">' + v + "</text>").join("");
  const r = curve.recall[k - 1];
  const p = curve.precision[k - 1];
  return '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Test set at K ' + k + ": recall " + pct(r) + ", precision " + pct(p) + '">' + grid + ticks +
    '<line class="now" x1="' + x(k) + '" x2="' + x(k) + '" y1="8" y2="' + (H - 18) + '"/>' +
    '<path class="recall" d="' + path(pts(curve.recall)) + '"/><path class="precision" d="' + path(pts(curve.precision)) + '"/>' +
    '<circle class="recall-dot" r="3.5" cx="' + x(k) + '" cy="' + y(r) + '"/><circle class="precision-dot" r="3.5" cx="' + x(k) + '" cy="' + y(p) + '"/></svg>';
}

export function dispatchStats(d: DispatchResult, risk: Risk, k: number, curve: TopKCurve): string {
  return '<dl class="stats"><div><dt>Hits</dt><dd>' + d.hits + "<small>/" + k + "</small></dd></div>" +
    "<div><dt>Precision</dt><dd>" + pct(d.precision) + "</dd></div>" +
    "<div><dt>Recall</dt><dd>" + (d.recall === null ? "n/a" : pct(d.recall)) + "</dd></div></dl>" +
    '<p class="note">' + (d.positives === 0 ? "No station " + EVENT[risk] + " this hour, so every stop is a false alarm."
      : d.positives + (d.positives === 1 ? " station " : " stations ") + EVENT[risk] + " this hour. " + d.hits + (d.hits === 1 ? " was" : " were") + " in the top " + k + ".") + "</p>" +
    '<h3>Average over all ' + curve.n_hours + " test hours</h3>" + topkChart(curve, k) +
    '<p class="key"><span class="k-recall">Recall <b>' + pct(curve.recall[k - 1], 1) + '</b></span><span class="k-precision">Precision <b>' + pct(curve.precision[k - 1], 1) + "</b></span></p>";
}

/** Right rail when nothing is selected: the dispatch list for the hour. */
export function ranking(stations: Station[], win: Win, d: DispatchResult, risk: Risk, hour: number): string {
  const p = win.series[risk === "drain" ? "p_drain" : "p_fill"];
  const top = Math.max(p[d.picks[0]][hour], 0.01);
  return '<div class="head"><h2>Highest risk this hour</h2><p>Ranked by the chance the station ' + (risk === "drain" ? "loses" : "gains") +
    " bikes worth at least 20% of its docks. Pick one to see its forecast.</p></div><ol class=\"rank\">" +
    d.picks.map((s, i) => {
      const st = stations[s];
      const v = p[s][hour];
      return '<li><button type="button" data-station="' + s + '"><span class="n">' + (i + 1) + '</span><span class="who">' + esc(st.name) + "<small>" + esc(st.neighborhood) +
        '</small></span><span class="pv">' + prob(v) + '<i style="--w:' + ((v / top) * 100).toFixed(1) + '%"></i></span><span class="out ' + (d.truth[s] ? "yes" : "no") + '">' +
        (d.truth[s] ? EVENT[risk] : "did not") + "</span></button></li>";
    }).join("") + "</ol>";
}

export interface ChartGeom {
  w: number;
  left: number;
  right: number;
}
export const CHART: ChartGeom = { w: 340, left: 30, right: 6 };

/** Hourly series with the 90% band, prediction and observed points. */
export function stationChart(win: Win, s: number, target: Target, hour: number): string {
  const { w, left, right } = CHART;
  const H = 196;
  const get = (k: "" | "_pred" | "_lo" | "_hi") => win.series[(target + k) as "net"][s];
  const [obs, pred, lo, hi] = [get(""), get("_pred"), get("_lo"), get("_hi")];
  const n = obs.length;
  const x = lin(0, n - 1, left, w - right);
  const top = niceCeil(Math.max(...hi, ...obs));
  const bot = target === "dep" ? 0 : -niceCeil(Math.max(...lo.map((v) => -v), ...obs.map((v) => -v), 1));
  const y = lin(bot, top, H - 20, 8);
  const band = path(hi.map((v, i) => [x(i), y(v)] as [number, number])) + path(lo.map((v, i) => [x(i), y(v)] as [number, number]).reverse()).replace("M", "L") + "Z";
  const ticks = target === "dep" ? [0, top / 2, top] : [bot, 0, top];
  let days = "";
  for (let i = 0; i < n; i += 24) {
    days += (i ? '<line class="grid" x1="' + x(i) + '" x2="' + x(i) + '" y1="8" y2="' + (H - 20) + '"/>' : "") +
      '<text x="' + x(i + 12) + '" y="' + (H - 5) + '" text-anchor="middle">' + hourInfo(win.hours[i]).dayShort + "</text>";
  }
  const pts = obs.map((v, i) => {
    const out = v < lo[i] || v > hi[i];
    return '<circle class="' + (out ? "obs out" : "obs") + '" cx="' + x(i).toFixed(1) + '" cy="' + y(v).toFixed(1) + '" r="' + (i === hour ? 4.5 : out ? 2.8 : 2) + '"/>';
  }).join("");
  return '<svg class="series" id="series" viewBox="0 0 ' + w + " " + H + '" role="img" aria-label="Predicted and observed ' + UNIT[target] + ' over 72 hours with the 90% interval">' +
    ticks.map((v) => '<line class="' + (v === 0 ? "zero" : "grid") + '" x1="' + left + '" x2="' + (w - right) + '" y1="' + y(v) + '" y2="' + y(v) + '"/><text x="' + (left - 5) + '" y="' + (y(v) + 3.5) + '" text-anchor="end">' + num(v, Number.isInteger(v) ? 0 : 1) + "</text>").join("") +
    days + '<path class="band" d="' + band + '"/><line class="now" x1="' + x(hour) + '" x2="' + x(hour) + '" y1="8" y2="' + (H - 20) + '"/>' +
    '<path class="pred" d="' + path(pred.map((v, i) => [x(i), y(v)] as [number, number])) + '"/>' + pts + "</svg>";
}

function riskSpark(win: Win, s: number, hour: number, threshold: number, cap: number): string {
  const { w, left, right } = CHART;
  const H = 62;
  const n = win.n_hours;
  const x = lin(0, n - 1, left, w - right);
  const { p_drain: a, p_fill: b, net } = win.series;
  const max = Math.max(0.1, Math.ceil(Math.max(...a[s], ...b[s]) * 10) / 10);
  const y = lin(0, max, H - 6, 10);
  const line = (v: number[], c: string) => '<path class="' + c + '" d="' + path(v.map((d, i) => [x(i), y(d)] as [number, number])) + '"/>';
  const events = net[s].map((v, i) => {
    const r = v / cap;
    return Math.abs(r) >= threshold ? '<circle class="' + (r < 0 ? "ev-drain" : "ev-fill") + '" cx="' + x(i).toFixed(1) + '" cy="4" r="2.5"/>' : "";
  }).join("");
  return '<svg viewBox="0 0 ' + w + " " + H + '" role="img" aria-label="Drain and fill probability by hour; dots mark hours when it happened">' +
    [0, max].map((v) => '<line class="grid" x1="' + left + '" x2="' + (w - right) + '" y1="' + y(v) + '" y2="' + y(v) + '"/><text x="' + (left - 5) + '" y="' + (y(v) + 3.5) + '" text-anchor="end">' + Math.round(v * 100) + "%</text>").join("") +
    '<line class="now" x1="' + x(hour) + '" x2="' + x(hour) + '" y1="0" y2="' + (H - 6) + '"/>' + line(a[s], "drain") + line(b[s], "fill") + events + "</svg>";
}

export function inspector(st: Station, win: Win, s: number, target: Target, hour: number, threshold: number): string {
  const v = (k: string) => win.series[(target + k) as "net"][s];
  const [obs, pred, lo, hi] = [v("")[hour], v("_pred")[hour], v("_lo")[hour], v("_hi")[hour]];
  const inside = obs >= lo && obs <= hi;
  const covered = v("").filter((o, i) => o >= v("_lo")[i] && o <= v("_hi")[i]).length;
  const need = Math.ceil(threshold * st.capacity - 1e-9);
  return '<div class="head"><button type="button" class="back" data-clear>Back to ranking</button><h2>' + esc(st.name) + "</h2>" +
    "<p>" + esc(st.neighborhood) + ", " + esc(st.borough) + '</p><p class="mono">ID ' + esc(st.id) + "&ensp;" + st.capacity + " docks&ensp;" + st.lat.toFixed(4) + ", " + num(st.lon, 4) + "</p></div>" +
    '<div class="seg" role="group" aria-label="Quantity">' +
    (["net", "dep"] as const).map((t) => '<button type="button" data-target="' + t + '" aria-pressed="' + (t === target) + '">' + (t === "net" ? "Net flow" : "Departures") + "</button>").join("") + "</div>" +
    '<dl class="stats"><div><dt>Predicted</dt><dd class="c-pred">' + num(pred) + "</dd></div><div><dt>Observed</dt><dd>" + num(obs, 0) + "</dd></div>" +
    "<div><dt>90% interval</dt><dd>" + num(lo) + "<small> to </small>" + num(hi) + "</dd></div></dl>" +
    '<p class="badge ' + (inside ? "in" : "outside") + '">' + (inside ? "Observed inside the interval" : "Observed outside the interval") + "<span>" + covered + " of " + win.n_hours + " hours inside</span></p>" +
    stationChart(win, s, target, hour) +
    '<p class="key"><span class="k-pred">Predicted</span><span class="k-band">90% interval</span><span class="k-obs">Observed</span><span class="k-out">Outside</span></p>' +
    '<h3>Calibrated risk this hour</h3><dl class="stats two"><div><dt>Drains</dt><dd class="c-drain">' + prob(win.series.p_drain[s][hour]) + "</dd></div><div><dt>Fills</dt><dd class=\"c-fill\">" + prob(win.series.p_fill[s][hour]) + "</dd></div></dl>" +
    riskSpark(win, s, hour, threshold, st.capacity) +
    '<p class="note">For ' + st.capacity + " docks, a drain or fill means a net change of " + need + " or more bikes in the hour. Dots mark hours when it happened.</p>";
}

/** Scrubber: observed departures as bars, prediction as a line, rain from the top. */
export function timeline(win: Win, w: number, h: number): string {
  const n = win.n_hours;
  const sum = (m: number[][]) => win.hours.map((_, i) => m.reduce((a, r) => a + r[i], 0));
  const obs = sum(win.series.dep);
  const pred = sum(win.series.dep_pred);
  const bw = w / n;
  const y = lin(0, Math.max(...obs, ...pred) * 1.05, h - 20, 16);
  let out = "";
  win.hours.forEach((iso, i) => {
    const info = hourInfo(iso);
    if (info.peak) out += '<rect class="peak" x="' + (i * bw).toFixed(2) + '" y="16" width="' + bw.toFixed(2) + '" height="' + (h - 36) + '"/>';
    out += '<rect class="bar" data-i="' + i + '" x="' + (i * bw + 0.75).toFixed(2) + '" y="' + y(obs[i]).toFixed(1) + '" width="' + Math.max(1, bw - 1.5).toFixed(2) + '" height="' + (h - 20 - y(obs[i])).toFixed(1) + '"/>';
    const mm = win.weather.precip_mm[i];
    if (mm > 0) out += '<rect class="rain" x="' + (i * bw + 0.75).toFixed(2) + '" y="16" width="' + Math.max(1, bw - 1.5).toFixed(2) + '" height="' + Math.min(h - 40, 2 + mm * 5).toFixed(1) + '"/>';
    if (i % 24 === 0) out += '<text class="d" x="' + (i * bw + 5) + '" y="11">' + info.dayShort + "</text>" + (i ? '<line class="dayline" x1="' + i * bw + '" x2="' + i * bw + '" y1="0" y2="' + (h - 18) + '"/>' : "");
    if (i % (w < 560 ? 12 : 6) === 0) out += '<text x="' + (i * bw + bw / 2) + '" y="' + (h - 5) + '" text-anchor="' + (i ? "middle" : "start") + '">' + info.clock.slice(0, 2) + "</text>";
  });
  return '<svg width="' + w + '" height="' + h + '" viewBox="0 0 ' + w + " " + h + '" aria-hidden="true">' + out +
    '<path class="pred" d="' + path(pred.map((v, i) => [(i + 0.5) * bw, y(v)] as [number, number])) + '"/><g id="head"><line y1="2" y2="' + (h - 18) + '"/><path d="M-5 0H5V5L0 10L-5 5Z"/></g></svg>';
}

const NAMES: Record<string, string> = {
  baseline_same_hour_yesterday: "Same hour yesterday", baseline_same_hour_last_week: "Same hour last week",
  baseline_station_hour_of_week_mean: "Station hour-of-week mean",
  baseline_how_mean: "Hour-of-week mean",
  hgb_24h_reg_direct: "24 h regression", hgb_24h_clf_raw: "24 h classifier", hgb_24h_clf_platt: "24 h classifier, Platt", hgb_24h_clf_isotonic: "24 h classifier, isotonic",
  hgb_1h_reg_direct: "1 h regression", hgb_1h_clf_raw: "1 h classifier", hgb_1h_clf_platt: "1 h classifier, Platt", hgb_1h_clf_isotonic: "1 h classifier, isotonic",
};
export const modelName = (id: string) => {
  if (NAMES[id]) return NAMES[id];
  const h = /(\d+)h/.exec(id)?.[1];
  return (id.includes("ridge") ? "Ridge" : "Gradient boosting") + (h ? " " + h + " h" : "") + (id.includes("direct") ? ", direct net flow" : "");
};

function reliability(b: Bundle, risk: Risk): string {
  const S = 250;
  const x = lin(0, 1, 34, S - 8);
  const y = lin(0, 1, S - 30, 8);
  const bins = b.summary.reliability_1h[risk];
  const draw = (v: "raw" | "platt") => {
    const pts = bins[v].filter((d) => d.count && d.mean_pred !== null && d.empirical_rate !== null);
    const xy = pts.map((d) => [x(d.mean_pred!), y(d.empirical_rate!)] as [number, number]);
    return '<path class="' + v + '" d="' + path(xy) + '"/>' + pts.map((d, i) => '<circle class="' + v + '" cx="' + xy[i][0].toFixed(1) + '" cy="' + xy[i][1].toFixed(1) + '" r="' + (2 + Math.log10(d.count) * 0.9).toFixed(1) +
      '"><title>' + pct(d.mean_pred!, 1) + " predicted, " + pct(d.empirical_rate!, 1) + " observed, " + d.count.toLocaleString("en-US") + " station-hours</title></circle>").join("");
  };
  const row = b.summary.risk_models;
  const ece = (v: string) => row.find((r) => r.id === "hgb_1h_clf_" + v)![risk].ece!;
  return '<figure><figcaption>' + (risk === "drain" ? "Drain risk" : "Fill risk") + '</figcaption><svg viewBox="0 0 ' + S + " " + S + '" role="img" aria-label="Reliability diagram for ' + risk + ' risk">' +
    [0, 0.25, 0.5, 0.75, 1].map((v) => '<line class="grid" x1="34" x2="' + (S - 8) + '" y1="' + y(v) + '" y2="' + y(v) + '"/><text x="29" y="' + (y(v) + 3.5) + '" text-anchor="end">' + v * 100 + '</text><text x="' + x(v) + '" y="' + (S - 16) + '" text-anchor="middle">' + v * 100 + "</text>").join("") +
    '<text x="' + x(0.5) + '" y="' + (S - 2) + '" text-anchor="middle">Predicted %</text>' +
    '<line class="ideal" x1="' + x(0) + '" y1="' + y(0) + '" x2="' + x(1) + '" y2="' + y(1) + '"/>' + draw("raw") + draw("platt") + "</svg>" +
    '<p class="note">Calibration error ' + ece("raw").toFixed(4) + " raw, " + ece("platt").toFixed(4) + " after Platt scaling.</p></figure>";
}

const SLICES: [string, string, string][] = [
  ["week", "normal_week_nov17_22", "Nov 17–22, regular week"],
  ["week", "thanksgiving_week_nov23_29", "Nov 23–29, Thanksgiving"],
  ["commute", "weekday_commute_peak", "Weekday commute peaks"],
  ["commute", "off_peak", "Off-peak hours"],
  ["weather", "rainy_precip_ge_1", "Rain, 1 mm/h or more"],
  ["weather", "dry_precip_eq_0", "Dry hours"],
];

function coverage(b: Bundle, target: "net_flow" | "departures"): string {
  const c = b.summary.conformal_90_1h[target].capacity;
  const rows: [string, Coverage][] = [["All test hours", c.overall], ...SLICES.map(([g, k, l]) => [l, c.slices[g][k]] as [string, Coverage])];
  const x = lin(0.6, 1, 0, 100);
  return '<table class="cov"><caption>' + (target === "net_flow" ? "Net flow" : "Departures") + '</caption><thead><tr><th>Slice</th><th class="plot">Coverage, 60 to 100%</th><th>Covered</th><th>Width</th></tr></thead><tbody>' +
    rows.map(([l, d]) => "<tr><th>" + l + '</th><td class="plot"><i class="goal" style="left:' + x(0.9) + '%"></i><i class="dot" style="left:' + x(d.coverage).toFixed(1) + '%"></i></td><td>' + pct(d.coverage, 1) + "</td><td>" + d.mean_width.toFixed(1) + "</td></tr>").join("") + "</tbody></table>";
}

export function modelCard(b: Bundle): string {
  const { summary: m } = b;
  const best = (vals: (number | null)[], low: boolean) => {
    const v = vals.filter((d): d is number => d !== null);
    return low ? Math.min(...v) : Math.max(...v);
  };
  const cell = (v: number | null, b0: number, nd: number) => '<td' + (v === b0 ? ' class="best"' : "") + ">" + (v === null ? "" : v.toFixed(nd)) + "</td>";
  const pk = ["dep_mae", "arr_mae", "net_mae"] as const;
  const pb = pk.map((k) => best(m.point_models.map((r) => r[k]), true));
  const points = m.point_models.map((r) => "<tr><th>" + modelName(r.id) + "</th>" + pk.map((k, i) => cell(r[k], pb[i], 3)).join("") + "</tr>").join("");
  const rk = [["pr_auc", false, 3], ["roc_auc", false, 3], ["brier", true, 4], ["ece", true, 4], ["p10", false, 3], ["r10", false, 3]] as const;
  const riskTable = (risk: Risk) => {
    const bs = rk.map(([k, low]) => best(m.risk_models.map((r) => r[risk][k]), low));
    return '<div class="scroll"><table><caption>' + (risk === "drain" ? "Drain risk" : "Fill risk") + ", base rate " + pct(risk === "drain" ? m.base_rates.drain_risk : m.base_rates.fill_risk, 2) +
      "</caption><thead><tr><th>Model</th><th>PR-AUC</th><th>ROC-AUC</th><th>Brier</th><th>ECE</th><th>P@10</th><th>R@10</th></tr></thead><tbody>" +
      m.risk_models.map((r) => "<tr" + (r.id === "hgb_1h_clf_platt" ? ' class="used"' : "") + "><th>" + modelName(r.id) + "</th>" + rk.map(([k, , nd], i) => cell(r[risk][k], bs[i], nd)).join("") + "</tr>").join("") + "</tbody></table></div>";
  };
  const net = m.conformal_90_1h.net_flow.capacity;
  const dep = m.conformal_90_1h.departures.capacity;
  return '<div class="sheet-head"><h2 id="model-title">Model results</h2><button type="button" data-close>Close</button></div>' +
    "<p>Everything here is measured on Nov 17–30, 2026, which no model saw during fitting: 150 stations, 336 hours, 50,400 station-hours. The map uses the 1 hour-ahead gradient boosting models with Platt-scaled risk.</p>" +
    "<section><h3>Forecast error</h3><p>Mean absolute error in bikes per station-hour; lower is better. These rows were refitted through Nov 16. The map's models stop at Nov 9, because Nov 10–16 is kept for calibration.</p>" +
    '<div class="scroll"><table><thead><tr><th>Model</th><th>Departures</th><th>Arrivals</th><th>Net flow</th></tr></thead><tbody>' + points + "</tbody></table></div></section>" +
    "<section><h3>Do the probabilities mean what they say?</h3><p>Each point groups station-hours by predicted risk. On the diagonal, a 30% forecast comes true 30% of the time. Larger points hold more station-hours.</p>" +
    '<div class="pair">' + reliability(b, "drain") + reliability(b, "fill") + '</div><p class="key"><span class="k-raw">Raw classifier</span><span class="k-platt">Platt-scaled</span><span class="k-ideal">Perfect</span></p></section>' +
    "<section><h3>Do the 90% intervals hold 90%?</h3><p>Not quite: " + pct(net.overall.coverage, 1) + " for net flow and " + pct(dep.overall.coverage, 1) + " for departures. Commute peaks fall furthest short, at " +
    pct(net.slices.commute.weekday_commute_peak.coverage, 1) + " and " + pct(dep.slices.commute.weekday_commute_peak.coverage, 1) + '. The band keeps one width per station all day, so busy hours overflow it. The line marks 90%.</p><div class="scroll">' + coverage(b, "net_flow") + '</div><div class="scroll">' + coverage(b, "departures") + "</div></section>" +
    "<section><h3>Risk ranking</h3><p>P@10 and R@10 score the ten highest-risk stations each hour. The highlighted row drives the map.</p>" + riskTable("drain") + riskTable("fill") + "</section>" +
    '<section><h3>Limits</h3><p>Trip records show flows, not how many bikes were docked, so risk here means a large hourly swing and not a confirmed empty or full station. Weather at the forecast hour is treated as known.</p>' +
    '<p>Data: <a href="https://citibikenyc.com/system-data">Citi Bike system data</a>, weather by <a href="https://open-meteo.com/">Open-Meteo</a>, basemap from <a href="https://opendata.cityofnewyork.us/">NYC Open Data</a> and the U.S. Census Bureau. Not affiliated with Citi Bike or Lyft.</p></section>';
}
