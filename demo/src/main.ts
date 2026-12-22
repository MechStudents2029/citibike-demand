import "@fontsource-variable/overpass/wght.css";
import "@fontsource-variable/overpass/wght-italic.css";
import "@fontsource-variable/overpass-mono/wght.css";
import "./styles.css";
import { loadJson, type Bundle, type LayerId, type Risk, type Target, type Win } from "./data";
import type { GeoFile } from "./geo";
import { StationMap } from "./map";
import { CHART, dispatchStats, inspector, modelCard, ranking, timeline, UNIT } from "./panels";
import { layerValues, makeScale, type Scale, type Theme } from "./scales";
import { dispatch, type DispatchResult } from "./topk";
import { $, esc, hourInfo, num, prob } from "./util";

const LAYERS: { id: LayerId; name: string }[] = [
  { id: "risk", name: "Calibrated risk" },
  { id: "forecast", name: "Forecast" },
  { id: "width", name: "Interval width" },
  { id: "error", name: "Forecast error" },
];
const K_MIN = 5;
const K_MAX = 50;
const STEP_MS = 850;

const root = document.documentElement;
const state = {
  layer: "risk" as LayerId,
  risk: "drain" as Risk,
  target: "net" as Target,
  hour: 8,
  k: 10,
  selected: -1,
  show: true,
  playing: false,
  speed: 1,
};

async function start() {
  const [bundle, geo] = await Promise.all([loadJson<Bundle>("nyc_forecast.json"), loadJson<GeoFile>("nyc_geo.json")]);
  const { stations } = bundle;
  const caps = stations.map((s) => s.capacity);
  const threshold = bundle.model.risk_threshold;
  const wins = new Map<string, Win>([[bundle.window.id, bundle.window]]);
  let win = bundle.window;
  let scale!: Scale;
  let values!: number[][];
  let picks!: DispatchResult;

  const map = new StationMap($("#map"), $<HTMLCanvasElement>("#base"), $<HTMLCanvasElement>("#dots"), stations, geo);
  const status = $("#status");
  const tip = $("#tip");
  const panel = $("#panel");
  const strip = $("#strip");
  const search = $<HTMLInputElement>("#search");
  const results = $("#results");
  const sheet = $<HTMLDialogElement>("#model");
  const theme = () => root.dataset.theme as Theme;

  // ---------- static controls ----------
  $("#layers").innerHTML = LAYERS.map((l, i) =>
    '<button type="button" role="radio" data-layer="' + l.id + '"><span>' + l.name + "</span><kbd>" + (i + 1) + "</kbd></button>").join("");
  $("#windows").innerHTML = bundle.windows.map((w) => '<button type="button" data-win="' + w.id + '" title="' + w.range + '">' + w.label + "</button>").join("");
  $("#speed").innerHTML = [1, 2, 4].map((s) => '<button type="button" data-speed="' + s + '">' + s + "×</button>").join("");
  $("#dispatch").innerHTML =
    '<div class="row"><h2>Dispatch</h2><label class="switch"><input type="checkbox" id="show" checked /><span>On map</span></label></div>' +
    '<label class="k" for="k"><span>Send trucks to the top</span><output id="kout"></output></label><input id="k" type="range" min="' + K_MIN + '" max="' + K_MAX + '" step="1" />' +
    '<p class="rings"><span class="r-hit">Hit</span><span class="r-false">False alarm</span><span class="r-miss">Missed</span></p><div id="kstats"></div>';
  $("#k").setAttribute("aria-label", "Number of stations to visit, K");

  // ---------- rendering ----------
  function press(sel: string, attr: string, value: string, aria = "aria-pressed") {
    document.querySelectorAll<HTMLElement>(sel).forEach((b) => b.setAttribute(aria, String(b.dataset[attr] === value)));
  }

  function rescale() {
    values = layerValues(win, state.layer, state.risk, state.target);
    scale = makeScale(values, state.layer, state.risk, state.target);
  }

  function renderLegend(now: number[]) {
    const stops = Array.from({ length: 17 }, (_, i) => scale.color(i / 16, theme())).join(",");
    const rug = now.map((v) => '<line x1="' + (scale.t(v) * 100).toFixed(2) + '" x2="' + (scale.t(v) * 100).toFixed(2) + '" y1="0" y2="10"/>').join("");
    $("#legend").innerHTML =
      '<p class="legend-title">' + scale.title + '</p><div class="ramp" style="background:linear-gradient(90deg,' + stops + ')"></div>' +
      '<svg class="rug" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">' + rug + "</svg>" +
      '<div class="ticks">' + scale.ticks.map((t) => '<span style="left:' + (scale.t(t) * 100).toFixed(1) + '%">' + scale.format(t) + "</span>").join("") + "</div>" +
      (state.layer === "width" ? '<p class="note">' + (state.target === "net" ? "Width follows dock capacity and stays the same all day." : "Width follows dock capacity, and shrinks where the lower end stops at zero.") + "</p>" : "");
  }

  function renderVariant() {
    const el = $("#variant");
    const opts: [string, string, string, boolean][] = state.layer === "risk"
      ? [["risk", "drain", "Draining", state.risk === "drain"], ["risk", "fill", "Filling", state.risk === "fill"]]
      : [["target", "net", "Net flow", state.target === "net"], ["target", "dep", "Departures", state.target === "dep"]];
    el.setAttribute("aria-label", state.layer === "risk" ? "Risk type" : "Quantity");
    el.innerHTML = opts.map(([a, v, l, on]) => '<button type="button" data-' + a + '="' + v + '" aria-pressed="' + on + '">' + l + "</button>").join("");
  }

  function renderPanel() {
    const top = panel.scrollTop;
    panel.innerHTML = state.selected < 0
      ? ranking(stations, win, picks, state.risk, state.hour)
      : inspector(stations[state.selected], win, state.selected, state.target, state.hour, threshold);
    panel.scrollTop = top;
  }

  function renderHour(animate = true) {
    const i = state.hour;
    const info = hourInfo(win.hours[i]);
    const now = values.map((r) => r[i]);
    picks = dispatch(win, caps, state.risk, i, state.k, threshold);
    const th = theme();
    map.setMarks({
      t: now.map(scale.t), size: now.map(scale.size), color: (t) => scale.color(t, th),
      picks: new Set(picks.picks), truth: picks.truth, showDispatch: state.show,
    }, animate);

    $("#hour").textContent = info.clock;
    const mm = win.weather.precip_mm[i];
    $("#day").innerHTML = "<b>" + info.day + "</b> ET<br>" + info.context + "<br>" + num(win.weather.temp_c[i], 0) + " °C, " + (mm > 0 ? "rain " + mm.toFixed(1) + " mm" : "dry");
    strip.setAttribute("aria-valuenow", String(i));
    strip.setAttribute("aria-valuetext", info.day + " " + info.clock);
    moveHead();
    renderLegend(now);
    $("#kout").textContent = String(state.k);
    $("#kstats").innerHTML = dispatchStats(picks, state.risk, state.k, bundle.topk_test[state.risk]);
    renderPanel();
    if (map.hovered >= 0) showTip(map.hovered);
    saveHash();
  }

  function moveHead() {
    const head = strip.querySelector<SVGGElement>("#head");
    if (!head) return;
    const x = ((state.hour + 0.5) * strip.clientWidth) / win.n_hours;
    head.setAttribute("transform", "translate(" + x.toFixed(1) + " 0)");
    strip.querySelector(".bar.on")?.classList.remove("on");
    strip.querySelector('.bar[data-i="' + state.hour + '"]')?.classList.add("on");
  }

  function renderStrip() {
    if (!strip.clientWidth) return;
    strip.innerHTML = timeline(win, strip.clientWidth, strip.clientHeight);
    strip.setAttribute("aria-valuemax", String(win.n_hours - 1));
    moveHead();
  }

  function renderAll(animate = true) {
    press("[data-layer]", "layer", state.layer, "aria-checked");
    press("[data-win]", "win", win.id);
    press("[data-speed]", "speed", String(state.speed));
    renderVariant();
    rescale();
    renderHour(animate);
  }

  // ---------- actions ----------
  function setHour(h: number) {
    state.hour = ((h % win.n_hours) + win.n_hours) % win.n_hours;
    renderHour();
  }
  let timer = 0;
  function setPlaying(on: boolean) {
    state.playing = on;
    clearInterval(timer);
    if (on) timer = window.setInterval(() => setHour(state.hour + 1), STEP_MS / state.speed);
    const b = $("#play");
    b.setAttribute("aria-label", on ? "Pause" : "Play");
    b.innerHTML = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="' + (on ? "M5 3h3.5v14H5zM11.5 3H15v14h-3.5z" : "M5.5 2.8 17 10 5.5 17.2z") + '"/></svg>';
  }
  function setLayer(id: LayerId) {
    state.layer = id;
    renderAll();
  }
  function select(s: number, reveal = false) {
    state.selected = s;
    document.body.classList.toggle("picked", s >= 0);
    map.select(s, reveal);
    panel.scrollTop = 0;
    renderPanel();
    saveHash();
  }
  function setTheme(t: Theme) {
    root.dataset.theme = t;
    try { localStorage.setItem("theme", t); } catch { /* private mode */ }
    themeButton();
    map.readTheme();
    renderHour(false);
  }
  function themeButton() {
    const next = theme() === "dark" ? "light" : "dark";
    $("#theme").textContent = next === "light" ? "Light" : "Dark";
    $("#theme").setAttribute("aria-label", "Switch to " + next + " theme");
    $('meta[name="theme-color"]').setAttribute("content", getComputedStyle(root).getPropertyValue("--bg").trim());
  }
  async function setWindow(id: string) {
    const meta = bundle.windows.find((w) => w.id === id);
    if (!meta) return;
    if (!wins.has(id)) {
      status.textContent = "Loading " + meta.label;
      status.hidden = false;
      try {
        wins.set(id, (await loadJson<{ window: Win }>(meta.file)).window);
      } catch {
        status.textContent = "Could not load " + meta.label + ". Check your connection and try again.";
        return;
      }
      status.hidden = true;
    }
    win = wins.get(id)!;
    state.hour = Math.min(state.hour, win.n_hours - 1);
    renderStrip();
    renderAll();
  }

  // ---------- tooltip ----------
  function showTip(s: number) {
    const st = stations[s];
    const i = state.hour;
    const o = win.series[state.target][s][i];
    const p = win.series[state.target === "net" ? "net_pred" : "dep_pred"][s][i];
    tip.innerHTML = "<b>" + esc(st.name) + "</b><span>" + esc(st.neighborhood) + '</span><dl><dt>Drains</dt><dd>' + prob(win.series.p_drain[s][i]) + "</dd><dt>Fills</dt><dd>" + prob(win.series.p_fill[s][i]) +
      "</dd><dt>Predicted " + UNIT[state.target] + "</dt><dd>" + num(p) + "</dd><dt>Observed</dt><dd>" + num(o, 0) + "</dd></dl>";
  }
  map.onHover = (s, x, y) => {
    tip.hidden = s < 0;
    if (s < 0) return;
    showTip(s);
    const box = $("#map").getBoundingClientRect();
    const left = x + tip.offsetWidth + 24 > box.width ? x - tip.offsetWidth - 18 : x + 18;
    tip.style.transform = "translate(" + Math.max(8, left) + "px," + Math.min(box.height - tip.offsetHeight - 8, Math.max(8, y - tip.offsetHeight / 2)) + "px)";
  };
  map.onSelect = (s) => select(s === state.selected ? -1 : s);
  map.onScale = (m, px) => {
    const el = $("#scalebar");
    el.style.width = px.toFixed(0) + "px";
    el.textContent = m >= 1000 ? m / 1000 + " km" : m + " m";
  };

  // ---------- search ----------
  let found: number[] = [];
  let cursor = 0;
  function renderResults() {
    results.innerHTML = found.length
      ? found.map((s, i) => '<li role="option" id="opt-' + i + '" data-station="' + s + '" aria-selected="' + (i === cursor) + '"><span>' + esc(stations[s].name) + "</span><small>" + esc(stations[s].neighborhood) + "</small></li>").join("")
      : '<li class="none">No station matches. The map covers the 150 busiest.</li>';
    if (found.length) search.setAttribute("aria-activedescendant", "opt-" + cursor);
    else search.removeAttribute("aria-activedescendant");
    results.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
  }
  function openSearch(open: boolean) {
    results.hidden = !open;
    search.setAttribute("aria-expanded", String(open));
  }
  function query() {
    const words = search.value.toLowerCase().split(/\s+/).filter(Boolean);
    found = stations.map((_, i) => i)
      .filter((i) => words.every((w) => (stations[i].name + " " + stations[i].neighborhood + " " + stations[i].id).toLowerCase().includes(w)))
      .sort((a, b) => stations[a].rank - stations[b].rank).slice(0, 40);
    cursor = 0;
    openSearch(true);
    renderResults();
  }
  function choose(s: number) {
    search.value = "";
    openSearch(false);
    search.blur();
    select(s, true);
  }
  search.addEventListener("input", query);
  search.addEventListener("focus", query);
  search.addEventListener("blur", () => openSearch(false));
  search.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (found.length) cursor = (cursor + (e.key === "ArrowDown" ? 1 : found.length - 1)) % found.length;
      renderResults();
    } else if (e.key === "Enter" && found.length) choose(found[cursor]);
    else if (e.key === "Escape") {
      search.value = "";
      search.blur();
    } else return;
    e.stopPropagation();
  });
  results.addEventListener("pointerdown", (e) => {
    e.preventDefault(); // keep focus until the choice is made
    const li = (e.target as Element).closest<HTMLElement>("[data-station]");
    if (li) choose(Number(li.dataset.station));
  });

  // ---------- events ----------
  document.addEventListener("click", (e) => {
    const b = (e.target as Element).closest<HTMLElement>("button");
    if (!b) return;
    const d = b.dataset;
    if (d.layer) setLayer(d.layer as LayerId);
    else if (d.risk) { state.risk = d.risk as Risk; renderAll(); }
    else if (d.target) { state.target = d.target as Target; renderAll(); }
    else if (d.win) void setWindow(d.win);
    else if (d.speed) { state.speed = Number(d.speed); press("[data-speed]", "speed", d.speed); setPlaying(state.playing); }
    else if (d.station) select(Number(d.station), true);
    else if (d.zoom) d.zoom === "fit" ? map.fit() : map.zoom(d.zoom === "in" ? 1.7 : 1 / 1.7);
    else if ("clear" in d) select(-1);
    else if ("close" in d) sheet.close();
    else if (b.id === "play") setPlaying(!state.playing);
    else if (b.id === "theme") setTheme(theme() === "dark" ? "light" : "dark");
    else if (b.id === "open-model") {
      if (!sheet.innerHTML) sheet.innerHTML = modelCard(bundle);
      sheet.showModal();
      sheet.scrollTop = 0;
    }
    // After a mouse click, hand Space and the arrows back to the player. Keyboard users keep their focus.
    if (e.detail > 0) b.blur();
  });
  sheet.addEventListener("click", (e) => e.target === sheet && sheet.close());
  const kIn = $<HTMLInputElement>("#k");
  kIn.addEventListener("input", () => { state.k = Number(kIn.value); renderHour(false); });
  $<HTMLInputElement>("#show").addEventListener("change", (e) => { state.show = (e.target as HTMLInputElement).checked; renderHour(false); });

  let dragging = false;
  const scrub = (e: PointerEvent) => {
    const r = strip.getBoundingClientRect();
    const h = Math.min(win.n_hours - 1, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * win.n_hours)));
    if (h !== state.hour) setHour(h);
  };
  strip.addEventListener("pointerdown", (e) => { dragging = true; strip.setPointerCapture(e.pointerId); setPlaying(false); scrub(e); });
  strip.addEventListener("pointermove", (e) => dragging && scrub(e));
  for (const t of ["pointerup", "pointercancel"]) strip.addEventListener(t, () => (dragging = false));

  let onChart = false;
  const chartHour = (e: PointerEvent) => {
    const svg = panel.querySelector("#series");
    if (!svg) return;
    const r = svg.getBoundingClientRect();
    const u = (((e.clientX - r.left) / r.width) * CHART.w - CHART.left) / (CHART.w - CHART.left - CHART.right);
    const h = Math.min(win.n_hours - 1, Math.max(0, Math.round(u * (win.n_hours - 1))));
    if (h !== state.hour) setHour(h);
  };
  panel.addEventListener("pointerdown", (e) => {
    if (!(e.target as Element).closest("#series")) return;
    onChart = true;
    e.preventDefault();
    setPlaying(false);
    chartHour(e);
  });
  addEventListener("pointermove", (e) => onChart && chartHour(e));
  addEventListener("pointerup", () => (onChart = false));

  document.addEventListener("keydown", (e) => {
    if (sheet.open || e.metaKey || e.ctrlKey || e.altKey) return;
    const el = e.target as HTMLElement;
    if (el instanceof HTMLInputElement && el.type === "text") return;
    if (e.key === "/") { e.preventDefault(); search.focus(); }
    else if (e.key === "Escape") select(-1);
    else if (e.key >= "1" && e.key <= "4") setLayer(LAYERS[Number(e.key) - 1].id);
    else if (e.key === " " && !el.closest("button, input, a")) { e.preventDefault(); setPlaying(!state.playing); }
    else if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && !(el instanceof HTMLInputElement)) {
      e.preventDefault();
      setPlaying(false);
      setHour(state.hour + (e.key === "ArrowRight" ? 1 : -1));
    }
  });

  // ---------- shareable state ----------
  let hashTimer = 0;
  function saveHash() {
    clearTimeout(hashTimer);
    hashTimer = window.setTimeout(() => {
      const q = new URLSearchParams({ w: win.id, h: String(state.hour), l: state.layer, r: state.risk, t: state.target, k: String(state.k) });
      if (state.selected >= 0) q.set("s", stations[state.selected].id);
      history.replaceState(null, "", "#" + q);
    }, 250);
  }
  const q = new URLSearchParams(location.hash.slice(1));
  const int = (key: string, lo: number, hi: number, def: number) => {
    const v = q.has(key) ? Number(q.get(key)) : NaN;
    return Number.isInteger(v) ? Math.min(hi, Math.max(lo, v)) : def;
  };
  state.layer = LAYERS.find((l) => l.id === q.get("l"))?.id ?? state.layer;
  if (q.get("r") === "fill") state.risk = "fill";
  if (q.get("t") === "dep") state.target = "dep";
  state.hour = int("h", 0, win.n_hours - 1, state.hour);
  state.k = int("k", K_MIN, K_MAX, state.k);
  state.selected = stations.findIndex((s) => s.id === q.get("s"));
  kIn.value = String(state.k);

  themeButton();
  setPlaying(false);
  status.hidden = true;
  new ResizeObserver(renderStrip).observe(strip);
  renderStrip();
  renderAll(false);
  if (state.selected >= 0) select(state.selected);
  const wanted = q.get("w");
  if (wanted && wanted !== win.id) await setWindow(wanted);
}

start().catch((err: unknown) => {
  console.error(err);
  $("#status").textContent = "The forecast data did not load. Reload the page to try again.";
});
