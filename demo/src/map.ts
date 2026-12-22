/** Canvas map: cached basemap below, stations and dispatch rings above. */

import type { Station } from "./data";
import { decode, fitView, metresPerUnit, project, unproject, zoomAt, type GeoFile, type View } from "./geo";

export interface Marks {
  /** 0..1 position on the colour ramp, and 0..1 size emphasis, per station */
  t: number[];
  size: number[];
  color(t: number): string;
  picks: Set<number>;
  /** event happened this hour */
  truth: boolean[];
  showDispatch: boolean;
}

interface Label {
  text: string;
  lon: number;
  lat: number;
  rot?: number;
  kind: "land" | "water" | "park";
  minZoom?: number;
}

const LABELS: Label[] = [
  { text: "MANHATTAN", lon: -73.9826, lat: 40.7585, rot: -1.07, kind: "land" },
  { text: "BROOKLYN", lon: -73.9515, lat: 40.6945, kind: "land" },
  { text: "QUEENS", lon: -73.9285, lat: 40.7485, kind: "land" },
  { text: "NEW JERSEY", lon: -74.046, lat: 40.7345, kind: "land" },
  { text: "THE BRONX", lon: -73.915, lat: 40.822, kind: "land" },
  { text: "Hudson River", lon: -74.0165, lat: 40.7565, rot: -1.07, kind: "water" },
  { text: "East River", lon: -73.9685, lat: 40.7285, rot: -1.45, kind: "water" },
  { text: "Upper Bay", lon: -74.034, lat: 40.677, kind: "water" },
  { text: "Central Park", lon: -73.9662, lat: 40.7815, rot: -0.94, kind: "park" },
  { text: "Prospect Park", lon: -73.969, lat: 40.6605, kind: "park" },
];

const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const TWEEN_MS = 260;

export class StationMap {
  private base: CanvasRenderingContext2D;
  private dots: CanvasRenderingContext2D;
  private pts: [number, number][];
  private box: [number, number, number, number];
  private land = new Path2D();
  private far = new Path2D();
  private parks = new Path2D();
  private roads: Record<string, Path2D> = {};
  private view: View = { k: 1, x: 0, y: 0 };
  private kFit = 1;
  private w = 0;
  private h = 0;
  private marks: Marks | null = null;
  private from: { t: number[]; size: number[] } | null = null;
  private tweenStart = 0;
  private fly: { from: View; to: View; start: number } | null = null;
  private frame = 0;
  private baseDirty = true;
  private touched = false;
  private pointers = new Map<number, { x: number; y: number }>();
  private vars: Record<string, string> = {};
  private labelOrder: number[];
  hovered = -1;
  selected = -1;
  onHover: (s: number, x: number, y: number) => void = () => {};
  onSelect: (s: number) => void = () => {};
  onScale: (metres: number, px: number) => void = () => {};

  constructor(private host: HTMLElement, base: HTMLCanvasElement, private top: HTMLCanvasElement, private stations: Station[], geo: GeoFile) {
    this.base = base.getContext("2d")!;
    this.dots = top.getContext("2d")!;
    this.labelOrder = stations.map((_, i) => i).sort((a, b) => stations[a].rank - stations[b].rank);
    this.pts = stations.map((s) => project(s.lon, s.lat));
    const xs = this.pts.map((p) => p[0]);
    const ys = this.pts.map((p) => p[1]);
    this.box = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];

    const add = (path: Path2D, enc: number[], close: boolean) => {
      decode(enc, geo.origin, geo.scale).forEach(([lon, lat], i) => {
        const [x, y] = project(lon, lat);
        if (i) path.lineTo(x, y);
        else path.moveTo(x, y);
      });
      if (close) path.closePath();
    };
    for (const l of geo.land) for (const r of l.rings) add(l.nyc ? this.land : this.far, r, true);
    for (const p of geo.parks) for (const r of p.rings) add(this.parks, r, true);
    for (const [k, list] of Object.entries(geo.roads)) {
      this.roads[k] = new Path2D();
      for (const r of list) add(this.roads[k], r, false);
    }

    this.readTheme();
    new ResizeObserver(() => this.resize()).observe(host);
    this.resize();
    this.bind();
    document.fonts.ready.then(() => this.invalidateBase());
  }

  readTheme() {
    const cs = getComputedStyle(document.documentElement);
    for (const k of ["water", "land", "far", "shore", "park", "street", "avenue", "highway", "text", "muted", "map-label", "water-label", "park-label", "ring", "bg", "miss"]) {
      this.vars[k] = cs.getPropertyValue("--" + k).trim();
    }
    this.invalidateBase();
  }

  /** New values for the current hour; markers ease from where they are now. */
  setMarks(m: Marks, animate: boolean) {
    this.from = animate && this.marks && !reduced.matches ? this.current() : null;
    this.tweenStart = performance.now();
    this.marks = m;
    this.request();
  }

  select(s: number, reveal: boolean) {
    this.selected = s;
    if (s >= 0 && reveal) {
      const [x, y] = this.screen(s);
      const m = 60;
      if (x < m || y < m || x > this.w - m || y > this.h - m) {
        const k = Math.max(this.view.k, this.kFit * 1.8);
        this.flyTo({ k, x: this.w / 2 - this.pts[s][0] * k, y: this.h / 2 - this.pts[s][1] * k });
      }
    }
    this.request();
  }

  fit() {
    this.touched = false;
    this.flyTo(fitView(this.box, this.w, this.h, this.pad()));
  }

  zoom(f: number) {
    this.touched = true;
    this.flyTo(this.clamp(zoomAt(this.fly?.to ?? this.view, f, this.w / 2, this.h / 2, this.kFit * 0.55, this.kFit * 16)));
  }

  private pad() {
    return Math.min(44, this.h * 0.08);
  }

  private screen(s: number): [number, number] {
    const [x, y] = this.pts[s];
    return [x * this.view.k + this.view.x, y * this.view.k + this.view.y];
  }

  /** Keep the station area reachable: its box always overlaps the middle of the viewport. */
  private clamp(v: View): View {
    const [x0, y0, x1, y1] = this.box;
    const mx = this.w * 0.35;
    const my = this.h * 0.35;
    return {
      k: v.k,
      x: Math.min(this.w - mx - x0 * v.k, Math.max(mx - x1 * v.k, v.x)),
      y: Math.min(this.h - my - y0 * v.k, Math.max(my - y1 * v.k, v.y)),
    };
  }

  private flyTo(to: View) {
    if (reduced.matches) {
      this.view = to;
      this.invalidateBase();
      return;
    }
    this.fly = { from: this.view, to, start: performance.now() };
    this.request();
  }

  private resize() {
    const r = this.host.getBoundingClientRect();
    if (!r.width || !r.height) return;
    const cx = (this.w / 2 - this.view.x) / this.view.k;
    const cy = (this.h / 2 - this.view.y) / this.view.k;
    this.w = r.width;
    this.h = r.height;
    const dpr = Math.min(devicePixelRatio || 1, 2.5);
    for (const c of [this.base, this.dots]) {
      c.canvas.width = Math.round(this.w * dpr);
      c.canvas.height = Math.round(this.h * dpr);
    }
    const f = fitView(this.box, this.w, this.h, this.pad());
    this.kFit = f.k;
    this.view = this.touched ? this.clamp({ k: this.view.k, x: this.w / 2 - cx * this.view.k, y: this.h / 2 - cy * this.view.k }) : f;
    this.fly = null;
    this.invalidateBase();
  }

  private invalidateBase() {
    this.baseDirty = true;
    this.request();
  }

  private request() {
    if (!this.frame) this.frame = requestAnimationFrame((t) => this.draw(t));
  }

  private current() {
    const m = this.marks!;
    if (!this.from) return { t: m.t, size: m.size };
    const u = Math.min(1, (performance.now() - this.tweenStart) / TWEEN_MS);
    const e = 1 - (1 - u) ** 3;
    const mix = (a: number[], b: number[]) => b.map((v, i) => a[i] + (v - a[i]) * e);
    return { t: mix(this.from.t, m.t), size: mix(this.from.size, m.size) };
  }

  private draw(now: number) {
    this.frame = 0;
    if (this.fly) {
      const u = Math.min(1, Math.max(0, (now - this.fly.start) / 420));
      const e = 1 - (1 - u) ** 3;
      const { from, to } = this.fly;
      // interpolate zoom geometrically and keep the focus moving with it
      const k = from.k * (to.k / from.k) ** e;
      const g = to.k === from.k ? e : (k - from.k) / (to.k - from.k);
      this.view = { k, x: from.x + (to.x - from.x) * g, y: from.y + (to.y - from.y) * g };
      this.baseDirty = true;
      if (u >= 1) this.fly = null;
    }
    if (this.baseDirty) {
      this.drawBase();
      this.baseDirty = false;
    }
    this.drawDots(now);
    const tweening = this.from && now - this.tweenStart < TWEEN_MS;
    if (!tweening) this.from = null;
    const pulsing = this.marks?.showDispatch && !reduced.matches && !document.hidden;
    if (this.fly || tweening || pulsing) this.request();
  }

  private drawBase() {
    const { base: c, vars: v, view } = this;
    const dpr = c.canvas.width / this.w;
    const z = view.k / this.kFit;
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = v.water;
    c.fillRect(0, 0, c.canvas.width, c.canvas.height);
    c.setTransform(dpr * view.k, 0, 0, dpr * view.k, dpr * view.x, dpr * view.y);
    const px = 1 / view.k;
    c.lineJoin = "round";
    c.lineCap = "round";
    c.fillStyle = v.far;
    c.fill(this.far, "evenodd");
    c.fillStyle = v.land;
    c.fill(this.land, "evenodd");
    c.save();
    c.clip(this.land, "evenodd");
    c.fillStyle = v.park;
    c.fill(this.parks, "evenodd");
    c.restore();

    const line = (name: string, width: number, alpha: number) => {
      if (alpha <= 0) return;
      c.globalAlpha = alpha;
      c.strokeStyle = v[name];
      c.lineWidth = width * px;
      c.stroke(this.roads[name]);
      c.globalAlpha = 1;
    };
    const grow = Math.min(3.2, z ** 0.55);
    line("street", 0.6 * grow, Math.min(1, 0.45 + (z - 1) * 0.5));
    line("avenue", 0.9 * grow, 1);
    line("highway", 1.3 * grow, 1);
    c.strokeStyle = v.shore;
    c.lineWidth = px;
    c.stroke(this.land);
    c.stroke(this.far);

    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.textAlign = "center";
    c.textBaseline = "middle";
    for (const l of LABELS) {
      const [wx, wy] = project(l.lon, l.lat);
      const x = wx * view.k + view.x;
      const y = wy * view.k + view.y;
      if (x < -80 || y < -80 || x > this.w + 80 || y > this.h + 80) continue;
      c.save();
      c.translate(x, y);
      c.rotate(l.rot ?? 0);
      const size = (l.kind === "land" ? 12 : 11.5) * Math.min(1.5, Math.max(0.85, z ** 0.35));
      c.font = (l.kind === "land" ? "600 " : "italic 400 ") + size + "px 'Overpass Variable', sans-serif";
      if ("letterSpacing" in c) c.letterSpacing = l.kind === "land" ? "3px" : "0.6px";
      c.fillStyle = l.kind === "land" ? v["map-label"] : l.kind === "water" ? v["water-label"] : v["park-label"];
      c.fillText(l.text, 0, 0);
      c.restore();
    }

    // scale bar: the largest round distance under 110 px
    const [, lat] = unproject((this.w / 2 - view.x) / view.k, (this.h / 2 - view.y) / view.k);
    const mpp = metresPerUnit(lat) / view.k;
    const m = [50, 100, 200, 500, 1000, 2000, 5000, 10000].filter((d) => d / mpp <= 110).pop() ?? 50;
    this.onScale(m, m / mpp);
  }

  private radius(size: number) {
    return (3 + 6.5 * size) * Math.min(2.4, (this.view.k / this.kFit) ** 0.42) * Math.min(1.1, Math.max(0.72, this.h / 640));
  }

  private drawDots(now: number) {
    const { dots: c, marks: m, vars: v } = this;
    const dpr = c.canvas.width / this.w;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, this.w, this.h);
    if (!m) return;
    const cur = this.current();
    const order = cur.size.map((_, i) => i).sort((a, b) => cur.size[a] - cur.size[b]);
    const dim = m.showDispatch;

    if (dim && !reduced.matches) {
      const u = (now % 1900) / 1900;
      c.strokeStyle = v.ring;
      c.lineWidth = 1.2;
      for (const i of m.picks) {
        const [x, y] = this.screen(i);
        c.globalAlpha = 0.45 * (1 - u) ** 2;
        c.beginPath();
        c.arc(x, y, this.radius(cur.size[i]) + 3 + u * 11, 0, 7);
        c.stroke();
      }
      c.globalAlpha = 1;
    }

    for (const i of order) {
      const [x, y] = this.screen(i);
      const r = this.radius(cur.size[i]);
      c.beginPath();
      c.arc(x, y, r, 0, 7);
      c.fillStyle = m.color(cur.t[i]);
      c.fill();
      c.strokeStyle = v.bg;
      c.lineWidth = 1;
      c.stroke();
    }

    if (dim) {
      for (const i of order) {
        const pick = m.picks.has(i);
        if (!pick && !m.truth[i]) continue;
        const [x, y] = this.screen(i);
        const r = this.radius(cur.size[i]) + 3;
        c.beginPath();
        if (pick) {
          c.arc(x, y, r, 0, 7);
          c.setLineDash(m.truth[i] ? [] : [2.5, 3]);
          c.strokeStyle = v.ring;
          c.lineWidth = m.truth[i] ? 2.4 : 1.4;
        } else {
          // event outside the top K: a cross, so it reads as "missed" without colour
          const a = Math.max(4, r * 0.62);
          c.moveTo(x - a, y - a);
          c.lineTo(x + a, y + a);
          c.moveTo(x + a, y - a);
          c.lineTo(x - a, y + a);
          // halo first, so the cross holds up on any fill
          c.strokeStyle = v.bg;
          c.lineWidth = 4.5;
          c.stroke();
          c.strokeStyle = v.miss;
          c.lineWidth = 2;
        }
        c.stroke();
        c.setLineDash([]);
      }
    }

    for (const [i, width] of [[this.hovered, 1.5], [this.selected, 2.5]] as const) {
      if (i < 0) continue;
      const [x, y] = this.screen(i);
      c.strokeStyle = v.text;
      c.lineWidth = width;
      c.beginPath();
      c.arc(x, y, this.radius(cur.size[i]) + 6.5, 0, 7);
      c.stroke();
    }

    if (this.view.k / this.kFit > 3.2) {
      c.font = "500 12px 'Overpass Variable', sans-serif";
      c.textAlign = "left";
      c.textBaseline = "middle";
      c.lineJoin = "round";
      // busiest stations claim space first; a label that would collide is left out
      const taken: [number, number, number][] = [];
      this.labelOrder.forEach((i) => {
        const s = this.stations[i];
        const [x, y] = this.screen(i);
        if (x < -20 || y < -20 || x > this.w + 20 || y > this.h + 20) return;
        const tx = x + this.radius(1) + 6;
        const end = tx + c.measureText(s.name).width;
        if (i !== this.selected && taken.some(([a, b, ty]) => tx < b + 6 && end > a - 6 && Math.abs(ty - y) < 15)) return;
        taken.push([tx, end, y]);
        c.strokeStyle = v.land;
        c.lineWidth = 4;
        c.strokeText(s.name, tx, y);
        c.fillStyle = v.text;
        c.fillText(s.name, tx, y);
      });
    }
  }

  private nearest(x: number, y: number, reach: number): number {
    let best = -1;
    let bd = reach;
    for (let i = 0; i < this.pts.length; i++) {
      const [sx, sy] = this.screen(i);
      const d = Math.hypot(sx - x, sy - y);
      if (d < bd) {
        bd = d;
        best = i;
      }
    }
    return best;
  }

  private setHover(i: number) {
    if (i !== this.hovered) {
      this.hovered = i;
      this.request();
    }
    this.top.style.cursor = i >= 0 ? "pointer" : "";
    if (i >= 0) this.onHover(i, ...this.screen(i));
    else this.onHover(-1, 0, 0);
  }

  private bind() {
    const el = this.top;
    const at = (e: { clientX: number; clientY: number }) => {
      const r = el.getBoundingClientRect();
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    };
    let moved = 0;
    const kLim = () => [this.kFit * 0.55, this.kFit * 16] as const;

    el.addEventListener("pointerdown", (e) => {
      if (e.button) return;
      el.setPointerCapture(e.pointerId);
      this.pointers.set(e.pointerId, at(e));
      if (this.pointers.size === 1) moved = 0;
      this.fly = null;
    });
    el.addEventListener("pointermove", (e) => {
      const p = at(e);
      const prev = this.pointers.get(e.pointerId);
      if (!prev) {
        this.setHover(this.nearest(p.x, p.y, 16));
        return;
      }
      const other = [...this.pointers].find(([id]) => id !== e.pointerId)?.[1];
      moved += Math.hypot(p.x - prev.x, p.y - prev.y);
      if (moved < 4 && !other) return;
      if (other) {
        const f = Math.hypot(p.x - other.x, p.y - other.y) / Math.max(1, Math.hypot(prev.x - other.x, prev.y - other.y));
        this.view = zoomAt(this.view, f, other.x, other.y, ...kLim());
      } else {
        this.view = { ...this.view, x: this.view.x + p.x - prev.x, y: this.view.y + p.y - prev.y };
        el.style.cursor = "grabbing";
      }
      this.view = this.clamp(this.view);
      this.touched = true;
      this.pointers.set(e.pointerId, p);
      this.onHover(-1, 0, 0);
      this.invalidateBase();
    });
    const end = (e: PointerEvent) => {
      if (!this.pointers.delete(e.pointerId)) return;
      el.style.cursor = "";
      if (e.type === "pointerup" && moved < 4 && !this.pointers.size) {
        const p = at(e);
        this.onSelect(this.nearest(p.x, p.y, e.pointerType === "touch" ? 26 : 16));
      }
    };
    el.addEventListener("pointerup", end);
    el.addEventListener("pointercancel", end);
    el.addEventListener("pointerleave", () => this.setHover(-1));
    el.addEventListener("dblclick", (e) => {
      const p = at(e);
      this.touched = true;
      this.flyTo(this.clamp(zoomAt(this.view, 2, p.x, p.y, ...kLim())));
    });
    el.addEventListener("wheel", (e) => {
      e.preventDefault();
      const p = at(e);
      const d = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
      this.fly = null;
      this.touched = true;
      this.view = this.clamp(zoomAt(this.view, Math.exp(-Math.max(-120, Math.min(120, d)) * (e.ctrlKey ? 0.01 : 0.0024)), p.x, p.y, ...kLim()));
      this.onHover(-1, 0, 0);
      this.invalidateBase();
    }, { passive: false });
    document.addEventListener("visibilitychange", () => !document.hidden && this.request());
  }
}
