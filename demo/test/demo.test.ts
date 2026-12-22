import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { Bundle, Risk, Win } from "../src/data";
import { decode, fitView, project, unproject, zoomAt, type GeoFile } from "../src/geo";
import { layerValues, makeScale, ramp } from "../src/scales";
import { dispatch, isRisk, rankHour } from "../src/topk";
import { hourInfo, num, prob } from "../src/util";

const load = <T>(f: string) => JSON.parse(readFileSync(new URL("../public/data/" + f, import.meta.url), "utf8")) as T;
const bundle = load<Bundle>("nyc_forecast.json");
const storm = load<{ window: Win }>("nyc_forecast_thanksgiving.json").window;
const geo = load<GeoFile>("nyc_geo.json");
const caps = bundle.stations.map((s) => s.capacity);
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;

describe("top-K dispatch", () => {
  it("ranks by score and keeps station order on ties", () => {
    expect(rankHour([0.1, 0.5, 0.5, 0.9])).toEqual([3, 1, 2, 0]);
  });

  it("applies the 20% rule at the boundary", () => {
    expect(isRisk("drain", -10, 50, 0.2)).toBe(true);
    expect(isRisk("drain", -9, 50, 0.2)).toBe(false);
    expect(isRisk("fill", 10, 50, 0.2)).toBe(true);
  });

  // The Python export ranked unrounded scores; the browser ranks the rounded ones. Both must agree.
  it.each([["regular", bundle.window], ["thanksgiving", storm]] as [string, Win][])("matches the Python top-K metrics for the %s window", (_, win) => {
    for (const risk of ["drain", "fill"] as Risk[]) {
      for (const k of [1, 5, 10, 20, 50]) {
        const res = win.hours.map((_, h) => dispatch(win, caps, risk, h, k, bundle.model.risk_threshold));
        expect(mean(res.map((r) => r.precision))).toBeCloseTo(win.topk[risk].precision[k - 1], 3);
        expect(mean(res.flatMap((r) => (r.recall === null ? [] : [r.recall])))).toBeCloseTo(win.topk[risk].recall[k - 1], 3);
      }
    }
  });

  it("returns null recall when nothing happened", () => {
    const h = storm.hours.findIndex((_, i) => dispatch(storm, caps, "drain", i, 5, 0.2).positives === 0);
    expect(h).toBeGreaterThanOrEqual(0);
    expect(dispatch(storm, caps, "drain", h, 5, 0.2).recall).toBeNull();
  });
});

describe("projection", () => {
  it("round-trips and keeps north up", () => {
    const [x, y] = project(-73.98, 40.75);
    const [lon, lat] = unproject(x, y);
    expect(lon).toBeCloseTo(-73.98, 9);
    expect(lat).toBeCloseTo(40.75, 9);
    expect(project(-73.98, 40.76)[1]).toBeLessThan(y);
  });

  it("fits a box and zooms about the pointer", () => {
    const v = fitView([0, 0, 100, 200], 500, 500, 50);
    expect([v.k, v.x, v.y]).toEqual([2, 150, 50]);
    const z = zoomAt(v, 2, 300, 100, 0.1, 100);
    expect((300 - z.x) / z.k).toBeCloseTo((300 - v.x) / v.k, 9);
    expect(zoomAt(v, 1000, 0, 0, 1, 8).k).toBe(8);
  });

  it("decodes the basemap to coordinates around New York", () => {
    const pts = [...geo.land.flatMap((l) => l.rings), ...geo.roads.avenue].flatMap((r) => decode(r, geo.origin, geo.scale));
    expect(pts.length).toBeGreaterThan(1000);
    expect(pts.every(([lon, lat]) => lon > -74.4 && lon < -73.6 && lat > 40.4 && lat < 41)).toBe(true);
  });
});

describe("scales and labels", () => {
  it("maps every layer into 0..1 for every station-hour", () => {
    for (const win of [bundle.window, storm]) {
      for (const layer of ["risk", "forecast", "width", "error"] as const) {
        for (const target of ["net", "dep"] as const) {
          const v = layerValues(win, layer, "drain", target);
          const s = makeScale(v, layer, "drain", target);
          const t = v.flat().flatMap((d) => [s.t(d), s.size(d)]);
          expect(t.every((d) => d >= 0 && d <= 1)).toBe(true);
          expect(s.ticks.every((d, i) => !i || d > s.ticks[i - 1])).toBe(true);
        }
      }
    }
  });

  it("clamps ramps to their ends", () => {
    expect(ramp("infernoD", -1)).toEqual(ramp("infernoD", 0));
    expect(ramp("infernoD", 2)).toEqual(ramp("infernoD", 1));
  });

  it("reads hours as New York wall-clock time in any viewer zone", () => {
    expect(hourInfo("2026-11-17T08:00")).toMatchObject({ clock: "08:00", day: "Tuesday, Nov 17", context: "Morning commute", peak: true });
    expect(hourInfo("2026-11-26T18:00").context).toBe("Thanksgiving Day");
    expect(num(-0.04)).toBe("0.0");
    expect(num(-3.14)).toBe("−3.1");
    expect(prob(0.0001)).toBe("<0.1%");
  });
});
