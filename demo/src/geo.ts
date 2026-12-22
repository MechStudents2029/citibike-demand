/** Web Mercator projection and decoding of the delta-encoded basemap. */

export interface GeoFile {
  origin: [number, number];
  scale: number;
  land: { name: string; nyc: boolean; rings: number[][] }[];
  parks: { name: string; acres: number; rings: number[][] }[];
  roads: Record<"highway" | "avenue" | "street", number[][]>;
}

export interface View {
  k: number;
  x: number;
  y: number;
}

const RAD = Math.PI / 180;
const LON0 = -74;
const LAT0 = 40.73;
/** World units per radian. It keeps the city within a few thousand units, which float32 paths hold exactly enough. */
const UNIT = 1e6;

const mercY = (lat: number) => Math.log(Math.tan(Math.PI / 4 + (lat * RAD) / 2));
const Y0 = mercY(LAT0);

/** lon/lat to world units, y pointing down. */
export function project(lon: number, lat: number): [number, number] {
  return [(lon - LON0) * RAD * UNIT, (Y0 - mercY(lat)) * UNIT];
}

export function unproject(x: number, y: number): [number, number] {
  const lat = (2 * Math.atan(Math.exp(Y0 - y / UNIT)) - Math.PI / 2) / RAD;
  return [x / UNIT / RAD + LON0, lat];
}

/** Ground metres covered by one world unit at a latitude. */
export const metresPerUnit = (lat: number) => (6371008.8 * Math.cos(lat * RAD)) / UNIT;

/** [x0, y0, dx1, dy1, ...] to absolute [lon, lat] pairs. */
export function decode(enc: number[], origin: [number, number], scale: number): [number, number][] {
  const out: [number, number][] = [];
  let x = 0;
  let y = 0;
  for (let i = 0; i < enc.length; i += 2) {
    x += enc[i];
    y += enc[i + 1];
    out.push([origin[0] + x * scale, origin[1] + y * scale]);
  }
  return out;
}

/** View that centres a world-space box inside a viewport with padding. */
export function fitView(box: [number, number, number, number], w: number, h: number, pad: number): View {
  const [x0, y0, x1, y1] = box;
  const k = Math.min(Math.max(w - 2 * pad, 40) / (x1 - x0), Math.max(h - 2 * pad, 40) / (y1 - y0));
  return { k, x: w / 2 - (k * (x0 + x1)) / 2, y: h / 2 - (k * (y0 + y1)) / 2 };
}

/** Zoom by a factor while the world point under (px, py) stays put. */
export function zoomAt(v: View, factor: number, px: number, py: number, kMin: number, kMax: number): View {
  const k = Math.min(kMax, Math.max(kMin, v.k * factor));
  const f = k / v.k;
  return { k, x: px - (px - v.x) * f, y: py - (py - v.y) * f };
}
