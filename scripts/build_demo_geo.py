#!/usr/bin/env python
"""Build the demo basemap and the station -> neighborhood lookup from public geodata.

Usage:
    pip install shapely
    python scripts/build_demo_geo.py [--cache data/geo]

Writes demo/public/data/nyc_geo.json and results/station_neighborhoods.json

Sources (all public, no key):
* Borough boundaries clipped to shoreline, 2020 NTAs, park properties, street
  centerlines: NYC Open Data (gthc-hcne, 9nt8-h7nd, enfh-gkve, inkn-q76z)
* Neighbouring counties: US Census Bureau TIGERweb generalized counties

Coordinates are simplified, snapped to a 1e-5 degree grid (about 1 m) and
delta-encoded as integers, so the browser gets a small file and no tile server
is needed.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import requests
from shapely import unary_union
from shapely.geometry import LineString, MultiLineString, Point, box, shape
from shapely.ops import linemerge

ROOT = Path(__file__).resolve().parents[1]
SODA = "https://data.cityofnewyork.us/resource/{}.geojson"
TIGER = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/Generalized_ACS2023/"
    "State_County/MapServer/11/query"
)
ORIGIN = (-74.4, 40.4)
SCALE = 1e-5
LAND_BOX = box(-74.32, 40.50, -73.68, 40.96)
ROAD_BOX = box(-74.06, 40.60, -73.84, 40.86)
MINOR_BOX = box(-74.03, 40.67, -73.925, 40.80)
NYC_FIPS = {"005", "047", "061", "081", "085"}
ROAD_TYPES = {"2", "3"}  # highway, bridge


def poly_wkt(b) -> str:
    x0, y0, x1, y1 = b.bounds
    return f"POLYGON(({x0} {y0},{x1} {y0},{x1} {y1},{x0} {y1},{x0} {y0}))"


def fetch(cache: Path, name: str, url: str, params: dict) -> list[dict]:
    path = cache / f"{name}.json"
    if not path.exists():
        resp = requests.get(url, params=params, timeout=300)
        resp.raise_for_status()
        path.write_text(resp.text)
    return json.loads(path.read_text())["features"]


def encode(coords) -> list[int]:
    """[x0, y0, dx1, dy1, ...] on the integer grid, dropping repeated points."""
    out: list[int] = []
    px = py = None
    for lon, lat in coords:
        x = round((lon - ORIGIN[0]) / SCALE)
        y = round((lat - ORIGIN[1]) / SCALE)
        if px is None:
            out += [x, y]
        elif (x, y) != (px, py):
            out += [x - px, y - py]
        px, py = x, y
    return out


def rings(geom, tol: float, min_area: float) -> list[list[int]]:
    geom = geom.simplify(tol)
    polys = getattr(geom, "geoms", [geom])
    out = []
    for p in polys:
        if p.geom_type != "Polygon" or p.area < min_area:
            continue
        out.append(encode(p.exterior.coords))
        out += [encode(i.coords) for i in p.interiors if abs(LineString(i.coords).length) > 0.004]
    return out


def lines(groups: dict[str, list], tol: float, min_len: float) -> list[list[int]]:
    out = []
    for parts in groups.values():
        merged = linemerge(MultiLineString(parts)) if len(parts) > 1 else parts[0]
        for ln in getattr(merged, "geoms", [merged]):
            if ln.length >= min_len:
                enc = encode(ln.simplify(tol).coords)
                if len(enc) >= 4:
                    out.append(enc)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "data" / "geo"))
    cache = Path(ap.parse_args().cache)
    cache.mkdir(parents=True, exist_ok=True)

    boro = fetch(cache, "boroughs", SODA.format("gthc-hcne"), {})
    nta = fetch(cache, "nta", SODA.format("9nt8-h7nd"), {"$limit": 400})
    parks = fetch(cache, "parks", SODA.format("enfh-gkve"), {"$limit": 3000, "$where": "acres::number > 5"})
    select = "the_geom,rw_type,streetwidth,full_street_name"
    major = fetch(cache, "streets_major", SODA.format("inkn-q76z"), {
        "$limit": 60000, "$select": select,
        "$where": f"intersects(the_geom,'{poly_wkt(ROAD_BOX)}') and (streetwidth::number >= 60 or rw_type in ('2','3'))",
    })
    minor = fetch(cache, "streets_minor", SODA.format("inkn-q76z"), {
        "$limit": 60000, "$select": select,
        "$where": f"intersects(the_geom,'{poly_wkt(MINOR_BOX)}') and rw_type='1' and streetwidth::number < 60",
    })
    x0, y0, x1, y1 = LAND_BOX.bounds
    counties = fetch(cache, "counties", TIGER, {
        "where": "STATE IN ('34','36','09')", "geometry": f"{x0},{y0},{x1},{y1}",
        "geometryType": "esriGeometryEnvelope", "inSR": "4326", "outSR": "4326",
        "spatialRel": "esriSpatialRelIntersects", "outFields": "STATE,COUNTY,NAME", "f": "geojson",
    })

    def clean(f):
        return shape(f["geometry"]).buffer(0)

    land = [
        {"name": f["properties"]["boroname"], "nyc": True,
         "rings": rings(clean(f).intersection(LAND_BOX), 6e-5, 2e-7)}
        for f in boro
    ]
    # the generalized county edge overlaps the detailed NYC shoreline slightly; cut it back
    nyc = unary_union([clean(f) for f in boro]).buffer(0.0015)
    for f in counties:
        p = f["properties"]
        if p["STATE"] == "36" and p["COUNTY"] in NYC_FIPS:
            continue
        r = rings(clean(f).intersection(LAND_BOX).difference(nyc), 1e-4, 1e-6)
        if r:
            land.append({"name": p["NAME"], "nyc": False, "rings": r})

    green = []
    for f in parks:
        g = clean(f)
        acres = float(f["properties"]["acres"])
        if g.intersects(ROAD_BOX) and acres >= 8:
            r = rings(g, 5e-5, 1e-8)
            if r:
                green.append({"name": f["properties"]["signname"], "acres": round(acres, 1), "rings": r})
    green.sort(key=lambda d: -d["acres"])

    highway, avenue, street = defaultdict(list), defaultdict(list), defaultdict(list)
    for f in major:
        p = f["properties"]
        bucket = highway if p["rw_type"] in ROAD_TYPES else avenue if p["rw_type"] == "1" else None
        if bucket is not None:
            for ln in shape(f["geometry"]).geoms:
                bucket[p.get("full_street_name") or ""].append(ln)
    for f in minor:
        for ln in shape(f["geometry"]).geoms:
            street[f["properties"].get("full_street_name") or ""].append(ln)

    geo = {
        "origin": ORIGIN, "scale": SCALE,
        "encoding": "[x0,y0,dx1,dy1,...] integers; lon = origin[0] + x*scale, lat = origin[1] + y*scale",
        "sources": [
            "NYC Open Data: Borough Boundaries (gthc-hcne), 2020 NTAs (9nt8-h7nd), Parks Properties (enfh-gkve), Street Centerline (inkn-q76z)",
            "U.S. Census Bureau TIGERweb: generalized counties (ACS 2023)",
        ],
        "land": land, "parks": green,
        "roads": {
            "highway": lines(highway, 5e-5, 8e-4),
            "avenue": lines(avenue, 4e-5, 1.2e-3),
            "street": lines(street, 4e-5, 1.2e-3),
        },
    }
    out = ROOT / "demo" / "public" / "data" / "nyc_geo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(geo, separators=(",", ":")) + "\n")

    stations = json.loads((ROOT / "results" / "top150_stations.json").read_text())
    stations = stations if isinstance(stations, list) else stations["stations"]
    areas = [(clean(f), f["properties"]) for f in nta]
    hoods = {}
    for s in stations:
        pt = Point(s["lon"], s["lat"])
        # piers can sit just outside the shoreline-clipped NTA, so take the nearest polygon
        geom, p = min(areas, key=lambda a: a[0].distance(pt))
        hoods[str(s["station_id"])] = {"borough": p["boroname"], "neighborhood": p["ntaname"]}
    (ROOT / "results" / "station_neighborhoods.json").write_text(json.dumps(hoods, indent=1) + "\n")
    print({k: len(v) for k, v in geo["roads"].items()}, len(land), len(green), out.stat().st_size, len(hoods))


if __name__ == "__main__":
    main()
