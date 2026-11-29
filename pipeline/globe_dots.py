"""Build the dot grid for the background globe.

Samples land on a near-equal-area grid and tags each dot with its country's
ISO 3166-1 alpha-3 code. The site colours dots by stage at runtime from
countries.json, so this file only changes when the geography does.

Usage: uv run python pipeline/globe_dots.py
"""

import json
import math
import urllib.request
from pathlib import Path

NATURAL_EARTH_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
    "v5.1.2/geojson/ne_110m_admin_0_countries.geojson"
)
OUTPUT = Path(__file__).resolve().parent.parent / "site" / "public" / "globe-dots.json"
STEP_DEGREES = 1.1
LAT_MIN, LAT_MAX = -58.0, 82.0


def _point_in_ring(x: float, y: float, ring: list) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _load_polygons() -> list[tuple[str, list, tuple[float, float, float, float]]]:
    with urllib.request.urlopen(NATURAL_EARTH_URL, timeout=60) as resp:
        geo = json.load(resp)
    polygons = []
    for feature in geo["features"]:
        props = feature["properties"]
        iso = props.get("ISO_A3")
        if iso in (None, "-99"):
            iso = props.get("ADM0_A3")
        geom = feature["geometry"]
        parts = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for part in parts:
            xs = [p[0] for p in part[0]]
            ys = [p[1] for p in part[0]]
            polygons.append((iso, part, (min(xs), min(ys), max(xs), max(ys))))
    return polygons


def build() -> dict:
    polygons = _load_polygons()
    codes: list[str] = []
    index: dict[str, int] = {}
    dots = []
    lat = LAT_MIN
    while lat <= LAT_MAX:
        n = max(1, round(360 * math.cos(math.radians(lat)) / STEP_DEGREES))
        stagger = 0.5 * (int(lat / STEP_DEGREES) % 2)
        for k in range(n):
            lon = -180 + (k + stagger) * 360.0 / n
            for iso, part, (x0, y0, x1, y1) in polygons:
                if not (x0 <= lon <= x1 and y0 <= lat <= y1):
                    continue
                if not _point_in_ring(lon, lat, part[0]):
                    continue
                if any(_point_in_ring(lon, lat, hole) for hole in part[1:]):
                    continue
                if iso not in index:
                    index[iso] = len(codes)
                    codes.append(iso)
                dots.append([round(lon, 1), round(lat, 1), index[iso]])
                break
        lat += STEP_DEGREES
    return {"source": NATURAL_EARTH_URL, "iso3": codes, "dots": dots}


if __name__ == "__main__":
    data = build()
    OUTPUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"Wrote {len(data['dots'])} dots for {len(data['iso3'])} countries to {OUTPUT}")
