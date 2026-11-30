"""Background map of Budapest from OpenStreetMap, for the final report.

    python -m experiments.osm_basemap        # -> data/osm_map/budapest.png, budapest.json

Draws rivers and lakes, parks and forests, the road network and the rail lines
of ``cache/geofabrik/hungary-latest.osm.pbf`` (needs ``pip install osmium``).
The picture is committed, so the report needs neither the map file nor the
internet.  Map data (c) OpenStreetMap contributors, ODbL.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PBF = ROOT / "cache" / "geofabrik" / "hungary-latest.osm.pbf"
OUT = ROOT / "data" / "osm_map"
BOX = (18.925, 47.352, 19.265, 47.62)          # west, south, east, north
WIDTH = 1500                                    # pixels
LAND, WATER, GREEN, RAIL = "#f4f2ec", "#a9cfe3", "#d5e6c8", "#c9c4bc"
ROADS = {"motorway": ("#e8935f", 2.6), "trunk": ("#eaa77b", 2.4), "primary": ("#f0c27f", 2.1), "secondary": ("#f3d9a0", 1.6),
         "tertiary": ("#ffffff", 1.25), "unclassified": ("#ffffff", 0.7), "residential": ("#ffffff", 0.7), "living_street": ("#ffffff", 0.6)}
PARKS = {("leisure", "park"), ("leisure", "nature_reserve"), ("landuse", "forest"), ("natural", "wood"), ("landuse", "cemetery"), ("landuse", "recreation_ground")}


def read() -> dict:
    import osmium

    w, s, e, n = BOX
    pad = 0.02
    inside = lambda lon, lat: w - pad <= lon <= e + pad and s - pad <= lat <= n + pad  # noqa: E731
    out: dict = {"water": [], "green": [], "roads": {k: [] for k in ROADS}, "rail": [], "places": []}

    class Handler(osmium.SimpleHandler):
        def node(self, nd):
            if nd.tags.get("place") in ("suburb", "quarter", "town") and nd.tags.get("name") and inside(nd.location.lon, nd.location.lat):
                out["places"].append((nd.tags["name"], nd.tags["place"], nd.location.lon, nd.location.lat))

        def way(self, wy):
            kind = (wy.tags.get("highway") or "").removesuffix("_link")
            rail = wy.tags.get("railway") == "rail" and "service" not in wy.tags
            if kind not in ROADS and not rail:
                return
            line = [(p.lon, p.lat) for p in wy.nodes if p.location.valid()]
            if len(line) > 1 and any(inside(*p) for p in line):
                (out["rail"] if rail else out["roads"][kind]).append(line)

        def area(self, a):
            water = a.tags.get("natural") == "water" or a.tags.get("waterway") == "riverbank"
            if not water and not any(a.tags.get(k) == v for k, v in PARKS):
                return
            for ring in a.outer_rings():
                line = [(p.lon, p.lat) for p in ring if p.location.valid()]
                if len(line) > 3 and any(inside(*p) for p in line):
                    holes = [[(p.lon, p.lat) for p in h if p.location.valid()] for h in a.inner_rings(ring)]
                    out["water" if water else "green"].append((line, holes))

    Handler().apply_file(str(PBF), locations=True)
    return out


def draw(parts: dict, path: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PathCollection
    from matplotlib.path import Path as Poly

    w, s, e, n = BOX
    stretch = 1 / math.cos(math.radians((s + n) / 2))
    height = round(WIDTH * (n - s) * stretch / (e - w))
    fig = plt.figure(figsize=(WIDTH / 100, height / 100), dpi=100, facecolor=LAND)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(w, e)
    ax.set_ylim(s, n)
    ax.set_axis_off()

    def shapes(areas: list, color: str, z: int) -> None:
        paths = []
        for outer, holes in areas:
            pts, codes = [], []
            for ring in [outer, *holes]:
                if len(ring) > 3:
                    pts += ring
                    codes += [Poly.MOVETO] + [Poly.LINETO] * (len(ring) - 2) + [Poly.CLOSEPOLY]
            paths.append(Poly(pts, codes))
        ax.add_collection(PathCollection(paths, facecolor=color, edgecolor="none", zorder=z))

    shapes(parts["green"], GREEN, 1)
    shapes(parts["water"], WATER, 2)
    ax.add_collection(LineCollection(parts["rail"], colors=RAIL, linewidths=0.9, linestyles=(0, (4, 2)), zorder=3))
    for i, (kind, (color, width)) in enumerate(reversed(ROADS.items())):
        if width >= 1.2:
            ax.add_collection(LineCollection(parts["roads"][kind], colors="#d9cdb8", linewidths=width + 0.9, zorder=4 + i))
        ax.add_collection(LineCollection(parts["roads"][kind], colors=color, linewidths=width, zorder=4 + i + 0.5))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    from PIL import Image

    Image.open(path).convert("RGB").quantize(128).save(path, optimize=True)
    return {"box": BOX, "width": WIDTH, "height": height, "source": "OpenStreetMap contributors (Geofabrik Hungary)",
            "places": sorted({(a, b, round(x, 5), round(y, 5)) for a, b, x, y in parts["places"]})}


def main() -> None:
    info = draw(read(), OUT / "budapest.png")
    (OUT / "budapest.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(OUT / "budapest.png", info["width"], info["height"], len(info["places"]), "places")


if __name__ == "__main__":
    main()
