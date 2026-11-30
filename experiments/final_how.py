"""How the project works, in technical terms, and the OpenStreetMap map (experiments/final_report.py).

The 2-opt example and the costs of the stages are computed with the real solver
code on the main dataset; the map is ``data/osm_map`` (experiments/osm_basemap.py).
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path

from experiments import final_charts as fc

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "data" / "osm_map"
LABELS = {"Belváros", "Óbuda", "Újpest", "Kispest", "Kelenföld", "Rákospalota", "Budafok", "Hűvösvölgy", "Rákoskeresztúr", "Békásmegyer", "Angyalföld", "Mátyásföld"}


class Base:
    """The committed OpenStreetMap picture and its position."""

    def __init__(self) -> None:
        self.info = json.loads((MAP / "budapest.json").read_text(encoding="utf-8"))
        self.png = base64.b64encode((MAP / "budapest.png").read_bytes()).decode("ascii")
        self.w, self.s, self.e, self.n = self.info["box"]
        self.ratio = self.info["height"] / self.info["width"]

    def xy(self, lat: float, lon: float) -> tuple[float, float]:
        """Position in units of the map's width: x 0..1, y 0..ratio."""
        return (lon - self.w) / (self.e - self.w), (self.n - lat) / (self.n - self.s) * self.ratio

    def symbol(self) -> str:
        return f'<image id="osm" width="1000" height="{1000 * self.ratio:.1f}" preserveAspectRatio="none" href="data:image/png;base64,{self.png}"/>'


def house(x: float, y: float, k: float = 1.0) -> str:
    return f'<path transform="translate({x:.1f},{y:.1f}) scale({k})" d="M-11,9 v-12 l11,-9 l11,9 v12 z" fill="{fc.INK}" stroke="#fff" stroke-width="2"><title>depot</title></path>'


def halo(x: float, y: float, s: str, size: int, color: str, anchor: str = "middle", weight: int = 600) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}" stroke="#fff" stroke-width="3.5" '
            f'stroke-opacity=".85" paint-order="stroke">{fc.esc(s)}</text>')


def customer_map(base: Base, data, orders: list[dict], addresses: list[str]) -> str:
    """Every customer on the real map; the area of a dot is the volume of the order."""
    pos = lambda lat, lon: tuple(1000 * v for v in base.xy(lat, lon))  # noqa: E731
    h = 1000 * base.ratio
    out = [f"<defs>{base.symbol()}</defs>", '<use href="#osm"/>']
    cells: dict[int, float] = {int(o["location_id"]): float(o["total_volume_m3"]) for o in orders}
    for c in sorted(cells, key=lambda c: -cells[c]):
        x, y = pos(float(data.lat[c]), float(data.lon[c]))
        r = 3.6 + 6.4 * (cells[c] / max(cells.values())) ** 0.5
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fc.TUNED}" fill-opacity=".88" stroke="#fff" stroke-width="1.4"><title>{fc.esc(addresses[c])}: {cells[c]:.2f} m³</title></circle>')
    for name, _, lon, lat in base.info["places"]:
        x, y = pos(lat, lon)
        if name in LABELS and 70 < x < 930 and 20 < y < h - 20:
            out.append(halo(x, y, name, 15, "#4a5a64"))
    x, y = pos(float(data.lat[0]), float(data.lon[0]))
    out += [house(x, y, 1.5), halo(x, y + 36, "Depot", 17, fc.INK)]
    ly, lx = 18, 746
    out += [f'<rect x="{lx}" y="{ly}" width="236" height="66" rx="8" fill="#fff" fill-opacity=".92" stroke="{fc.LINE}"/>', f'<circle cx="{lx + 20}" cy="{ly + 22}" r="4.5" fill="{fc.TUNED}"/>', f'<circle cx="{lx + 38}" cy="{ly + 22}" r="9" fill="{fc.TUNED}"/>',
            fc.text(lx + 56, ly + 27, "customer, size = volume", size=14, color=fc.INK), house(lx + 28, ly + 49, 0.7), fc.text(lx + 56, ly + 54, "depot", size=14, color=fc.INK),
            f'<rect x="742" y="{h - 34:.0f}" width="246" height="24" rx="5" fill="#fff" fill-opacity=".88"/>', fc.text(980, h - 17, "© OpenStreetMap contributors", "end", 14)]
    return fc.svg(h, out, "Map of Budapest with all customers")


# ---------------------------------------------------------------------------
# Real example
# ---------------------------------------------------------------------------
def example(data) -> dict:
    """One start plan through the decoder, and its trip that 2-opt shortens most."""
    from src import pso
    from src.decoder import decode_tour

    m = pso.MemeticPSO(data, pso.PSOConfig(seed=1, swarm_size=1, verbose=False))
    tour = pso.volume_aware_nearest_neighbor_tour(data)
    plan = decode_tour(data, tour, m.fast_decoder)
    better = pso.improve_solution_trips(data, plan, m.fast_decoder, passes=1)
    total = lambda q, a: float(sum(a[i, j] for i, j in zip([0, *q], [*q, 0])))  # noqa: E731
    trips = [(list(t.customers), pso.two_opt_order(list(t.customers), data.leg_cost, data.symmetric)) for t in plan.trips]
    old, new = max(trips, key=lambda t: total(t[0], data.leg_cost) - total(t[1], data.leg_cost))
    return {"before": float(plan.objective), "after": float(better.objective), "old": old, "new": new, "trips": len(plan.trips),
            "km": (total(old, data.distance), total(new, data.distance)), "eur": (total(old, data.leg_cost), total(new, data.leg_cost))}


def streets(data, dataset: Path, orders: list[list[int]]) -> list[list[tuple[float, float]]] | None:
    """Street lines (lat, lon) of the trips, from the saved file or routed on the OpenStreetMap extract; None without both."""
    saved = MAP / "two_opt_routes.json"
    if saved.exists():
        old = json.loads(saved.read_text(encoding="utf-8"))
        if old["orders"] == orders:
            return old["lines"]
    osm = ROOT / "cache" / "budapest_osm.json"
    if not osm.exists():
        return None
    from src.road_geometry import trip_geometry

    meta = json.loads((dataset / "road_meta.json").read_text(encoding="utf-8"))
    coords = [[float(a), float(b)] for a, b in zip(data.lon, data.lat)]
    geo = trip_geometry([{"vehicle_id": 0, "customers": o} for o in orders], json.loads(osm.read_text(encoding="utf-8")), meta, coords, data.distance, data.duration)
    lines = [[p for leg in t["legs"] for p in leg["points"]] for t in geo["trips"]]
    saved.write_text(json.dumps({"source": "OpenStreetMap contributors", "summary": geo["summary"], "orders": orders, "lines": lines}), encoding="utf-8")
    return lines


def spread(points: list[tuple[float, float]], gap: float, size: float) -> list[tuple[float, float]]:
    """Move labels that overlap apart, as little as needed."""
    out = [list(p) for p in points]
    for _ in range(400):
        moved = False
        for a in range(len(out)):
            for b in range(a):
                dx, dy = out[a][0] - out[b][0], out[a][1] - out[b][1]
                d = math.hypot(dx, dy)
                if d < gap - 0.01:
                    if d < 0.01:
                        dx, dy, d = 1.0, 0.3 * (a - b), math.hypot(1.0, 0.3 * (a - b))
                    k = (gap - d) / 2 / d
                    for q, sign in ((out[a], 1), (out[b], -1)):
                        q[0] = min(max(q[0] + sign * dx * k, 12), size - 12)
                        q[1] = min(max(q[1] + sign * dy * k, 12), size - 12)
                    moved = True
        if not moved:
            break
    return [tuple(p) for p in out]


def arrows(path: list[tuple[float, float]], every: float, color: str) -> list[str]:
    """Small arrow heads along a line, in driving direction."""
    out, left = [], every / 2
    for (x1, y1), (x2, y2) in zip(path, path[1:]):
        d = math.hypot(x2 - x1, y2 - y1)
        at = left
        while at < d:
            x, y, turn = x1 + (x2 - x1) * at / d, y1 + (y2 - y1) * at / d, math.degrees(math.atan2(y2 - y1, x2 - x1))
            out.append(f'<path transform="translate({x:.1f},{y:.1f}) rotate({turn:.0f})" d="M-5,-5.5 L6,0 L-5,5.5 L-2.2,0 z" fill="{color}" stroke="#fff" stroke-width="1.2"/>')
            at += every
        left = at - d
    return out


def two_opt_map(base: Base, data, ex: dict, lines: list | None) -> str:
    """The same trip before and after 2-opt, side by side on the map, along the streets."""
    place = lambda c: (float(data.lat[c]), float(data.lon[c]))  # noqa: E731
    orders = (ex["old"], ex["new"])
    geo = lines or [[place(c) for c in (0, *o, 0)] for o in orders]
    pts = [base.xy(*p) for g in geo for p in g]
    x0, x1, y0, y1 = min(p[0] for p in pts), max(p[0] for p in pts), min(p[1] for p in pts), max(p[1] for p in pts)
    size = max(x1 - x0, y1 - y0) * 1.1
    left, top = min(max((x0 + x1 - size) / 2, 0), max(0, 1 - size)), min(max((y0 + y1 - size) / 2, 0), max(0, base.ratio - size))
    w, out = 490, []
    f = w / size
    at = lambda p: tuple((v - o) * f for v, o in zip(base.xy(*p), (left, top)))  # noqa: E731
    for k, (order, color, title) in enumerate(zip(orders, ("#b4456f", "#1c7f5c"), (f"Before: {ex['km'][0]:.1f} km", f"After 2-opt: {ex['km'][1]:.1f} km"))):
        path = [at(p) for p in geo[k]]
        line = " ".join(f"{a:.1f},{b:.1f}" for a, b in path)
        stops = [at(place(q)) for q in order]
        tags = spread(stops, 20, w)
        out += [f'<clipPath id="cp{k}"><rect width="{w}" height="{w}" rx="8"/></clipPath>', f'<g transform="translate({510 * k},34)"><g clip-path="url(#cp{k})">',
                f'<g transform="scale({f / 1000:.4f}) translate({-1000 * left:.2f},{-1000 * top:.2f})"><use href="#osm"/></g><rect width="{w}" height="{w}" fill="#fff" fill-opacity=".35"/>',
                f'<polyline points="{line}" fill="none" stroke="#fff" stroke-width="6" stroke-linejoin="round" stroke-opacity=".9"/>',
                f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round" stroke-opacity=".9"/>', *arrows(path, 70, color)]
        out += [fc.line(*a, *b, fc.INK, 1.2) for a, b in zip(stops, tags) if math.dist(a, b) > 9]
        for n, (a, b) in enumerate(zip(stops, tags), 1):
            out += [f'<circle cx="{a[0]:.1f}" cy="{a[1]:.1f}" r="3" fill="{fc.INK}"/>', f'<circle cx="{b[0]:.1f}" cy="{b[1]:.1f}" r="9.5" fill="{color}" stroke="#fff" stroke-width="1.5"><title>stop {n}</title></circle>',
                    fc.text(b[0], b[1] + 4.2, n, "middle", 11.5, "#ffffff", True)]
        out += [house(*at(place(0)), 1.1), f'</g><rect width="{w}" height="{w}" rx="8" fill="none" stroke="{fc.LINE}" stroke-width="1.5"/></g>', fc.text(510 * k, 20, title, size=17, color=fc.INK, bold=True)]
    return fc.svg(w + 36, out, "One trip before and after 2-opt")


# ---------------------------------------------------------------------------
# Schematic pictures
# ---------------------------------------------------------------------------
def route_steps() -> str:
    """Tour, Split, vans, 2-opt on twelve example customers."""
    tour = [7, 3, 11, 1, 9, 5, 12, 2, 8, 4, 10, 6]
    cuts, vans, order = [(0, 4), (4, 9), (9, 12)], [0, 2, 1], [[7, 11, 3, 1], [9, 5, 2, 12, 8], [4, 10, 6]]
    out, left, gap = [], 250, 58

    def badge(y: float, n: int, title: str, sub: str) -> None:
        out.extend([f'<circle cx="17" cy="{y}" r="16" fill="{fc.INK}"/>', fc.text(17, y + 5.5, n, "middle", 15, "#ffffff", True), fc.text(46, y - 2, title, size=16, color=fc.INK, bold=True), fc.text(46, y + 18, sub, size=13)])

    def chain(y: float, ids: list[int], x: float, color: str) -> None:
        out.append(fc.line(x, y, x + gap * (len(ids) - 1), y, color, 3))
        for i, c in enumerate(ids):
            out.extend([f'<circle cx="{x + gap * i:.0f}" cy="{y}" r="18" fill="{color}" stroke="#fff" stroke-width="2"/>', fc.text(x + gap * i, y + 5, c, "middle", 14, fc.text_on(color), True)])

    badge(40, 1, "Big tour", "one order of all customers")
    chain(40, tour, left + 18, "#8497a3")
    badge(140, 2, "Split", "best cuts into trips")
    for k, (a, b) in enumerate(cuts):
        chain(140, tour[a:b], left + 18 + gap * a, fc.VANS[k])
        if k:
            x = left + 18 + gap * a - gap / 2
            out.extend([fc.line(x, 112, x, 168, fc.INK, 2, "5 4"), fc.text(x, 106, "cut", "middle", 12)])
    badge(240, 3, "Assign", "the cheapest van that fits")
    names = ["Caddy", "Sprinter", "MAN TGL"]
    for k, (a, b) in enumerate(cuts):
        x, wd = left + gap * a, gap * (b - a) - 14
        out.extend([f'<rect x="{x}" y="214" width="{wd}" height="52" rx="10" fill="{fc.VANS[k]}" fill-opacity=".14" stroke="{fc.VANS[k]}" stroke-width="2"/>',
                    fc.text(x + wd / 2, 246, f"trip {k + 1}: {names[vans[k]]}", "middle", 14, fc.INK, True)])
    badge(340, 4, "2-opt", "better order inside a trip")
    for k, (a, b) in enumerate(cuts):
        chain(340, order[k], left + 18 + gap * a, fc.VANS[k])
    out.append(fc.text(left, 392, "Example with 12 customers. In trips 1 and 2 two neighbours changed places.", size=13))
    for y in (90, 190, 290):
        out.append(fc.line(0, y, 1000, y, fc.LINE, 1))
    return fc.svg(402, out, "From a tour to a plan")


def system(ex: dict, start: float, final: float) -> str:
    """What happens to the cost, stage by stage."""
    return fc.stacked([("Split and vans", [("cost of the plan", ex["before"], "#8497a3")], f"{ex['before']:,.0f} €"), ("plus 2-opt", [("cost of the plan", ex["after"], "#8497a3")], f"{ex['after']:,.0f} €"),
                       ("Best start plan", [("cost of the plan", start, "#8497a3")], f"{start:,.0f} €"), ("After the swarm", [("after the swarm", final, fc.TUNED)], f"{final:,.0f} €")], left=170)


def body(base: Base, data, payload: dict, fig) -> list[str]:
    ex = example(data)
    lines = streets(data, ROOT / payload["dataset"], [ex["old"], ex["new"]])
    hist = payload.get("history") or [{"best_score": payload["best_solution"]["objective"]}]
    start, final = float(hist[0]["best_score"]), float(payload["best_solution"]["objective"])
    box = lambda title, text: f'<section class="fig"><h3>{title}</h3>{text}</section>'  # noqa: E731
    li = lambda *items: '<ol style="max-width:none">' + "".join(f"<li>{i}</li>" for i in items) + "</ol>"  # noqa: E731
    saved = ex["km"][0] - ex["km"][1]
    return [
        '<h2 id="how">How the project works</h2>',
        box("In technical terms", "<p>The task is a <b>heterogeneous multi-trip capacitated vehicle routing problem</b> on a directed road graph, with soft limits and overtime. It is solved with a <b>discrete particle swarm</b> "
            "over giant tours (permutations of the 250 customers), in the <b>route first, cluster second</b> scheme:</p>"
            + li("<b>Road layer.</b> Dijkstra gives the time-shortest path between all pairs of addresses on the OpenStreetMap graph. The result is two asymmetric matrices: km and minutes.",
                 "<b>Encoding.</b> A particle is a permutation of the customers without any trip borders. Every permutation can be decoded, so no repair is needed.",
                 "<b>Start.</b> Nearest neighbour, polar sweep, two volume-aware versions and a randomised nearest neighbour give 80 tours.",
                 "<b>Decoding.</b> A dynamic program (Split) cuts the tour into trips, a greedy assignment with move and swap puts the trips on the five vans, and 2-opt improves the order inside each trip.",
                 "<b>Fitness.</b> Real cost (fuel, maintenance, wages, overtime premium) plus the penalties of the soft rules. Capacity is a hard limit inside the decoder; the end of the day is priced so high that breaking it never pays.",
                 "<b>Swarm move.</b> Path relinking: the particle copies 1 to 4 whole trips from its own best and from the swarm best plan. A random swap or insert keeps the swarm diverse.",
                 "<b>Stop and polish.</b> After 20,000 scored plans one short local search polishes the best plan. The route map follows the streets leg by leg.")),
        fig("How a route is planned", route_steps(), "The four steps that turn one particle into a plan with routes. They are done for each of the 20,000 scored plans.",
            "The swarm only changes the big tour. Where to cut, which van drives and in which order the stops of a trip are visited follow from the tour by fixed rules."),
        box("Split, vans and timetable in detail",
            li("<b>Split</b> is a shortest path in a graph without cycles: node <i>j</i> means that the first <i>j</i> customers are planned, and an arc from <i>i</i> to <i>j</i> is one trip with the customers between them. It finds the best cuts for this tour in O(<i>n</i> &middot; <i>L</i> &middot; <i>K</i>) steps "
               "(<i>L</i> = longest trip, <i>K</i> = vans). Running sums make every arc a constant-time calculation.",
               "<b>Assignment:</b> the trips with the biggest volume first, each to the van with the smallest extra cost that can carry it. Then single trips are moved or two are swapped while the cost falls. Overtime is counted on the whole day of a van.",
               "<b>Timetable:</b> each van starts at the depot at the start of the day, loads, visits its stops in order, unloads, returns and starts the next trip. Arrival times follow from the driving minutes and the service times.",
               "<b>Street routes:</b> the order of the stops is the plan; the line on the map is the Dijkstra path of each leg on the OpenStreetMap graph.")),
        fig("How 2-opt works", two_opt_map(base, data, ex, lines), f"A real trip of one of our start plans ({len(ex['old'])} stops), before and after 2-opt. The numbers are the order of the stops, the arrows the driving direction. {'The lines follow the streets.' if lines else 'The lines are drawn straight, the km are road km.'} Map: © OpenStreetMap contributors.",
            f"2-opt shortens this trip by <b>{saved:.1f} km ({100 * saved / ex['km'][0]:.0f} %)</b> with the same stops: the leg cost falls from {ex['eur'][0]:.2f} to {ex['eur'][1]:.2f} €. Only the order changes, so load and number of customers stay the same."),
        box("The 2-opt rule",
            li("Take a trip 0 &rarr; <i>c</i><sub>1</sub> &rarr; &hellip; &rarr; <i>c<sub>n</sub></i> &rarr; 0 and choose a part from <i>c<sub>i</sub></i> to <i>c<sub>j</sub></i>.",
               "Turn the part round, so that two connections are replaced by two others. Crossing lines disappear this way.",
               "Our roads are directed, so every leg inside the part is also driven the other way. Running sums of the forward and the backward leg costs give the change in constant time.",
               "The first change that lowers the cost is accepted (first improvement). Then the search goes on until no change helps.",
               "While scoring, the 2-opt orders are kept only if the whole plan gets cheaper after the vans are assigned again.")),
        fig("What each stage does to the cost", system(ex, start, final), f"Main dataset. The first two bars are one start plan (volume-aware nearest neighbour, {ex['trips']} trips), then the best of the 80 start plans, then the result of the swarm. Cost with penalties.",
            f"2-opt lowers this start plan by {ex['before'] - ex['after']:,.0f} €. It is part of scoring, so the best start plan ({start:,.0f} €) already contains it. The search then lowers the cost by another <b>{start - final:,.0f} €</b>."),
    ]
