"""Text and diagrams of the problem page (experiments/final_report.py).

Constraints, how the data is generated, the schema of the files, all formulas
and the research the method builds on.  Numbers are read from the dataset; the
rules are those of ``data/base/generators/``, ``src/cost.py``,
``src/decoder.py`` and ``src/pso_discrete.py``.
"""

from __future__ import annotations

import csv
import html

from experiments import final_charts as fc
from experiments import final_how as fh
from experiments import final_method as fm

GIT = "https://github.com/xsilentkiller/industrial-transport"
TEAM = ["Usama Sajjad", "Hima Prasanna"]
COURSE = "Industrial Transport project, ELTE"

# file, rows, columns (a list) or a text
SCHEMAS: list[tuple[str, str, list[str] | str]] = [
    ("params.json", "one set of rules", "shift_hours overtime_multiplier day_start hard_day_end fuel_price_per_l required_free_volume_ratio volume_overflow_eur_per_m3 "
     "min_customers_per_trip max_customers_per_trip distance_source".split()),
    ("vehicles.csv", "one row per van (5)", "vehicle_id type_id model max_weight_kg max_volume_m3 cargo_length_m cargo_width_m cargo_height_m fuel_l_per_km top_speed_kmh "
     "avg_speed_kmh wage_per_h maintenance_per_1000km".split()),
    ("furniture_clean.csv", "one row per piece (168)", "id name length_m width_m height_m weight_kg material color country_of_origin".split()),
    ("places_pool.csv", "one row per address (1,500)", "place_id lat lon street housenumber postcode district suburb city country full_address".split()),
    ("locations.csv", "depot + 250 customers", "location_id place_id type lat lon street housenumber district full_address".split()),
    ("orders.csv", "one row per customer (250)", "order_id location_id num_items item_ids total_weight_kg total_volume_m3 loading_time_min packing_time_min".split()),
    ("road_distance_km.csv", "251 x 251", "km from the row to the column; directed, so one-way streets count"),
    ("road_duration_min.csv", "251 x 251", "driving minutes on the same way"),
]
SOURCES = [
    ("Vehicle routing", "The kind of problem, and a review of its variants", "S.-Y. Tan, W.-C. Yeh: The Vehicle Routing Problem: State-of-the-Art Classification and Review. Applied Sciences 11(21), 10295, 2021", "10.3390/app112110295"),
    ("Several trips, mixed fleet", "A van returns, loads again and drives a new trip", "M. K. Şahin, H. Yaman: A Branch and Price Algorithm for the Heterogeneous Fleet Multi-Depot Multi-Trip Vehicle Routing Problem with Time Windows. Transportation Science 56(6), 2022, 1636-1657", "10.1287/trsc.2022.1146"),
    ("Particle swarms for routing", "Overview of 20 years", "S. Reong, H.-M. Wee, Y.-L. Hsiao: 20 Years of Particle Swarm Optimization Strategies for the Vehicle Routing Problem. Mathematics 10(19), 3669, 2022", "10.3390/math10193669"),
    ("Swarm with neighbourhood search", "What others combine with the swarm; we leave it out of the loop", "M. A. Islam, Y. Gajpal, T. Y. ElMekkawy: Hybrid Particle Swarm Optimization Algorithm for Solving the Clustered Vehicle Routing Problem. Applied Soft Computing 110, 107655, 2021", "10.1016/j.asoc.2021.107655"),
    ("Swarm with neighbourhood search", "The same, with time windows", "Q. Wu, X. Xia, H. Song and others: A Neighborhood Comprehensive Learning Particle Swarm Optimization for the Vehicle Routing Problem with Time Windows. Swarm and Evolutionary Computation 84, 101425, 2024", "10.1016/j.swevo.2023.101425"),
    ("Path relinking and sweep", "Copy parts of a better solution; a sweep as start", "A. Thammano, P. Rungwachira: Hybrid Modified Ant System with Sweep Algorithm and Path Relinking for the Capacitated Vehicle Routing Problem. Heliyon 7(9), e08029, 2021", "10.1016/j.heliyon.2021.e08029"),
    ("Giant tour and Split", "One big tour, cut into trips in the best way", "T. Vidal: Hybrid Genetic Search for the CVRP: Open-Source Implementation and SWAP* Neighborhood. Computers &amp; Operations Research 140, 105643, 2022", "10.1016/j.cor.2021.105643"),
    ("2-opt, one-way distances", "Improve the order inside a trip on directed distances", "Á. Holló-Szabó, J. Botzheim: Bacterial Memetic Algorithm for Asymmetric Capacitated Vehicle-Routing Problem. Electronics 11(22), 3758, 2022", "10.3390/electronics11223758"),
    ("Real roads", "Plan with data of the road network", "H. Ben Ticha, N. Absi, D. Feillet, A. Quilliot, T. Van Woensel: The Time-Dependent Vehicle Routing Problem with Time Windows and Road-Network Information. Operations Research Forum 2(1), 4, 2021", "10.1007/s43069-020-00049-6"),
    ("Particle swarm (original)", "Own best and swarm best guide the search", "J. Kennedy, R. Eberhart: Particle Swarm Optimization. Proc. ICNN 95, vol. 4, 1995, 1942-1948", "10.1109/ICNN.1995.488968"),
]

CSS = """<style>.math{background:var(--wash);border-radius:8px;padding:12px 18px;font:18px/1.9 Cambria,"Times New Roman",serif;overflow-x:auto;white-space:nowrap;margin:0 0 12px}
.math sub,.math sup{font-size:.7em;line-height:0}td.wide{white-space:normal;text-align:left}.fig h3+p{margin-top:2px}</style>"""


def constraint_rows(p) -> list[list[str]]:
    return [
        ["Every customer exactly once", "hard", "250 customers, one visit each"],
        ["Weight per trip", "hard", "at most the payload of the van"],
        ["Volume per trip", "hard", "at most 100 % of the cargo space"],
        ["Working day", "hard", f"start {p.day_start}, back at the depot by {p.hard_day_end} (16 h)"],
        ["Trips", "hard", "start and end at the depot; a van may drive several trips"],
        ["Fleet", "fixed", "2 VW Caddy, 2 Mercedes Sprinter, 1 MAN TGL"],
        ["10 % free volume", "soft", f"above {100 * (1 - p.required_free_volume_ratio):.0f} % of the cargo space: {p.volume_overflow_eur_per_m3:g} € per m³"],
        [f"At least {p.min_customers_per_trip} customers per trip", "soft", "500 € per missing customer"],
        [f"At most {p.max_customers_per_trip} customers per trip", "soft", "100 € per extra customer"],
        ["Overtime", "allowed", f"hours after {p.shift_hours:g} h per van and day are paid {p.overtime_multiplier:g}x"],
        ["Loading and unloading", "counts", "both are working time"],
    ]


def pipeline() -> str:
    white, step, result = "#fcfdfd", "#fdf1ea", "#e6eef0"
    xs, w, h = (0, 262, 524), 212, 88
    rows = [("Road map", ["OpenStreetMap, Hungary file"], "road graph", ["drivable roads, one-way", "streets, speeds"], "road pool", ["Dijkstra between all", "1,501 places"]),
            ("Addresses", ["OpenStreetMap, 23 districts"], "places_pool.py", ["up to 100 per district,", "then 1,500 at random"], "locations.py", ["depot + 250 addresses,", "drawn with a seed"]),
            ("Furniture listings", ["raw product list"], "furniture.py", ["clean units and names,", "168 pieces remain"], "orders.py", ["1 to 4 pieces per", "customer, with a seed"]),
            ("Van specifications", ["3 models from the brief"], "vehicles.py", ["2 Caddy, 2 Sprinter,", "1 MAN TGL"], None, None)]
    files = [["road_distance_km.csv", "road_duration_min.csv"], ["locations.csv"], ["orders.csv", "furniture_clean.csv"], ["vehicles.csv", "params.json"]]
    items: list = [(782, 40, 218, 4 * 112 - 24, "", [], result)]
    arrows: list = [[(472, 180), (498, 180), (498, 110), (522, 110)], (630, 240, 630, 262)]
    texts = [fc.text(x + w2 / 2, 24, t, "middle", 15, fc.SOFT, True) for x, w2, t in ((0, w, "Sources"), (262, w, "Preparation"), (524, w, "Generators"), (782, 218, "One dataset"))]
    for i, r in enumerate(rows):
        y = 40 + 112 * i
        mid = y + h / 2
        items += [(xs[0], y, w, h, r[0], r[1], white), (xs[1], y, w, h, r[2], r[3], step)]
        arrows.append((212, mid, 260, mid))
        if r[4]:
            items.append((xs[2], y, w, h, r[4], r[5], step))
            arrows += [(474, mid - (14 if i == 0 else 0), 522, mid - (14 if i == 0 else 0)), (736, mid, 780, mid)]
        else:
            arrows.append((474, mid, 780, mid))
        texts += [fc.text(806, mid + 5 - 10 * (len(files[i]) - 1) + 22 * k, f, size=14, color=fc.INK) for k, f in enumerate(files[i])]
        if i:
            texts.append(fc.line(800, y - 12, 984, y - 12))
    return fc.boxes(items, arrows, 482, "How a dataset is made").replace("</svg>", "".join(texts) + "</svg>")


def relations() -> str:
    white, main = "#fcfdfd", "#e6eef0"
    items = [(0, 10, 215, 112, "places_pool.csv", ["place_id (key)", "lat, lon, address"], white), (262, 10, 215, 130, "locations.csv", ["location_id (key)", "place_id", "0 = depot, 1 to 250"], main),
             (524, 10, 215, 150, "orders.csv", ["order_id (key)", "location_id", "item_ids", "kg, m³, minutes"], main), (786, 10, 214, 112, "furniture_clean.csv", ["id (key)", "sizes, weight"], white),
             (262, 200, 215, 100, "road matrices", ["row and column =", "location_id"], white), (524, 200, 215, 100, "vehicles.csv", ["vehicle_id (key)"], white), (786, 200, 214, 100, "params.json", ["rules of the day"], white)]
    return fc.boxes(items, [(262, 76, 217, 76), (524, 76, 479, 76), (739, 76, 784, 76), (370, 200, 370, 142)], 310, "How the files belong together")


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------
def math_box(*rows: str) -> str:
    return '<div class="math">' + "<br>".join(rows) + "</div>"


I = lambda s: f"<i>{s}</i>"  # noqa: E731, E741
SUM = lambda s: f"&sum;<sub>{s}</sub> "  # noqa: E731


def formulas(p, table) -> list[str]:
    rk = "<i>r</i> &isin; <i>R<sub>k</sub></i>"
    box = lambda title, *parts: f'<section class="fig"><h3>{title}</h3>{"".join(parts)}</section>'  # noqa: E731
    return [
        box("What kind of problem it is",
            "<p>A vehicle routing problem with capacities, different vans, several trips per van, overtime and one-way streets. It contains the travelling salesman problem, so it is NP-hard: "
            "no fast method is known that always finds the best plan.</p>"
            "<p>Decided are: which customers form a trip, in which order they are visited, and which van <i>k</i> drives it. <i>R<sub>k</sub></i> are the trips of van <i>k</i>; a trip visits the customers <i>c</i><sub>1</sub> &hellip; <i>c<sub>n</sub></i>.</p>"),
        box("1. Distance and time of a trip",
            math_box("<i>D<sub>r</sub></i> = <i>d</i>(0, <i>c</i><sub>1</sub>) + <i>d</i>(<i>c</i><sub>1</sub>, <i>c</i><sub>2</sub>) + &hellip; + <i>d</i>(<i>c<sub>n</sub></i>, 0)",
                     f"<i>T<sub>r</sub></i> = <i>t</i>(0, <i>c</i><sub>1</sub>) + &hellip; + <i>t</i>(<i>c<sub>n</sub></i>, 0) + {SUM('<i>i</i>')}(load<sub><i>i</i></sub> + unload<sub><i>i</i></sub>)"),
            "<p><i>d</i> is the road distance in km and <i>t</i> the driving time in minutes; both are directed (one-way streets), 0 is the depot.</p>"),
        box("2. Real cost of a day",
            math_box("cost<sub><i>r</i></sub> = <i>f<sub>k</sub></i> <i>p</i> <i>D<sub>r</sub></i> + <i>m<sub>k</sub></i> <i>D<sub>r</sub></i> / 1000 + <i>w<sub>k</sub></i> <i>T<sub>r</sub></i> / 60 &emsp; (fuel + maintenance + wage)",
                     f"<i>T<sub>k</sub></i> = {SUM(rk)}<i>T<sub>r</sub></i> &emsp;&emsp; overtime<sub><i>k</i></sub> = max(0, <i>T<sub>k</sub></i> &minus; <i>S</i>)",
                     f"real cost = {SUM('<i>r</i>')}cost<sub><i>r</i></sub> + {SUM('<i>k</i>')}<i>w<sub>k</sub></i> (<i>&mu;</i> &minus; 1) overtime<sub><i>k</i></sub> / 60"),
            "<p>The wage of every hour is already in the first line, so the overtime premium adds only the extra part (<i>&mu;</i> &minus; 1). It is counted once per van and day, not per trip.</p>"),
        box("3. Penalty (search only, not money)",
            math_box(f"<i>P</i> = {SUM('<i>r</i>')}[ 100 max(0, <i>vol<sub>r</sub></i> &minus; 0.9 <i>C<sub>k</sub></i>) + 500 max(0, 10 &minus; <i>n<sub>r</sub></i>) + 100 max(0, <i>n<sub>r</sub></i> &minus; 50) ] + 1000 &middot; minutes after the end of the day")),
        box("4. What is minimised, and the limits",
            math_box("minimise &ensp; real cost + <i>P</i>"),
            math_box("every customer is in exactly one trip", "weight<sub><i>r</i></sub> &le; <i>Q<sub>k</sub></i> &ensp; and &ensp; <i>vol<sub>r</sub></i> &le; <i>C<sub>k</sub></i> &ensp; for every trip <i>r</i> of van <i>k</i>",
                     "<i>T<sub>k</sub></i> &le; 960 min (16 h) &ensp; for every van <i>k</i>"),
            table(["Symbol", "Meaning", "Value"],
                  [["<i>f<sub>k</sub></i>, <i>m<sub>k</sub></i>, <i>w<sub>k</sub></i>", "litres per km, maintenance per 1,000 km, wage per hour of van k", "see the fleet"], ["<i>p</i>", "fuel price", f"{p.fuel_price_per_l:.2f} € per litre"],
                   ["<i>Q<sub>k</sub></i>, <i>C<sub>k</sub></i>", "payload and cargo volume of van k", "see the fleet"], ["<i>S</i>, <i>&mu;</i>", "normal shift, overtime factor", f"{p.shift_minutes:.0f} min, {p.overtime_multiplier:g}"],
                   ["<i>n<sub>r</sub></i>, <i>vol<sub>r</sub></i>", "customers and volume of trip r", ""]], 3),
            '<p class="end"><b>Conclusion:</b> The cost is real money: fuel, maintenance, wages and overtime. The penalty is added only while searching, and the reports show it separately.</p>'),
        box("5. Overtime that cannot be avoided", math_box(f"unavoidable = max(0, {SUM('<i>k</i>')}<i>T<sub>k</sub></i> &minus; 5 <i>S</i>)"),
            "<p>The work of a plan that does not fit into five normal shifts. If a plan has exactly this much overtime, the work is shared well between the vans.</p>"),
        box("6. Data: orders, service times and straight-line distance",
            math_box("volume = length &middot; width &middot; height &emsp; (sum over the pieces of the order)", "load = 3 + 0.05 kg &emsp; unload = 5 + 0.05 kg &emsp; (minutes)",
                     "<i>a</i> = sin<sup>2</sup>(&Delta;<i>&phi;</i> / 2) + cos <i>&phi;</i><sub>1</sub> cos <i>&phi;</i><sub>2</sub> sin<sup>2</sup>(&Delta;<i>&lambda;</i> / 2) &emsp; <i>d</i> = 1.3 &middot; 2 <i>R</i> arcsin &radic;<i>a</i>"),
            "<p>The last line is the haversine distance (<i>&phi;</i> latitude, <i>&lambda;</i> longitude, <i>R</i> = 6,371 km) with a detour factor of 1.3. It is used only in the straight-line data; the results here use real road distances.</p>"),
        box("7. Split: cutting the big tour into trips",
            math_box("<i>F</i>(0) = 0 &emsp;&emsp; <i>F</i>(<i>j</i>) = min<sub><i>i</i> &lt; <i>j</i></sub> [ <i>F</i>(<i>i</i>) + <i>g</i>(<i>i</i> + 1, <i>j</i>) ]"),
            "<p><i>g</i>(<i>i</i> + 1, <i>j</i>) is the cost, with the overtime of this trip and the soft penalties, of one trip with the customers from place <i>i</i> + 1 to <i>j</i> of the tour, driven by the cheapest van that can carry them. "
            "<i>F</i>(250) is the best way to cut this tour. Afterwards the trips are given to the five vans, and the overtime of the whole day is counted.</p>"),
        box("8. One step of a particle <i>x</i>",
            math_box("with chance <i>&omega;</i> = 0.2: &ensp; <i>x</i> &larr; one random swap or insert", "with chance min(1, <i>c</i><sub>1</sub> <i>r</i><sub>1</sub>): &ensp; <i>x</i> &larr; relink(<i>x</i>, own best)",
                     "with chance min(1, <i>c</i><sub>2</sub> <i>r</i><sub>2</sub>): &ensp; <i>x</i> &larr; relink(<i>x</i>, swarm best)"),
            math_box("average chance of copying = 1 &minus; 1 / (2<i>c</i>) = 75 % &ensp; for <i>c</i> = 2 &emsp; (if <i>c</i> &ge; 1)"),
            "<p><i>r</i><sub>1</sub> and <i>r</i><sub>2</sub> are random numbers between 0 and 1. <b>Relink</b> copies 1 to 4 whole trips of the better plan; the other customers keep their order, so every customer stays in exactly once:</p>",
            '<div class="math" style="font:15px/1.7 Consolas,monospace;white-space:pre">better plan    3 1 | [7 5 2] | 8 4 6     copy the trip 7 5 2\nparticle       1 2 | 3 4 5 | 6 7 8       the others keep their order: 1 | 3 4 | 6 8\nnew tour       1 [7 5 2] 3 4 6 8         7 5 2 stay together</div>'),
        box("9. Memory of the swarm",
            math_box("own best<sub><i>i</i></sub> &larr; <i>x<sub>i</sub></i> &ensp; if &ensp; <i>z</i>(<i>x<sub>i</sub></i>) &lt; <i>z</i>(own best<sub><i>i</i></sub>)",
                     "swarm best = arg min<sub><i>i</i></sub> <i>z</i>(own best<sub><i>i</i></sub>) &emsp;&emsp; <i>z</i> = real cost + <i>P</i>"),
            "<p>Both are updated right after a plan is scored, so the next particle already learns from it.</p>"),
        box("10. 2-opt inside a trip",
            math_box("<i>l</i>(<i>a</i>, <i>b</i>) = <i>d</i>(<i>a</i>, <i>b</i>) &middot; mean<sub><i>k</i></sub>(<i>f<sub>k</sub></i> <i>p</i> + <i>m<sub>k</sub></i> / 1000) + <i>t</i>(<i>a</i>, <i>b</i>) &middot; mean<sub><i>k</i></sub>(<i>w<sub>k</sub></i>) / 60",
                     f"turn round <i>c<sub>i</sub></i> &hellip; <i>c<sub>j</sub></i> &ensp; if &ensp; {SUM('legs')}<i>l</i>(new order) &lt; {SUM('legs')}<i>l</i>(old order)"),
            "<p>The cost <i>l</i> of one leg uses the average van. Because the roads are directed, all legs inside the turned part are counted in the other direction.</p>"),
        box("11. Use of a van and the simulated deliveries",
            math_box("volume used = <i>vol<sub>r</sub></i> / <i>C<sub>k</sub></i> &middot; 100 % &emsp;&emsp; payload used = weight<sub><i>r</i></sub> / <i>Q<sub>k</sub></i> &middot; 100 %",
                     "expected failed deliveries = <i>n</i> (<i>q</i><sub>home</sub> + <i>q</i><sub>refused</sub>)"),
            "<p>With <i>n</i> = 250 customers, 5 % not at home and 2 % refusing, 17.5 failed deliveries a day are expected. The simulated days on the day page can be compared with it.</p>"),
        box("12. How the results are measured",
            math_box(f"<i>x<sub>d</sub></i> = mean over the five seeds of (Tuned &minus; Basic) on day <i>d</i> &emsp;&emsp; <i>x&#772;</i> = 1/<i>n</i> {SUM('<i>d</i>')}<i>x<sub>d</sub></i>",
                     "95 % interval = <i>x&#772;</i> &plusmn; <i>t</i><sub>0.975, <i>n</i>&minus;1</sub> &middot; <i>s</i> / &radic;<i>n</i>",
                     "swarm share = saved by the swarm step / (swarm step + final polish)",
                     "best of five = mean over the days of the cheapest of the five runs", "seed spread = mean over the days of (worst &minus; best) / best &middot; 100 %",
                     "Wilcoxon: &ensp; <i>W</i> = &sum;<sub><i>d</i></sub> sign(<i>x<sub>d</sub></i>) &middot; rank(|<i>x<sub>d</sub></i>|)",
                     "value of learning = cost without learning &minus; cost with learning &emsp; (same day, same seed)"),
            "<p><i>n</i> is the number of days, <i>s</i> the standard deviation of the <i>x<sub>d</sub></i>, <i>t</i> the Student t value. The p value is a Wilcoxon signed-rank test over the <i>x<sub>d</sub></i>: it ranks the size of the differences and compares the ranks of the positive and the negative ones.</p>"),
    ]


def body(data, root, fig, table, payload) -> list[str]:
    """The sections of the page; ``fig`` and ``table`` are the helpers of final_report."""
    p = data.params
    with open(root / "orders.csv", encoding="utf-8") as f:
        orders = list(csv.DictReader(f))
    m3 = [float(o["total_volume_m3"]) for o in orders]
    kg = [float(o["total_weight_kg"]) for o in orders]
    small = sum(v < 0.5 for v in m3)
    vans = [[f"V{v.vehicle_id} {html.escape(v.model)}", f"{v.max_weight_kg:,.0f}", f"{v.max_volume_m3:.1f}", f"{v.fuel_l_per_km * 100:.1f}", f"{v.maintenance_per_1000km:.0f}", f"{v.wage_per_h:.0f}"] for v in data.vehicles]
    work = float(sum(data.loading) + sum(data.unloading)) / 60
    columns = lambda c: c if isinstance(c, str) else ", ".join(f"<code>{n}</code>" for n in c)  # noqa: E731
    wide = lambda t: t.replace('<td class="l">', '<td class="wide">')  # noqa: E731
    with open(root / "locations.csv", encoding="utf-8") as f:
        addresses = [r["full_address"] for r in csv.DictReader(f)]
    base = fh.Base()
    customers = fh.customer_map(base, data, orders, addresses)
    return [
        CSS, *fh.body(base, data, payload, fig), '<h2 id="constraints">Constraints</h2>',
        '<section class="fig">' + wide(table(["Rule", "Kind", "What it means"], constraint_rows(p), 3)) + '<p class="end"><b>Conclusion:</b> A hard rule may never be broken. A soft rule may, but it costs a penalty that only steers the search; '
        "penalties are not money. Coming back late costs 1,000 € per minute in the search, so it never pays.</p></section>",
        '<section class="fig"><h3>The fleet</h3>' + table(["Van", "Payload kg", "Volume m³", "Litres / 100 km", "Maintenance € / 1,000 km", "Wage € / h"], vans)
        + f'<p class="read" style="margin-top:12px">Fuel costs {p.fuel_price_per_l:.2f} € per litre. Payload, volume and fuel use come from the van specifications; wages, maintenance and the inner cargo sizes are assumptions.</p>'
        f'<p class="end"><b>Conclusion:</b> The {len(orders)} orders of the main dataset weigh {sum(kg):,.0f} kg and fill {sum(m3):,.1f} m³. Loading and unloading alone take {work:.1f} h. Five normal shifts are {5 * p.shift_hours:g} h, so overtime cannot be avoided.</p></section>',
        '<h2 id="data">How the data is generated</h2>',
        fig("From the sources to one dataset", pipeline(), "Grey: sources. Orange: our programs (<code>data/base/generators</code>, and the roads in <code>experiments</code>). Blue: what the solver reads.",
            "Everything is reproducible: the same seed gives the same data. Seed 42 with 250 customers rebuilds <code>data/base</code> exactly, which a test checks."),
        '<section class="fig"><h3>The rules of the generators</h3><ol style="max-width:none">'
        "<li><b>Addresses:</b> real addresses from OpenStreetMap, asked for district by district (1 to 23, up to 100 each), without duplicates. 1,500 of them are drawn at random with seed 42.</li>"
        "<li><b>Customers:</b> 250 different addresses drawn from these 1,500 with a seed. The depot is a warehouse at the south-east edge of the city (47.405, 19.110; an approximate position).</li>"
        "<li><b>Furniture:</b> a list of real products is cleaned: inches to metres, all weights to kg, no duplicates, no spare parts or accessories. 168 pieces remain, from 0.7 to 34.9 kg.</li>"
        "<li><b>Orders:</b> each customer buys 1, 2, 3 or 4 different pieces with a chance of 40, 30, 20 and 10 %.</li>"
        "<li><b>Service times:</b> they depend on the weight (formula 6 below).</li>"
        "<li><b>Roads:</b> the fastest way between every pair of the 1,501 places on the OpenStreetMap road network, with one-way streets and speed limits. 3 of the 1,500 addresses are too far from a road and are left out.</li>"
        "<li><b>Days:</b> the same 250 addresses with new orders from a new seed. Seeds 8001 to 8100 are for tuning, 5001 to 5100 for the final test.</li></ol></section>",
        fig("Where the customers are", customers, "Every customer of the main dataset on the real map of Budapest (OpenStreetMap: river, parks, rail and roads). Point at a dot for its address and volume.",
            "The customers lie on both sides of the Danube, many of them in the centre, and the depot is at the southern edge. Only the bridges connect the two sides, so straight-line distances would mislead. Every trip needs a way in and a way back, so full trips are valuable."),
        fig("How big the orders are", fc.histogram(m3, 18, "m³", "volume of one order", "orders"), "Number of orders by volume, main dataset.",
            f"Most orders are small: {small} of {len(m3)} need less than 0.5 m³. The average is {sum(m3) / len(m3):.2f} m³, the biggest {max(m3):.1f} m³. A few big orders decide which van a trip needs."),
        '<h2 id="schema">The schemas of the files</h2>',
        fig("How the files belong together", relations(), "An arrow points from a column to the key it refers to. Blue files change with the seed.",
            "One order belongs to one location, and its pieces are found in the furniture list. A validator checks keys, sums and matrix sizes."),
        '<section class="fig">' + wide(table(["File", "Rows", "Columns"], [[f"<code>{a}</code>", b, columns(c)] for a, b, c in SCHEMAS], 3)) + "</section>",
        '<h2 id="formulas">Formulation and formulas</h2>', *formulas(p, table),
        *fm.body(fig),
        '<h2 id="research">Research</h2>',
        '<section class="fig"><h3>What we tried on the way</h3><ol style="max-width:none"><li><b>First version:</b> a particle was a list of decimal numbers (random keys), with local search in every round. An independent review found that local search made almost all of the improvement, so it was hardly a swarm.</li>'
        "<li><b>New particle:</b> the tour itself, moved by path relinking, without local search in the loop. Now the swarm step makes most of the improvement.</li>"
        "<li><b>Other ideas tested:</b> ring neighbourhoods, a falling inertia and restarts. They did not help and are switched off.</li>"
        "<li><b>What to copy:</b> random pieces, one trip, several whole trips, pieces of whole trips, and a mix. Several whole trips with 80 plans won the tuning.</li></ol></section>",
        '<section class="fig"><h3>What the method builds on</h3>' + wide(table(["Idea", "How we use it", "Source"], [[f"<b>{a}</b>", b, f'<a href="https://doi.org/{d}">{c}</a>'] for a, b, c, d in SOURCES], 3)) + "</section>",
    ]
