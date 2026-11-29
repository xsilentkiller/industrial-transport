"""Independent judge of finished plans: no solver code, only the data files.

    python -m experiments.evaluate_plan comparison/test100/plans      # a folder
    python -m experiments.evaluate_plan some_plan.json

A plan file holds the day folder (``instance_path``), the trips (vehicle id and
customers in driving order) and the numbers the solver reported.  Distance,
load, time, cost and every rule are computed again from params.json,
vehicles.csv, orders.csv and the distance files, then compared.
Exit code 0 = every plan is legal and its numbers are right.
"""

from __future__ import annotations

import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

EPS = 1e-6
ROOT = Path(__file__).resolve().parents[1]
COST_TOL = 0.001                 # EUR; reported numbers are rounded to 4 digits
SHORT_TRIP_EUR = 500.0           # soft rules: penalty per customer below the minimum,
LONG_TRIP_EUR = 100.0            # above the maximum,
LATE_EUR_PER_MIN = 1000.0        # and per minute outside the daily window
TEXT = ("vehicle_id", "type_id", "model")


# ---------------------------------------------------------------------------
# Data files
# ---------------------------------------------------------------------------
def _rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _matrix(path: Path) -> dict:
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        cols = [int(c) for c in next(r)[1:]]
        return {int(row[0]): dict(zip(cols, map(float, row[1:]))) for row in r if row}


def _clock(text: str) -> float:
    h, m = text.split(":")
    return int(h) * 60.0 + int(m)


def read_day(folder) -> dict:
    folder = Path(folder)
    params = json.loads((folder / "params.json").read_text(encoding="utf-8"))
    vehicles = {int(r["vehicle_id"]): {k: float(v) for k, v in r.items() if k not in TEXT}
                for r in _rows(folder / "vehicles.csv")}
    orders: dict = {}
    for r in _rows(folder / "orders.csv"):
        o = orders.setdefault(int(r["location_id"]), {"weight": 0.0, "volume": 0.0, "load": 0.0, "unload": 0.0})
        o["weight"] += float(r["total_weight_kg"])
        o["volume"] += float(r["total_volume_m3"])
        o["load"] += float(r["loading_time_min"])
        o["unload"] += float(r["packing_time_min"])
    road = params.get("distance_source", "euclid") == "road"
    return {"params": params, "vehicles": vehicles, "orders": orders, "depot": int(params["depot_id"]),
            "km": _matrix(folder / ("road_distance_km.csv" if road else "distances.csv")),
            "minutes": _matrix(folder / "road_duration_min.csv") if road else None}


@lru_cache(maxsize=256)
def _cached_day(folder: str) -> dict:
    return read_day(folder)


# ---------------------------------------------------------------------------
# One plan
# ---------------------------------------------------------------------------
def evaluate(day: dict, trips: list[dict]) -> dict:
    p, orders, vehicles, depot = day["params"], day["orders"], day["vehicles"], day["depot"]
    problems: list[str] = []
    money = penalty = km_total = 0.0
    visits: dict = {}
    work = {vid: 0.0 for vid in vehicles}        # minutes of the whole day
    back = {vid: 0.0 for vid in vehicles}        # longest way home of its trips

    for i, trip in enumerate(trips, 1):
        vid = trip["vehicle_id"]
        if vid not in vehicles:
            problems.append(f"trip {i}: unknown vehicle {vid}")
            continue
        v = vehicles[vid]
        stops = []
        for c in trip["customers"]:
            visits[c] = visits.get(c, 0) + 1
            if c in orders:
                stops.append(c)
            else:
                problems.append(f"trip {i}: unknown customer {c}")
        if not stops:
            continue
        route = [depot, *stops, depot]
        km = sum(day["km"][a][b] for a, b in zip(route, route[1:]))
        if day["minutes"] is not None:
            legs = [day["minutes"][a][b] for a, b in zip(route, route[1:])]
        else:
            legs = [day["km"][a][b] / v["avg_speed_kmh"] * 60.0 for a, b in zip(route, route[1:])]
        kg = sum(orders[c]["weight"] for c in stops)
        m3 = sum(orders[c]["volume"] for c in stops)
        loading = sum(orders[c]["load"] for c in stops) if p["loading_counts_as_work_time"] else 0.0
        minutes = sum(legs) + loading + sum(orders[c]["unload"] for c in stops)

        money += km * v["fuel_l_per_km"] * p["fuel_price_per_l"]
        money += km * v["maintenance_per_1000km"] / 1000.0
        money += minutes / 60.0 * v["wage_per_h"]
        km_total += km
        work[vid] += minutes
        back[vid] = max(back[vid], legs[-1])

        if kg > v["max_weight_kg"] + EPS:
            problems.append(f"trip {i}: {kg:.1f} kg, over the {v['max_weight_kg']:g} kg of vehicle {vid}")
        if m3 > v["max_volume_m3"] + EPS:
            problems.append(f"trip {i}: {m3:.3f} m3, over the {v['max_volume_m3']:g} m3 of vehicle {vid}")
        reserve_from = v["max_volume_m3"] * (1.0 - p["required_free_volume_ratio"])
        penalty += max(0.0, min(m3, v["max_volume_m3"]) - reserve_from) * p.get("volume_overflow_eur_per_m3", 100.0)
        penalty += max(0, p["min_customers_per_trip"] - len(stops)) * SHORT_TRIP_EUR
        penalty += max(0, len(stops) - p["max_customers_per_trip"]) * LONG_TRIP_EUR

    for c in orders:
        n = visits.get(c, 0)
        if n == 0:
            problems.append(f"customer {c} is not visited")
        elif n > 1:
            problems.append(f"customer {c} is visited {n} times")

    start = _clock(p.get("day_start", "08:00"))

    def after(key):
        return None if p.get(key) is None else _clock(p[key]) - start

    shift, end, last, night = p["shift_hours"] * 60.0, after("hard_day_end"), after("last_delivery_by"), after("night_rate_from")
    for vid, total in work.items():
        rate = vehicles[vid]["wage_per_h"] / 60.0
        money += max(0.0, (total if night is None else min(total, night)) - shift) * rate * (p["overtime_multiplier"] - 1.0)
        if night is not None:
            money += max(0.0, total - max(night, shift)) * rate * (p["night_multiplier"] - 1.0)
        if end is not None and total > end + EPS:
            problems.append(f"vehicle {vid}: back {total - end:.1f} min after the day end")
            penalty += (total - end) * LATE_EUR_PER_MIN
        if last is not None and total - back[vid] > last + EPS:
            problems.append(f"vehicle {vid}: last delivery {total - back[vid] - last:.1f} min too late")
            penalty += (total - back[vid] - last) * LATE_EUR_PER_MIN

    return {"real_cost": money, "penalty": penalty, "objective": money + penalty, "distance_km": km_total,
            "longest_day_h": max(work.values()) / 60.0, "trips": len(trips), "feasible": not problems, "problems": problems}


def check_file(path) -> dict:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    r = evaluate(_cached_day(str(ROOT / plan["instance_path"])), plan["trips"])
    rep = plan["reported"]
    r["differences"] = [f"{k}: reported {rep[k]:.4f}, recalculated {r[k]:.4f}" for k in ("real_cost", "penalty", "objective")
                        if k in rep and abs(rep[k] - r[k]) > COST_TOL]
    if bool(rep["feasible"]) != r["feasible"]:
        r["differences"].append(f"feasible: reported {bool(rep['feasible'])}, recalculated {r['feasible']}")
    return r


def main(argv: list[str]) -> int:
    files = sorted(q for a in argv for q in ([Path(a)] if Path(a).is_file() else Path(a).glob("*.json")))
    if not files:
        print("no plan files found")
        return 1
    bad = 0
    for f in files:
        r = check_file(f)
        if r["problems"] or r["differences"]:
            bad += 1
            print(f"FAIL  {f.name}")
            for line in [*r["problems"][:10], *r["differences"]]:
                print(f"      {line}")
        elif len(files) == 1:
            print(f"PASS  {f.name}: {r['real_cost']:,.4f} EUR, {r['trips']} trips, {r['distance_km']:.1f} km")
    print(f"{len(files) - bad} of {len(files)} plans pass")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
