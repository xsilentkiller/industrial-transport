"""Build a package of delivery days for live-simulator/.

    python -m experiments.build_live_package                           # Tuned PSO -> pso-5days-tuned
    python -m experiments.build_live_package --id pso-5days --basic    # Basic PSO, the first package

Every day has 250 orders: yesterday's missed orders (attempt + 1) plus new
ones at addresses that were never used before (``data/osm_pool``).  Day 1 is
``data/osm``.  Each day is solved by the discrete swarm with its defaults, the
routes are drawn along the OSM streets, and the result is written in the format
of ``live-simulator/README.md``.  Check it with ``npm run check`` there.

Who is not home or refuses is drawn from the seed only, never from the plan, so
all days are known at once and are solved in parallel.  The chances below are
assumptions, not data.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.import_road import matrix_csv
from experiments.make_instances import DEPOT, LOCATION_FIELDS, _csv_text, make_orders, read_csv, scaled_vehicles
from experiments.make_osm_dataset import DATASET, POOL_DIR, ROAD, feasibility_problems, load_pool

ROOT = Path(__file__).resolve().parents[1]
DAY_ONE = ROOT / "data" / "osm"
PACKAGES = ROOT / "live-simulator" / "public" / "packages"
WORK = ROOT / "cache" / "live_days"

CUSTOMERS = 250
MAX_ATTEMPTS = 3
P_FIRST = 0.10     # not home on the first attempt
P_AGAIN = 0.35     # not home on a later attempt
P_REFUSED = 0.02
MODELS = {"caddy": "VW Caddy", "sprinter": "Mercedes Sprinter", "man_tgl": "MAN TGL"}


# ---------------------------------------------------------------------------
# The days: which orders, which attempt, which outcome
# ---------------------------------------------------------------------------
def outcome(seed: int, day: int, order_id: int, attempt: int) -> str:
    u = np.random.default_rng([seed, day, order_id]).random()
    if u < P_REFUSED:
        return "refused"
    return "not_home" if u < P_REFUSED + (P_FIRST if attempt == 1 else P_AGAIN) else "delivered"


@lru_cache(maxsize=1)
def _pool():
    pool, meta = load_pool(POOL_DIR)
    index = {str(p): i for i, p in enumerate(pool["place_id"]) if i > 0}
    places = {r["place_id"]: r for r in read_csv(DATASET / "places_pool.csv")}
    return pool, meta, index, places


def _entry(order_id: int, loc: dict, order: dict) -> dict:
    return {
        "id": order_id, "place": str(loc["place_id"]), "attempt": 1,
        "kg": float(order["total_weight_kg"]), "m3": float(order["total_volume_m3"]),
        "loc": {k: loc[k] for k in LOCATION_FIELDS if k != "location_id"},
        "order": {k: v for k, v in order.items() if k not in ("order_id", "location_id")},
    }


def plan_days(n_days: int, seed: int) -> list[list[dict]]:
    pool, _, index, places = _pool()
    locs = sorted(read_csv(DAY_ONE / "locations.csv"), key=lambda r: int(r["location_id"]))[1:]
    orders = {int(r["location_id"]): r for r in read_csv(DAY_ONE / "orders.csv")}
    first = [_entry(int(r["location_id"]), r, orders[int(r["location_id"])]) for r in locs]

    used = {e["place"] for e in first}
    free = [p for p, i in index.items() if pool["usable"][i] and p not in used]
    random.Random(seed).shuffle(free)
    furniture = read_csv(DATASET / "furniture_clean.csv")

    days, next_id, todays = [], len(first) + 1, first
    for day in range(1, n_days + 1):
        if day > 1:
            todays = [{**{k: v for k, v in e.items() if k != "result"}, "attempt": e["attempt"] + 1}
                      for e in days[-1] if e["result"] == "not_home" and e["attempt"] < MAX_ATTEMPTS]
            need = CUSTOMERS - len(todays)
            if need > len(free):
                raise SystemExit(f"day {day}: only {len(free)} unused addresses left, need {need}")
            rows = []
            for k, place in enumerate((free.pop() for _ in range(need)), start=1):
                p = places[place]
                rows.append(dict(location_id=k, place_id=place, type="customer", lat=p["lat"], lon=p["lon"], street=p["street"],
                                 housenumber=p["housenumber"], district=p["district"], full_address=p["full_address"]))
            for row, order in zip(rows, make_orders(furniture, rows, seed * 1000 + day)):
                todays.append(_entry(next_id, row, order))
                next_id += 1
        days.append([{**e, "result": outcome(seed, day, e["id"], e["attempt"])} for e in todays])
    return days


def write_dataset(out: Path, entries: list[dict]) -> Path:
    """A dataset folder (as data/osm) for one day, cut from the routed pool."""
    pool, pmeta, index, _ = _pool()
    idx = [0] + [index[e["place"]] for e in entries]
    locations = [dict(DEPOT)] + [{"location_id": i, **e["loc"]} for i, e in enumerate(entries, start=1)]
    orders = [{"order_id": i, "location_id": i, **e["order"]} for i, e in enumerate(entries, start=1)]
    sub = np.ix_(idx, idx)
    params = json.loads((ROAD / "params.json").read_text(encoding="utf-8"))
    params.update(num_customers=len(entries), distance_source="road")
    meta = {
        "source": "own OSM pool (experiments/build_road_pool.py)",
        "osm_raw_sha256": pmeta["osm_raw_sha256"],
        "osm_extract_source": pmeta["osm_extract_source"],
        "pool_place_ids": [str(p) for p in pool["place_id"][idx]],
        "osm_node_ids": [int(v) for v in pool["vertex"][idx]],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").unlink(missing_ok=True)
    for name, text in {
        "locations.csv": _csv_text(LOCATION_FIELDS, locations),
        "orders.csv": _csv_text(list(orders[0]), orders),
        "vehicles.csv": scaled_vehicles(len(entries)),
        "road_distance_km.csv": matrix_csv(pool["km"][sub].tolist(), 1.0),
        "road_duration_min.csv": matrix_csv(pool["min"][sub].tolist(), 1.0),
        "road_meta.json": json.dumps(meta),
    }.items():
        (out / name).write_text(text, encoding="utf-8")
    shutil.copyfile(DATASET / "furniture_clean.csv", out / "furniture_clean.csv")
    (out / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    problems = feasibility_problems(out)
    if problems:
        raise SystemExit(f"{out}: " + "; ".join(problems[:5]))
    return out


# ---------------------------------------------------------------------------
# One day: solve, route, convert
# ---------------------------------------------------------------------------
def simplify(points: list, tol: float = 2.5e-5) -> list:
    """Douglas-Peucker in degrees (2.5e-5 is about 2-3 m); keeps both ends."""
    pts = [list(p) for p in points]
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        p, q = np.array(pts[a], float), np.array(pts[b], float)
        mid = np.array(pts[a + 1:b], float)
        d = q - p
        n = float(np.hypot(*d))
        dist = np.hypot(*(mid - p).T) if n < 1e-12 else np.abs(d[0] * (mid[:, 1] - p[1]) - d[1] * (mid[:, 0] - p[0])) / n
        k = int(np.argmax(dist))
        if dist[k] > tol:
            keep[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return [p for p, k in zip(pts, keep) if k]


def day_json(data, sol: dict, geometry: dict, entries: list[dict], day: int, history: list[dict]) -> dict:
    from src.delivery_sim import items_text, stop_schedule

    start = data.params.day_start
    t0 = int(start[:2]) * 60 + int(start[3:])
    rnd = lambda x, d=2: round(float(x), d)  # noqa: E731
    gid = {i: e["id"] for i, e in enumerate(entries, start=1)} | {0: 0}

    orders = [{
        "id": e["id"], "place": e["place"], "address": f"{e['loc']['street']} {e['loc']['housenumber']}".strip(),
        "district": str(e["loc"]["district"]), "lat": rnd(data.lat[i], 6), "lon": rnd(data.lon[i], 6),
        "items": items_text(data, i), "kg": rnd(e["kg"], 3), "m3": rnd(e["m3"], 4), "attempt": e["attempt"],
    } for i, e in enumerate(entries, start=1)]
    result = {e["id"]: e["result"] for e in entries}

    rows = stop_schedule(data, sol)
    stops = [{"order": gid[r["location_id"]], "van": r["vehicle_id"], "trip": r["trip"], "arrive": rnd(t0 + r["arrive_min"]),
              "leave": rnd(t0 + r["leave_min"]), "result": result[gid[r["location_id"]]]} for r in rows]

    trips, number = [], {}
    for t, g in zip(sol["trips"], geometry["trips"]):
        van = t["vehicle_id"]
        no = number[van] = number.get(van, 0) + 1
        mine = [r for r in rows if r["vehicle_id"] == van and r["trip"] == no]
        cust = [int(c) for c in t["customers"]]
        assert [r["location_id"] for r in mine] == cust and [int(c) for c in g["customers"]] == cust
        leave = mine[0]["trip_start_min"] + float(t["loading_min"])
        legs = []
        for leg, r in zip(g["legs"], mine + [None]):
            arrive = r["arrive_min"] if r else mine[0]["trip_end_min"]
            legs.append({"from": gid[leg["from"]], "to": gid[leg["to"]], "start": rnd(t0 + leave), "end": rnd(t0 + arrive),
                         "points": [[round(p[0], 5), round(p[1], 5)] for p in simplify(leg["points"])]})
            leave = r["leave_min"] if r else 0
        trips.append({"van": van, "trip": no, "start": rnd(t0 + mine[0]["trip_start_min"]), "end": rnd(t0 + mine[0]["trip_end_min"]),
                      "km": rnd(t["distance_km"], 3), "kg": rnd(t["weight_kg"], 3), "m3": rnd(t["volume_m3"], 4),
                      "orders": [gid[c] for c in cust], "legs": legs})

    def money(wages, overtime, fuel, maintenance):
        return {"total": rnd(wages + overtime + fuel + maintenance), "wages": rnd(wages), "overtime": rnd(overtime),
                "fuel": rnd(fuel), "maintenance": rnd(maintenance)}

    b = sol["cost_breakdown"]
    assert abs(b["night_premium"]) < 1e-9
    cost = money(b["wages_base"], b["overtime_premium"], b["fuel"], b["maintenance"])
    assert abs(cost["total"] - sol["true_cost_eur"]) < 0.01
    van_costs = []
    for k, v in enumerate(data.vehicles):
        mine = [t for t in sol["trips"] if t["vehicle_id"] == v.vehicle_id]
        add = lambda key: sum(t[key] for t in mine)  # noqa: B023,E731
        van_costs.append({"van": v.vehicle_id, **money(add("wage_base_cost"), sol["vehicle_overtime_cost"][k],
                                                       add("fuel_cost"), add("maintenance_cost"))})
    curve = [[h["iteration"], rnd(h["best_true_cost"])] for h in history if h["iteration"] % 5 == 0 or h is history[-1]]
    return {"day": day, "orders": orders, "stops": stops, "trips": trips, "cost": cost, "vanCosts": van_costs,
            "overtimeMin": rnd(sum(sol["vehicle_overtime_min"])), "curve": curve}


def solve_day(job) -> dict:
    day, entries, seed, evaluations, osm, basic = job
    from experiments.road_geometry import solution_geometry
    from src.data_loader import load_problem
    from src.decoder import check_solution
    from src.pso_discrete import DiscretePSO, DiscretePSOConfig

    t0 = perf_counter()
    folder = DAY_ONE if day == 1 else write_dataset(WORK / f"day{day}", entries)
    data = load_problem(folder)
    setting = {"swarm_size": 40, "relink": "segment"} if basic else {}       # Basic PSO, else the defaults (Tuned PSO)
    res = DiscretePSO(data, DiscretePSOConfig(seed=seed, max_evaluations=evaluations, **setting)).run()
    best = res.best_feasible_solution
    if best is None:
        raise RuntimeError(f"day {day}: no plan keeps all hard rules")
    errors = check_solution(data, best)
    if errors:
        raise RuntimeError(f"day {day}: " + "; ".join(errors))
    sol = best.as_dict()
    geo = solution_geometry(data, folder, {"best_solution": sol}, Path(osm))
    s = geo["summary"]
    if s["unroutable"] or s["differs"]:
        raise RuntimeError(f"day {day}: {s['unroutable']} legs unroutable, {s['differs']} differ from the matrix")
    out = day_json(data, sol, geo, entries, day, res.history)
    info = (f"day {day}: {sol['true_cost_eur']:.2f} EUR, penalty {sol['penalty']:.1f}, {sol['n_trips']} trips, "
            f"longest day {sol['longest_day_min'] / 60:.2f} h, legs {s['exact']} exact + {s['close']} close, {perf_counter() - t0:.0f} s")
    return {"json": out, "info": info}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--id", default="pso-5days-tuned")
    ap.add_argument("--basic", action="store_true", help="plan with Basic PSO instead of Tuned PSO")
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--evaluations", type=int, default=20_000)
    ap.add_argument("--osm", default=str(ROOT / "cache" / "budapest_osm.json"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=PACKAGES)
    a = ap.parse_args(argv)

    days = plan_days(a.days, a.seed)
    for i, d in enumerate(days, start=1):
        n = lambda f: sum(1 for e in d if f(e))  # noqa: B023,E731
        print(f"day {i}: {n(lambda e: e['attempt'] == 1)} new, {n(lambda e: e['attempt'] == 2)} 2nd, {n(lambda e: e['attempt'] == 3)} 3rd, "
              f"{n(lambda e: e['result'] == 'not_home')} not home, {n(lambda e: e['result'] == 'refused')} refused")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        done = list(ex.map(solve_day, [(i, d, a.seed, a.evaluations, a.osm, a.basic) for i, d in enumerate(days, start=1)]))
    for r in done:
        print(r["info"])

    from src.data_loader import load_problem
    data = load_problem(DAY_ONE)
    minutes = lambda s: int(s[:2]) * 60 + int(s[3:])  # noqa: E731
    out = a.out / a.id
    out.mkdir(parents=True, exist_ok=True)
    for r in done:
        (out / f"day{r['json']['day']}.json").write_text(json.dumps(r["json"], ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    manifest = {
        "schema": 1, "id": a.id, "title": f"{a.days} days, {'Basic' if a.basic else 'Tuned'} PSO, seed {a.seed}", "sample": False, "built": date.today().isoformat(),
        "city": "Budapest", "depot": {"lat": DEPOT["lat"], "lon": DEPOT["lon"]},
        "dayStart": minutes(data.params.day_start), "dayEnd": minutes(data.params.hard_day_end), "maxAttempts": MAX_ATTEMPTS,
        "assumptions": f"Simulation: the addresses are real, the orders are invented. Chances of nobody home ({P_FIRST:.0%} the first time, "
                       f"{P_AGAIN:.0%} after that) and of refusing ({P_REFUSED:.0%}) are assumptions.",
        "vans": [{"id": v.vehicle_id, "model": MODELS.get(v.type_id, v.model), "maxKg": v.max_weight_kg, "maxM3": v.max_volume_m3, "litresPerKm": v.fuel_l_per_km} for v in data.vehicles],
        "days": [{"day": i, "file": f"day{i}.json"} for i in range(1, a.days + 1)],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
