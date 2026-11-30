"""PyVRP on our delivery days, as the known solver to measure against.

    <venv python> -m experiments.pyvrp_benchmark --days cache/osm_days/test100 --first 20 \
        --volume 0.9 --seconds 100 --repair 90 --out comparison/bench_pyvrp

Needs PyVRP only (kept in its own environment, not in requirements.txt) and
uses no code of our solver.  Modelled exactly: the mixed fleet and its costs,
several trips per van (reloads), weight and volume, 8 h shift, overtime
premium, end of the day, road km and minutes.  As a hard limit instead of a
soft one: at most 50 customers per trip.  Not modelled: the minimum of 10
customers per trip.  ``--volume`` is the usable part of the cargo space.
``--repair`` seconds of plain local search (experiments/trip_price.py) then
make the plan obey all our rules; both plans are kept.

Every plan is written in the format of experiments/evaluate_plan.py and scored
by that judge with the rules of the day folder; runs.csv holds its numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from experiments import evaluate_plan as ev

ROOT = Path(__file__).resolve().parents[1]
KM, MIN, KG, M3, EUR = 100, 100, 1_000, 10_000, 1_000_000     # integer units per km, min, kg, m3, EUR
MAX_PENALTY = 1e7                # PyVRP's own limit (1e5) is too low for these units
RULES = """Rules, written on 2026-11-30 at 00:10, before any run on a test day (trials on
tuning day 8021 had been seen):
1. Days: test days 5001-5020, the first 20 of the 100-day test.  Seeds 1-5.
2. PyVRP gets 100 s with 90 % of the cargo volume, then 90 s of local search make
   its plan obey all our rules: about the time of a Tuned PSO run tonight (190 s).
   7 runs at once on the same laptop, like the swarm.
3. Tuned PSO and Basic PSO: the stored runs of the 100-day test, nothing is rerun.
4. Every plan is scored by experiments/evaluate_plan.py with all our rules.
5. Reported: PyVRP alone (it does not know the minimum of 10 customers) and PyVRP
   + repair; mean over the seeds per day, paired differences over the 20 days,
   Wilcoxon p.  Reported whatever the result is."""
FIELDS = ["instance", "seed", "seconds", "volume", "repair", "fixed_real_cost", "fixed_penalty", "fixed_objective", "fixed_feasible",
          "fixed_trips", "fixed_km", "real_cost", "penalty", "objective", "feasible", "trips", "short_trips",
          "distance_km", "longest_day_h", "iterations", "solver_cost", "runtime_s", "error"]


def _up(x: float) -> int:
    return int(-(-round(x * 1e6) // 10 ** 6))


def model(day: dict, volume: float):
    from pyvrp import Model

    p, depot_id = day["params"], day["depot"]
    if day["minutes"] is None:
        raise ValueError("only road datasets (one driving time for all vans)")
    if p.get("last_delivery_by") or p.get("night_rate_from"):
        raise ValueError("last_delivery_by / night_rate_from are not modelled")
    customers = sorted(day["orders"])
    m = Model()
    where = {c: m.add_location(i, 0) for i, c in enumerate([depot_id, *customers])}
    depot = m.add_depot(where[depot_id])
    for c in customers:
        o = day["orders"][c]
        load = o["load"] if p["loading_counts_as_work_time"] else 0.0
        m.add_client(where[c], delivery=[_up(o["weight"] * KG), _up(o["volume"] * M3), 1], service_duration=round((load + o["unload"]) * MIN))
    start = ev._clock(p.get("day_start", "08:00"))
    shift = round(p["shift_hours"] * 60 * MIN)
    end = None if p.get("hard_day_end") is None else round((ev._clock(p["hard_day_end"]) - start) * MIN)
    for vid, v in day["vehicles"].items():
        wage = round(v["wage_per_h"] / 60 * EUR / MIN)
        m.add_vehicle_type(1, capacity=[int(v["max_weight_kg"] * KG), int(v["max_volume_m3"] * volume * M3 + 1e-6), p["max_customers_per_trip"]],
                           start_depot=depot, end_depot=depot, reload_depots=[depot], max_reloads=15,
                           unit_distance_cost=round((v["fuel_l_per_km"] * p["fuel_price_per_l"] + v["maintenance_per_1000km"] / 1000) * EUR / KM),
                           unit_duration_cost=wage, unit_overtime_cost=round(wage * (p["overtime_multiplier"] - 1)),
                           shift_duration=shift, max_overtime=0 if end is None else end - shift, name=str(vid))
    for a in where:
        for b in where:
            if a != b:
                m.add_edge(where[a], where[b], distance=round(day["km"][a][b] * KM), duration=round(day["minutes"][a][b] * MIN))
    return m, customers


def trips_of(best, customers: list, vehicles: list) -> list[dict]:
    out = []
    for route in best.routes():
        trip: list = []
        for a in route:
            if a.is_client():
                trip.append(customers[a.idx])
            elif trip:
                out.append({"vehicle_id": vehicles[route.vehicle_type()], "customers": trip})
                trip = []
        if trip:
            out.append({"vehicle_id": vehicles[route.vehicle_type()], "customers": trip})
    return out


def save(job: dict, name: str, trips: list, row: dict, prefix: str) -> None:
    plan = {"method": name, "instance": job["instance"], "seed": job["seed"], "instance_path": job["path"], "trips": trips,
            "reported": {k: row[prefix + k] for k in ("real_cost", "penalty", "objective", "feasible")}}
    out = Path(job["out"]) / "plans"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}__{job['instance']}__s{job['seed']}.json").write_text(json.dumps(plan), encoding="utf-8")


def run(job: dict) -> dict:
    from pyvrp import PenaltyParams, SolveParams
    from pyvrp.stop import MaxRuntime

    row = {f: "" for f in FIELDS}
    row.update(instance=job["instance"], seed=job["seed"], seconds=job["seconds"], volume=job["volume"], repair=job.get("repair", 0.0))
    t0 = perf_counter()
    try:
        day = ev.read_day(ROOT / job["path"])
        m, customers = model(day, job["volume"])
        res = m.solve(MaxRuntime(job["seconds"]), seed=job["seed"], display=False, collect_stats=False,
                      params=SolveParams(penalty=PenaltyParams(max_penalty=MAX_PENALTY)))
        if not res.is_feasible():
            raise RuntimeError("no plan within PyVRP's limits")
        trips = trips_of(res.best, customers, list(day["vehicles"]))
        r = ev.evaluate(day, trips)
        row.update(real_cost=round(r["real_cost"], 4), penalty=round(r["penalty"], 4), objective=round(r["objective"], 4), feasible=int(r["feasible"]),
                   trips=len(trips), short_trips=sum(len(t["customers"]) < 10 for t in trips), distance_km=round(r["distance_km"], 2),
                   longest_day_h=round(r["longest_day_h"], 3), iterations=res.num_iterations, solver_cost=round(res.cost() / EUR, 4))
        save(job, "pyvrp", trips, row, "")
        if job.get("repair"):
            from experiments.trip_price import local_search

            better = local_search(day, trips, job["repair"], job["seed"])
            f = ev.evaluate(day, better)
            row.update(fixed_real_cost=round(f["real_cost"], 4), fixed_penalty=round(f["penalty"], 4), fixed_objective=round(f["objective"], 4),
                       fixed_feasible=int(f["feasible"]), fixed_trips=len(better), fixed_km=round(f["distance_km"], 2))
            save(job, "pyvrp_repair", better, row, "fixed_")
    except Exception as exc:  # recorded, the benchmark goes on
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["runtime_s"] = round(perf_counter() - t0, 2)
    return row


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--days", required=True, help="folder with day folders")
    ap.add_argument("--first", type=int, default=1000, help="only the first N days")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--seconds", type=float, default=165.0)
    ap.add_argument("--repair", type=float, default=0.0)
    ap.add_argument("--volume", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "rules.txt").write_text(RULES, encoding="utf-8")
    path = a.out / "runs.csv"
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            done = {(r["instance"], r["seed"], r["volume"], r["seconds"]) for r in csv.DictReader(f) if not r["error"]}
    folders = sorted(p for p in (ROOT / a.days).resolve().glob("*") if (p / "params.json").exists())[: a.first]
    jobs = [{"instance": p.name, "path": p.relative_to(ROOT).as_posix(), "seed": s, "seconds": a.seconds, "volume": a.volume, "repair": a.repair, "out": str(a.out)}
            for p in folders for s in a.seeds if (p.name, str(s), str(a.volume), str(a.seconds)) not in done]
    print(f"{len(folders)} days x {len(a.seeds)} seeds, {a.seconds:g} s, volume {a.volume:g}: {len(jobs)} runs to do", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run, j) for j in jobs]
        for k, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            new = not path.exists()
            with open(path, "a", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                w.writerow(row)
            print(f"[{k}/{len(jobs)}] {row['instance']} seed {row['seed']}: " + (row["error"] or f"{row['real_cost']:.2f} EUR, penalty {row['penalty']:.2f}, "
                  f"{row['trips']} trips, {row['short_trips']} short, repaired {row['fixed_objective']}"), flush=True)
    print("Saved", path)


if __name__ == "__main__":
    main()
