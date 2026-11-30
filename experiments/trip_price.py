"""Does a price per trip in the Split step give fuller, cheaper trips?

    python -u -m experiments.trip_price       # resumable, about 2 hours

``DecoderConfig.dp_trip_fixed_cost`` exists in src/decoder.py (0 by default):
it only steers where Split cuts the tour and is never part of the cost.  Here
Tuned PSO runs with the price set, without any change to the solver.  The rules
were written before the results, see RULES.  Only tuning days are used.
"""

from __future__ import annotations

import csv
import json
import math
import random
import statistics as st
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
DAYS = ROOT / "cache" / "osm_days" / "tune100"
OUT = ROOT / "comparison" / "trip_price"
SEEDS = [1, 2, 3, 4, 5]
SETTINGS = {"price_5": (5.0, False), "price_10": (10.0, False), "price_20": (20.0, False), "truck_block": (0.0, True)}
FIELDS = ["setting", "price", "block", "instance", "seed", "freeze", "real_cost", "penalty", "objective", "feasible", "judge_ok", "trips", "truck_trips",
          "truck_m3", "truck_fill_pct", "distance_km", "overtime_h", "start_cost", "credit_swarm", "credit_final_polish", "evaluations", "runtime_s", "error"]
RULES = """Rules, written on 2026-11-29 at 23:50, before any of these runs (short trials
on day 8021 with 2,500 plans had been seen: prices 40 and 80 broke the 16 h day,
and the truck block hardly changed the plan):
1. Settings: a price of 5, 10 or 20 EUR per trip in the Split step, and the
   "truck block" (the front of the tour may become one truck trip).  The rest is
   Tuned PSO: trips, swarm 80, c 2, inertia 0.2, 20,000 scored plans.
2. Choice: tuning days 8001-8008, seeds 1-5, against the Tuned PSO runs that the
   100-day tuning already made on these days and seeds.  Control: Tuned PSO is run
   again with seed 1 and must give the stored numbers.
3. Confirmation: the cheapest setting on days 8009-8020, seeds 1-5, against the
   stored Tuned PSO runs of these days.  It "helps" only if it is cheaper on
   average with Wilcoxon p < 0.05 over the 12 day means.
4. If no setting is cheaper on the first 8 days, the confirmation is skipped.
5. Diagnosis: a plain local search (90 s, scored like the independent judge)
   starts from the Tuned PSO plans of seed 1.  It measures how much an inter-trip
   local search would still gain.  It is not part of any solver.
6. Nothing is adopted automatically, and no test day (5001-5100) is used."""


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
def truck_block(data, tour: list, config, k: int = 4):
    """The plan whose first trip is as many customers from the front of the tour as fit the truck (90 % volume, 50 customers)."""
    from src.cost import segment_stats
    from src.decoder import assign_trips, split_dp

    weight = volume = 0.0
    n = 0
    for c in tour[: int(data.params.max_customers_per_trip)]:
        weight += data.weight[c]
        volume += data.volume[c]
        if weight > data.vehicle_weight_cap[k] or volume > data.vehicle_usable_volume[k]:
            break
        n += 1
    if n < int(data.params.min_customers_per_trip) or n == len(tour):
        return None
    segments = [segment_stats(data, tour[:n]), *split_dp(data, tour[n:], config, enforce_min=False)]
    best = assign_trips(data, segments, config, method="truck-block")
    if best.penalty > 1e-7:
        hard = assign_trips(data, [segments[0], *split_dp(data, tour[n:], config, enforce_min=True)], config, method="truck-block-hard")
        if hard.objective < best.objective - 1e-9:
            best = hard
    return best


def solve(data, seed: int, price: float, budget: int = 20_000, freeze: bool = False, block: bool = False):
    from src.pso import improve_solution_trips
    from src.pso_discrete import DiscretePSO, DiscretePSOConfig

    class WithTruckBlock(DiscretePSO):
        """Scores a tour in both ways and keeps the cheaper plan (one evaluation, about twice the time)."""

        def _evaluate_tour(self, tour):
            score, sol = super()._evaluate_tour(tour)
            other = truck_block(self.data, tour, self.fast_decoder)
            if other is not None:
                polished = improve_solution_trips(self.data, other, self.fast_decoder, passes=1)
                other = polished if polished.objective < other.objective - 1e-9 else other
                if other.objective < score - 1e-9:
                    self._update_feasible(other)
                    score, sol = other.objective, other
            return score, sol

    cfg = DiscretePSOConfig(seed=seed, max_evaluations=budget, freeze_swarm=freeze, swarm_size=80, relink="trips")
    opt = (WithTruckBlock if block else DiscretePSO)(data, cfg)
    opt.fast_decoder = replace(opt.fast_decoder, dp_trip_fixed_cost=price)
    opt.final_decoder = replace(opt.final_decoder, dp_trip_fixed_cost=price)
    return opt.run()


def run_one(job: dict) -> dict:
    from experiments import evaluate_plan as ev
    from src.data_loader import load_problem

    row = {f: "" for f in FIELDS}
    row.update(setting=job["setting"], price=job["price"], block=int(job["block"]), instance=job["instance"], seed=job["seed"], freeze=int(job["freeze"]))
    t0 = perf_counter()
    try:
        path = DAYS / job["instance"]
        res = solve(load_problem(path), job["seed"], job["price"], job.get("budget", 20_000), job["freeze"], job["block"])
        best = res.best_feasible_solution or res.best_solution
        trips = [{"vehicle_id": int(t.vehicle_id), "customers": [int(c) for c in t.customers]} for t in best.trips]
        judge = ev.evaluate(ev.read_day(path), trips)
        truck = [t for t in best.trips if t.vehicle_id == 5]
        m3 = sum(t.metrics.volume_m3 for t in truck)
        credits = res.history[-1]["credits"]
        same = judge["feasible"] == bool(best.feasible) and abs(judge["real_cost"] - best.true_cost_eur) < 1e-3 and abs(judge["penalty"] - best.penalty) < 1e-3
        row.update(real_cost=round(best.true_cost_eur, 4), penalty=round(best.penalty, 4), objective=round(best.objective, 4), feasible=int(best.feasible),
                   judge_ok=int(same), trips=len(best.trips), truck_trips=len(truck), truck_m3=round(m3, 2),
                   truck_fill_pct=round(100 * m3 / (42.7 * len(truck)), 1) if truck else 0.0, distance_km=round(best.total_distance_km, 1),
                   overtime_h=round(float(best.vehicle_overtime_min.sum()) / 60, 2), start_cost=round(res.history[0]["best_score"], 2),
                   credit_swarm=round(credits["swarm"], 2), credit_final_polish=round(credits["final_polish"], 2), evaluations=res.evaluations)
        folder = Path(job["plans"])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{job['setting']}__{job['instance']}__s{job['seed']}.json").write_text(json.dumps(
            {"instance_path": path.relative_to(ROOT).as_posix(), "reported": {k: row[k] for k in ("real_cost", "penalty", "objective", "feasible")},
             "trips": trips}), encoding="utf-8")
    except Exception as exc:  # recorded, the others go on
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["runtime_s"] = round(perf_counter() - t0, 1)
    return row


# ---------------------------------------------------------------------------
# Diagnosis: a plain local search on a finished plan, scored like the judge
# ---------------------------------------------------------------------------
def local_search(day: dict, trips: list[dict], seconds: float = 90.0, seed: int = 1, start_temp: float = 3.0) -> list[dict]:
    rnd = random.Random(seed)
    p, orders, vans, km, mins, depot = day["params"], day["orders"], day["vehicles"], day["km"], day["minutes"], day["depot"]
    shift, end = p["shift_hours"] * 60.0, 960.0

    def trip_cost(v, t):
        if not t:
            return 0.0, 0.0
        x, route = vans[v], [depot, *t, depot]
        d = m = kg = m3 = 0.0
        for a, b in zip(route, route[1:]):
            d += km[a][b]
            m += mins[a][b]
        for c in t:
            o = orders[c]
            kg += o["weight"]
            m3 += o["volume"]
            m += o["load"] + o["unload"]
        cost = d * (x["fuel_l_per_km"] * p["fuel_price_per_l"] + x["maintenance_per_1000km"] / 1000) + m / 60 * x["wage_per_h"]
        cost += 1e5 * max(0.0, kg - x["max_weight_kg"]) + 1e5 * max(0.0, m3 - x["max_volume_m3"])
        cost += 100 * max(0.0, min(m3, x["max_volume_m3"]) - 0.9 * x["max_volume_m3"]) + 500 * max(0, 10 - len(t)) + 100 * max(0, len(t) - 50)
        return cost, m

    def day_cost(v, w):
        return max(0.0, w - shift) / 60 * vans[v]["wage_per_h"] + 1000 * max(0.0, w - end)

    plan = [[t["vehicle_id"], list(t["customers"])] for t in trips]
    cost = [trip_cost(*t) for t in plan]
    work = {v: 0.0 for v in vans}
    for t, c in zip(plan, cost):
        work[t[0]] += c[1]
    total = best = sum(c[0] for c in cost) + sum(day_cost(v, w) for v, w in work.items())
    keep = [(t[0], list(t[1])) for t in plan]
    near = {c: sorted((d for d in orders if d != c), key=lambda d: km[c][d] + km[d][c])[:25] for c in orders}
    where = {c: i for i, t in enumerate(plan) for c in t[1]}
    ids, t0 = list(orders), perf_counter()
    while (used := perf_counter() - t0) < seconds:
        temp = start_temp * (1 - used / seconds) + 0.02
        for _ in range(200):
            c = rnd.choice(ids)
            d = rnd.choice(near[c])
            i, j = where[c], where[d]
            a, b, kind = plan[i][1], plan[j][1], rnd.random()
            if i == j:
                x = list(a)
                if kind < 0.4:
                    u, v = sorted((a.index(c), a.index(d)))
                    x = a[:u] + a[u:v + 1][::-1] + a[v + 1:]
                else:
                    x.remove(c)
                    x.insert(x.index(d) + rnd.randint(0, 1), c)
                new = {i: x}
            elif kind < 0.45:
                x, y = list(a), list(b)
                x.remove(c)
                y.insert(y.index(d) + rnd.randint(0, 1), c)
                new = {i: x, j: y}
            elif kind < 0.75:
                x, y = list(a), list(b)
                e = d if rnd.random() < 0.3 else rnd.choice(y)
                x[x.index(c)], y[y.index(e)] = e, c
                new = {i: x, j: y}
            elif kind < 0.95:
                u, v = a.index(c) + 1, b.index(d) + rnd.randint(0, 1)
                new = {i: a[:u] + b[v:], j: b[:v] + a[u:]}
            else:
                x, y = list(a), list(b)
                u = x.index(c)
                seg = x[u:u + rnd.randint(2, 6)]
                del x[u:u + len(seg)]
                v = y.index(d) + 1
                y[v:v] = seg
                new = {i: x, j: y}
            fresh = {k: trip_cost(plan[k][0], x) for k, x in new.items()}
            dw: dict = {}
            for k, x in fresh.items():
                dw[plan[k][0]] = dw.get(plan[k][0], 0.0) + x[1] - cost[k][1]
            delta = sum(x[0] - cost[k][0] for k, x in fresh.items()) + sum(day_cost(v, work[v] + w) - day_cost(v, work[v]) for v, w in dw.items())
            if delta < 0 or rnd.random() < math.exp(-delta / temp):
                for k, x in new.items():
                    plan[k][1], cost[k] = x, fresh[k]
                    for q in x:
                        where[q] = k
                for v, w in dw.items():
                    work[v] += w
                total += delta
                if total < best - 1e-9:
                    best, keep = total, [(t[0], list(t[1])) for t in plan]
    return [{"vehicle_id": v, "customers": t} for v, t in keep if t]


def diagnose(job: dict) -> dict:
    from experiments import evaluate_plan as ev

    plan = json.loads(Path(job["plan"]).read_text(encoding="utf-8"))
    day = ev.read_day(ROOT / plan["instance_path"])
    before, after = ev.evaluate(day, plan["trips"]), ev.evaluate(day, local_search(day, plan["trips"], job.get("seconds", 90.0)))
    return {"instance": Path(plan["instance_path"]).name, "before": round(before["objective"], 4), "after": round(after["objective"], 4),
            "km_before": round(before["distance_km"], 1), "km_after": round(after["distance_km"], 1), "feasible_after": int(after["feasible"])}


# ---------------------------------------------------------------------------
# All runs
# ---------------------------------------------------------------------------
def rows() -> list[dict]:
    p = OUT / "runs.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def days(first: int, last: int) -> list[str]:
    return [f"day_{d}" for d in range(first, last + 1)]


def jobs_for(setting: str, names: list[str], seeds: list[int]) -> list[dict]:
    price, block = SETTINGS.get(setting, (0.0, False))
    return [{"setting": setting, "price": price, "block": block, "instance": d, "seed": s, "freeze": False, "plans": str(OUT / "plans")}
            for d in names for s in seeds]


def execute(jobs: list[dict]) -> None:
    from experiments.compare_methods import retry

    OUT.mkdir(parents=True, exist_ok=True)
    done = {(r["setting"], r["instance"], r["seed"]) for r in rows() if not r["error"]}
    todo = [j for j in jobs if (j["setting"], j["instance"], str(j["seed"])) not in done]
    print(f"{len(todo)} runs to do", flush=True)

    def store(row):
        p = OUT / "runs.csv"
        new = not p.exists()
        with open(p, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)

    with ProcessPoolExecutor(max_workers=7) as ex:
        futs = [ex.submit(run_one, j) for j in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            retry(lambda: store(row))
            print(f"[{k}/{len(todo)}] {row['setting']} {row['instance']} seed {row['seed']}: {row['error'] or row['objective']}  {row['runtime_s']} s", flush=True)


def stored_tuned() -> dict:
    """(day, seed) -> objective of Tuned PSO in the 100-day tuning."""
    out = {}
    for name in ("tune100_stage1", "tune100_stage2"):
        with open(ROOT / "comparison" / name / "runs.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["method"] == "T_trips_c2_i0.2_s80" and not r["error"]:
                    out[(r["instance"], r["seed"])] = float(r["objective"])
    return out


def compare(setting: str, names: list[str]) -> dict:
    from scipy.stats import t as student
    from scipy.stats import wilcoxon

    base = stored_tuned()
    mine = {(r["instance"], r["seed"]): float(r["objective"]) for r in rows() if r["setting"] == setting and r["instance"] in names and not r["error"]}
    if len(mine) != len(names) * len(SEEDS):
        raise RuntimeError(f"{setting}: {len(mine)} of {len(names) * len(SEEDS)} runs")
    per: dict = {}
    for k, x in mine.items():
        per.setdefault(k[0], []).append(x - base[k])
    d = [st.fmean(v) for _, v in sorted(per.items())]
    half = float(student.ppf(0.975, len(d) - 1)) * st.stdev(d) / len(d) ** 0.5
    return {"setting": setting, "runs": len(mine), "mean": st.fmean(mine.values()), "tuned": st.fmean(base[k] for k in mine), "diff": st.fmean(d),
            "low": st.fmean(d) - half, "high": st.fmean(d) + half, "wins": sum(x < 0 for x in d), "days": len(d),
            "p": float(wilcoxon(d).pvalue) if any(d) else 1.0}


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rules.txt").write_text(RULES, encoding="utf-8")
    first, second = days(8001, 8008), days(8009, 8020)
    jobs = jobs_for("control", first, [1])
    for s in SETTINGS:
        jobs += jobs_for(s, first, SEEDS)
    execute(jobs)
    base = stored_tuned()
    control = {(r["instance"], r["seed"]): float(r["objective"]) for r in rows() if r["setting"] == "control" and not r["error"]}
    result = {"control_identical": sum(abs(x - base[k]) < 1e-3 for k, x in control.items()), "control_runs": len(control),
              "choice": [compare(s, first) for s in SETTINGS]}
    best = min(result["choice"], key=lambda c: c["diff"])
    result["best"] = best["setting"]
    if best["diff"] < 0:
        execute(jobs_for(best["setting"], second, SEEDS))
        c = compare(best["setting"], second)
        result["confirmation"] = {**c, "helps": c["diff"] < 0 and c["p"] < 0.05}
    with ProcessPoolExecutor(max_workers=7) as ex:
        result["diagnosis"] = list(ex.map(diagnose, [{"plan": str(OUT / "plans" / f"control__{d}__s1.json")} for d in first]))
    (OUT / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    run()
