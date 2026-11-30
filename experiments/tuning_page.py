"""One web page with everything about the 100-day tuning.

    python -m experiments.tuning_page            # output/tuning_result/index.html

Reads the stage folders in ``comparison/`` and ``output/tuning_result/``; works
while a stage is still running (then only days finished by every setting and
seed are compared, and no decision is shown).  The page is
``tuning_page.html`` with the numbers put in as JSON; it needs no server.
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
from datetime import datetime
from pathlib import Path

from scipy.stats import t as student

from experiments import tune_pipeline as tp
from experiments.b_variants import TODAY, VARIANTS, setting_name

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("tuning_page.html")
STAGES = [
    {"id": "tune_trip_r1", "title": "Round 1", "days": "4 older tuning days (7001-7004)", "n_days": 4,
     "why": "Which way of copying works at all?"},
    {"id": "tune100_stage1", "title": "Round 2", "days": "tuning days 8001-8008", "n_days": 8,
     "why": "Change one value at a time, 14 settings."},
    {"id": "tune100_stage2", "title": "Round 3", "days": "tuning days 8009-8020", "n_days": 12,
     "why": "The best five, the combination and Basic PSO on new days."},
    {"id": "tune100_stage3", "title": "Final round", "days": "tuning days 8021-8100", "n_days": 80,
     "why": "The two finalists against Basic PSO on 80 new days. Only this round decides."},
]
CREDITS = ("credit_swarm", "credit_local_search", "credit_final_polish")
HEAVY = 1.3                      # start plan more than 30 % above the result: it breaks the day window
CURVE_X = list(range(0, 20001, 500))


def num(r: dict, k: str) -> float:
    return float(r[k] or 0)


def alias(m: str) -> str:
    return setting_name(tp.ROUND1[m]) if m in tp.ROUND1 else m


MODE_NAMES = {"segment": "random piece", "trip": "one trip", "trips": "several trips", "snap": "piece of whole trips", "mixed": "mix"}


def pso_names(dec: dict) -> dict:
    """The names readers see: Basic PSO, Tuned PSO and Runner-up PSO (the last two once the tuning has adopted a setting)."""
    out = {TODAY: "Basic PSO"}
    d = dec.get("decision") or {}
    if d.get("adopted"):
        out.update({m: "Runner-up PSO" for m in dec.get("finalists", []) if m != d["tuned"]})
        out[d["tuned"]] = "Tuned PSO"
    return out


def describe(m: str, names: dict | None = None) -> dict:
    v = VARIANTS[m]
    d = {"name": m, "mode": v.get("relink", "segment"), "c": v["c1"], "inertia": v.get("inertia", 0.2), "swarm": v["swarm_size"]}
    extra = [f"{n} {d[k]:g}" for k, n, base in (("c", "learning", 2.0), ("inertia", "own changes", 0.2), ("swarm", "swarm", 40)) if d[k] != base]
    d["detail"] = ", ".join([MODE_NAMES[d["mode"]], *extra])
    d["label"] = (names or {TODAY: "Basic PSO"}).get(m, d["detail"])
    d["pull"] = 1 - 1 / (2 * d["c"]) if d["c"] >= 1 else d["c"] / 2     # chance of one pull per step
    d["iterations"] = 20000 // d["swarm"] - 1
    return d


def interval(d: list[float]) -> dict:
    n = len(d)
    half = float(student.ppf(0.975, n - 1)) * st.stdev(d) / n ** 0.5 if n > 1 else 0.0
    return {"mean": st.fmean(d), "low": st.fmean(d) - half, "high": st.fmean(d) + half, "wins": sum(x < 0 for x in d), "n": n}


def share(rows: list[dict]) -> float:
    part = {k: sum(num(r, k) for r in rows) for k in CREDITS}
    total = sum(part.values())
    return part["credit_swarm"] / total if total else 0.0


def read(folder: Path, freeze: str = "0") -> list[dict]:
    p = folder / "runs.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [{**r, "raw": r["method"], "method": alias(r["method"])} for r in csv.DictReader(f)
                if r["freeze"] == freeze and alias(r["method"]) in VARIANTS]


def curves(folder: Path, rows: list[dict], used: set) -> dict:
    """Mean cost of the best plan against the number of scored plans."""
    p = folder / "curves.json"
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:           # the running stage is writing the file right now
        return {}
    out: dict = {}
    for r in rows:
        c = raw.get(f"{r['raw']}|{r['instance']}|{r['seed']}|0")
        if not c or r["instance"] not in used:
            continue
        ys, i, best = [], 0, c[0][1]
        for x in CURVE_X:
            while i < len(c) and c[i][0] <= x:
                best = c[i][1]
                i += 1
            ys.append(best)
        out.setdefault(r["method"], []).append(ys)
    return {m: [round(st.fmean(col), 2) for col in zip(*v)] for m, v in out.items()}


def stage(comp: Path, info: dict) -> dict:
    folder = comp / info["id"]
    every = read(folder)
    ok = [r for r in every if not r["error"]]
    methods = list(dict.fromkeys(r["method"] for r in every))
    seeds = len(tp.SEEDS)
    seen: dict = {}
    for r in ok:
        seen.setdefault(r["instance"], set()).add((r["method"], r["seed"]))
    used = {d for d, v in seen.items() if len(v) == len(methods) * seeds}
    rows = [r for r in ok if r["instance"] in used]
    heavy = sorted({r["instance"] for r in rows if num(r, "start_cost") > HEAVY * num(r, "objective")})
    expected = len(methods) * info["n_days"] * seeds
    out = {**info, "settings": methods, "finished_runs": len(ok), "failed_runs": len(every) - len(ok), "expected_runs": expected,
           "complete": bool(methods) and len(ok) == expected, "compared_days": sorted(used), "heavy_days": heavy,
           "cpu_hours": sum(num(r, "runtime_s") for r in ok) / 3600, "infeasible": sum(r["feasible"] != "1" for r in ok), "rows": [], "day_means": {}, "seed_means": {}}
    if not rows:
        return out
    by: dict = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r)
    means = {}
    for m, v in by.items():
        per: dict = {}
        for r in v:
            per.setdefault(r["instance"], []).append(num(r, "objective"))
        means[m] = {d: st.fmean(x) for d, x in per.items()}
        out["day_means"][m] = [round(means[m][d], 2) for d in out["compared_days"]]
        out["seed_means"][m] = [round(st.fmean(num(r, "objective") for r in v if r["seed"] == str(s)), 2) for s in tp.SEEDS]
    for m, v in by.items():
        per = {}
        for r in v:
            per.setdefault(r["instance"], []).append(num(r, "objective"))
        calm = [r for r in v if r["instance"] not in heavy]
        row = {"name": m, "runs": len(v), "cost": st.fmean(num(r, "real_cost") for r in v), "penalty": st.fmean(num(r, "penalty") for r in v),
               "objective": st.fmean(num(r, "objective") for r in v), "median": st.median(num(r, "objective") for r in v),
               "best": min(num(r, "objective") for r in v), "worst": max(num(r, "objective") for r in v),
               "best_of_5": st.fmean(min(x) for x in per.values()), "spread": st.fmean((max(x) - min(x)) / min(x) * 100 for x in per.values()),
               "share_raw": share(v), "share": share(calm), "polish": st.fmean(num(r, "credit_final_polish") for r in calm),
               "swarm_gain": st.fmean(num(r, "credit_swarm") for r in calm), "start": st.fmean(num(r, "start_cost") for r in calm),
               "seconds": st.median(num(r, "runtime_s") for r in v), "feasible": st.fmean(int(r["feasible"]) for r in v)}
        if TODAY in means and m != TODAY:
            row["vs"] = interval([means[m][d] - means[TODAY][d] for d in out["compared_days"]])
        out["rows"].append(row)
    out["rows"].sort(key=lambda r: r["objective"])
    out["curves"] = curves(folder, rows, used - set(heavy))
    # one value changed, everything else as in the same way of copying
    out["effects"] = []
    for mode in ("snap", "trips", "segment"):
        base = setting_name(mode)
        if base not in means:
            continue
        for knob, vals in (("c", (1.5, 3.0)), ("inertia", (0.1, 0.4)), ("swarm", (20, 80))):
            for val in vals:
                m = setting_name(mode, **{knob: val})
                if m in means:
                    out["effects"].append({"mode": mode, "knob": knob, "value": val,
                                           **interval([means[m][d] - means[base][d] for d in out["compared_days"]])})
    return out


def test_result(comp: Path, dec: dict) -> dict | None:
    """Numbers of the final test, once the pipeline has closed it (decisions.json has "test")."""
    tuned = (dec.get("decision") or {}).get("tuned")
    if "test" not in dec or tuned is None or tuned == TODAY:
        return None
    on = [r for r in read(comp / "test100") if not r["error"]]
    off = {(r["instance"], r["seed"]): num(r, "objective") for r in read(comp / "test100", "1") if not r["error"] and r["method"] == tuned}
    cost = {m: {(r["instance"], r["seed"]): num(r, "objective") for r in on if r["method"] == m} for m in (TODAY, tuned)}
    per: dict = {}
    for k, x in cost[tuned].items():
        per.setdefault(k[0], []).append(x - cost[TODAY][k])
    d = [st.fmean(v) for v in per.values()]
    half = float(student.ppf(0.975, len(d) - 1)) * st.stdev(d) / len(d) ** 0.5
    heavy = {r["instance"] for r in on if num(r, "start_cost") > HEAVY * num(r, "objective")}
    calm = [r for r in on if r["method"] == tuned and r["instance"] not in heavy]
    gap = [x - cost[tuned][k] for k, x in off.items()]
    return {"days": len(d), "runs": len(on), "tuned": st.fmean(cost[tuned].values()), "basic": st.fmean(cost[TODAY].values()), "diff": st.fmean(d),
            "low": st.fmean(d) - half, "high": st.fmean(d) + half, "wins": sum(x < 0 for x in d), "share": tp.swarm_share(calm, tuned),
            "off_runs": len(gap), "off_days": len({k[0] for k in off}), "off_diff": st.fmean(gap) if gap else None, "off_worse": sum(x > 0 for x in gap),
            "judged": dec.get("judged")}


def collect(comp: Path, tuning: Path) -> dict:
    stages = [stage(comp, s) for s in STAGES]
    p = tuning / "decisions.json"
    dec = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    log = tuning / "pipeline.log"
    rules = ROOT / "docs" / "superpowers" / "specs" / "2026-11-29-trip-relinking-design.md"
    names = list(dict.fromkeys(m for s in stages for m in s["settings"]))
    days = list(dict.fromkeys(d for s in stages for d in s["compared_days"]))
    runs = []
    for si, s in enumerate(STAGES):
        for r in read(comp / s["id"]):
            if r["error"]:
                continue
            runs.append([si, names.index(r["method"]), r["instance"].rsplit("_", 1)[-1], int(r["seed"]), round(num(r, "real_cost"), 2),
                         round(num(r, "penalty"), 2), round(num(r, "start_cost"), 1), round(num(r, "credit_swarm"), 1),
                         round(num(r, "credit_final_polish"), 1), round(num(r, "runtime_s"))])
    if dec.get("decision") and not stages[-1]["complete"]:
        dec = {k: v for k, v in dec.items() if k not in ("decision", "stage3")}
    shown = pso_names(dec)
    return {"generated": f"{datetime.now():%Y-%m-%d %H:%M}", "today": TODAY, "seeds": tp.SEEDS, "settings": {m: describe(m, shown) for m in names}, "modes": MODE_NAMES,
            "stages": stages, "decisions": dec, "curve_x": CURVE_X, "runs": runs, "n_days": len(days), "python": sys.version.split()[0],
            "test_started": (comp / "test100" / "runs.csv").exists(), "test": test_result(comp, dec),
            "log": log.read_text(encoding="utf-8") if log.exists() else "", "rules": rules.read_text(encoding="utf-8") if rules.exists() else ""}


def build(comp: Path = ROOT / "comparison", tuning: Path = ROOT / "output" / "tuning_result", fragment: Path | None = None) -> Path:
    data = json.dumps(collect(comp, tuning), separators=(",", ":")).replace("</", "<\\/")
    body = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", data)
    tuning.mkdir(parents=True, exist_ok=True)
    out = tuning / "index.html"
    out.write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                   "<style>body{margin:0}</style></head><body>" + body + "</body></html>", encoding="utf-8")
    if fragment:
        fragment.write_text(body, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build(fragment=Path(sys.argv[1]) if len(sys.argv) > 1 else None))
