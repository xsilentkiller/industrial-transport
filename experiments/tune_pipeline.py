"""Tune the discrete swarm on 100 days with 5 seeds, then test it once.

    python -u -m experiments.tune_pipeline           # tuning, stops after stage 3
    python -u -m experiments.tune_pipeline --test    # then the test on the 100 unused days

Both are resumable.  Without --test the test days are never touched.

Rules: docs/superpowers/specs/2026-11-29-trip-relinking-design.md.  Every stage
is an ``experiments.compare_methods`` run in ``comparison/`` (finished runs are
kept, so the pipeline can be restarted).  Decisions are written to
``output/tuning_result/decisions.json`` as they are made.
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
import traceback
from datetime import datetime
from pathlib import Path

from experiments.b_variants import TODAY, setting, setting_name

ROOT = Path(__file__).resolve().parents[1]
COMP = ROOT / "comparison"
OUT = ROOT / "output" / "tuning_result"
DAYS = ROOT / "cache" / "osm_days"
SEEDS = [1, 2, 3, 4, 5]
MODES = ["trip", "trips", "snap", "mixed"]
CHANGES = [("c", 1.5), ("c", 3.0), ("inertia", 0.1), ("inertia", 0.4), ("swarm", 20), ("swarm", 80)]
ROUND1 = {"B_c2m1s40": "segment", **{f"B_{m}": m for m in MODES}}


# ---------------------------------------------------------------------------
# Reading results
# ---------------------------------------------------------------------------
def load(name: str, freeze: bool = False) -> list[dict]:
    with open(COMP / name / "runs.csv", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["freeze"] == str(int(freeze))]


def check(rows: list[dict], expected: int) -> None:
    bad = [r for r in rows if r["error"]]
    if bad:
        raise RuntimeError(f"{len(bad)} run(s) failed, first: {bad[0]['method']} {bad[0]['instance']}: {bad[0]['error']}")
    if len(rows) != expected:
        raise RuntimeError(f"expected {expected} runs, found {len(rows)}")


def table(rows: list[dict]) -> dict:
    """method -> {(day, seed): objective}"""
    out: dict = {}
    for r in rows:
        out.setdefault(r["method"], {})[(r["instance"], r["seed"])] = float(r["objective"])
    return out


def mean(t: dict, m: str) -> float:
    return st.fmean(t[m].values())


def ranking(t: dict, names) -> list[str]:
    return sorted(names, key=lambda m: mean(t, m))


def day_means(t: dict, m: str) -> dict:
    days: dict = {}
    for (day, _), x in t[m].items():
        days.setdefault(day, []).append(x)
    return {d: st.fmean(v) for d, v in days.items()}


def swarm_share(rows: list[dict], m: str) -> float:
    part = {k: sum(float(r[k] or 0) for r in rows if r["method"] == m)
            for k in ("credit_swarm", "credit_local_search", "credit_final_polish")}
    total = sum(part.values())
    return part["credit_swarm"] / total if total else 0.0


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------
def stage1_candidates(best: str, second: str) -> list[str]:
    out = [TODAY, setting_name(best)]
    out += [setting_name(best, **{k: v}) for k, v in CHANGES]
    out += [setting_name(second), setting_name(second, c=3.0), setting_name(second, swarm=80)]
    out += [setting_name("segment", c=3.0), setting_name("segment", inertia=0.4), setting_name("segment", swarm=80)]
    return list(dict.fromkeys(out))


def combination(t: dict, best: str) -> str | None:
    """The best helpful value of every knob, if at least two knobs help."""
    base = mean(t, setting_name(best))
    pick: dict = {}
    for k, v in CHANGES:
        x = mean(t, setting_name(best, **{k: v}))
        if x < base and (k not in pick or x < pick[k][0]):
            pick[k] = (x, v)
    return setting_name(best, **{k: v for k, (_, v) in pick.items()}) if len(pick) >= 2 else None


def adopt(t: dict, rows: list[dict], finalists: list[str]) -> dict:
    from scipy.stats import wilcoxon
    cand = ranking(t, finalists)[0]
    a, b = day_means(t, cand), day_means(t, TODAY)
    d = [a[k] - b[k] for k in sorted(a)]
    p = float(wilcoxon(d).pvalue) if any(d) else 1.0
    share = swarm_share(rows, cand)
    ok = st.fmean(d) < 0 and p < 0.05 and share >= 0.85
    return {"candidate": cand, "mean_difference": st.fmean(d), "days_won": sum(x < 0 for x in d), "days": len(d),
            "p": p, "swarm_share": share, "adopted": ok, "tuned": cand if ok else TODAY}


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------
def say(text: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M} {text}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pipeline.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def record(**kw) -> None:
    p = OUT / "decisions.json"
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    d.update(kw)
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1), encoding="utf-8")


def run(name: str, instances: list, methods: list[str], ablation: int = 0, plans: bool = False) -> list[dict]:
    from experiments import compare_methods as cm
    say(f"{name}: {len(methods)} settings x {len(instances)} days x {len(SEEDS)} seeds, learning off on {ablation} days")
    argv = ["--name", name, "--instances", *map(str, instances), "--seeds", *map(str, SEEDS),
            "--ablation-instances", str(ablation), *(["--save-plans"] if plans else []), "--methods", *methods]
    try:
        cm.main(argv)
    except Exception:  # the runs are stored one by one; only the HTML report may be missing
        say(f"{name}: " + traceback.format_exc().strip().splitlines()[-1])
    rows = [r for r in load(name) if r["method"] in methods]
    check(rows, len(methods) * len(instances) * len(SEEDS))
    say(f"{name}: done, {len(rows)} runs")
    return rows


def days(kind: str, first: int, last: int) -> list[Path]:
    return sorted((DAYS / kind).glob("day_*"))[first - 1:last]


def judge_plans(name: str) -> None:
    """Every saved plan is recalculated from the data files alone."""
    from experiments import evaluate_plan as ev
    res = {f.name: ev.check_file(f) for f in sorted((COMP / name / "plans").glob("*.json"))}
    bad = [f for f, r in res.items() if r["problems"] or r["differences"]]
    record(judged={"plans": len(res), "failed": len(bad), "first_failed": bad[:10]})
    say(f"{name}: independent evaluator: {len(res) - len(bad)} of {len(res)} plans pass")


def write_report() -> None:
    try:
        from experiments import tuning_report
        tuning_report.main()
        say("result folders written")
    except Exception:
        say("report: " + traceback.format_exc().strip().splitlines()[-1])


def main(argv: list[str]) -> None:
    old = [ROOT / "instances_osm" / "road_tuning"]
    t = table(run("tune_trip_r1", sorted(old[0].glob("road_*")), list(ROUND1)))
    modes = [ROUND1[m] for m in ranking(t, [m for m in ROUND1 if ROUND1[m] != "segment"])]
    record(round1={m: mean(t, m) for m in ROUND1}, best_mode=modes[0], second_mode=modes[1])
    say(f"round 1: best mode {modes[0]}, second {modes[1]}")

    cands = stage1_candidates(modes[0], modes[1])
    t = table(run("tune100_stage1", days("tune100", 1, 8), cands))
    best5 = ranking(t, [m for m in cands if m != TODAY])[:5]
    combo = combination(t, modes[0])
    stage2 = list(dict.fromkeys([TODAY, *best5, *([combo] if combo else [])]))
    record(stage1={m: mean(t, m) for m in cands}, combination=combo, stage2_settings=stage2)
    say(f"stage 1: {', '.join(stage2)}")

    t = table(run("tune100_stage2", days("tune100", 9, 20), stage2))
    best2 = ranking(t, [m for m in stage2 if m != TODAY])[:2]
    record(stage2={m: mean(t, m) for m in stage2}, finalists=best2)
    say(f"stage 2: finalists {', '.join(best2)}")

    rows = run("tune100_stage3", days("tune100", 21, 100), [TODAY, *best2])
    t = table(rows)
    result = adopt(t, rows, best2)
    record(stage3={m: mean(t, m) for m in [TODAY, *best2]}, decision=result)
    say(f"stage 3: {json.dumps(result)}")

    if "--test" not in argv:
        write_report()
        say("PAUSED after stage 3: the test has not been started (--test starts it)")
        return

    tested = list(dict.fromkeys([result["tuned"], TODAY]))
    rows = run("test100", days("test100", 1, 100), tested, ablation=20, plans=True)
    check([r for r in load("test100", freeze=True) if r["method"] in tested], len(tested) * 20 * len(SEEDS))
    judge_plans("test100")
    t = table(rows)
    record(test={m: mean(t, m) for m in tested}, settings={m: setting(m) for m in tested}, finished=f"{datetime.now():%Y-%m-%d %H:%M}")
    write_report()
    say("all done")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except BaseException as e:
        say(f"STOPPED: {type(e).__name__}: {e}")
        sys.exit(1)
