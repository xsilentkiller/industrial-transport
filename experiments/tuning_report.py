"""Result folders of the 100-day tuning (experiments/tune_pipeline.py).

    python -m experiments.tuning_report

    output/tuning_result/    report.html, charts, runs.csv, summary.csv, logs,
                             decisions.json, rules.md
    output/testing_result/   the same for the final test on the 100 unused days

Works on whatever is finished; missing stages are left out and said so.
"""

from __future__ import annotations

import base64
import csv
import html
import json
import math
import shutil
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments import tune_pipeline as tp  # noqa: E402
from experiments.b_variants import TODAY, VARIANTS, setting_name  # noqa: E402
from experiments.tuning_page import MODE_NAMES, pso_names  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COMP = ROOT / "comparison"
TUNING = ROOT / "output" / "tuning_result"
TESTING = ROOT / "output" / "testing_result"
RULES = ROOT / "docs" / "superpowers" / "specs" / "2026-11-29-trip-relinking-design.md"
STAGES = [("tune_trip_r1", "Round 1", "4 old tuning days, 5 seeds"),
          ("tune100_stage1", "Round 2", "tuning days 1-8, 5 seeds"),
          ("tune100_stage2", "Round 3", "tuning days 9-20, 5 seeds"),
          ("tune100_stage3", "Final round", "tuning days 21-100, 5 seeds")]
BLUE, ORANGE, GREY, INK, SOFT = "#2a78d6", "#eb6834", "#b4b9be", "#1f2933", "#5b6670"
MODE_TEXT = {
    "segment": "a random block of customers",
    "trip": "one whole trip",
    "trips": "1 to 4 whole trips",
    "snap": "a random block widened to whole trips",
    "mixed": "a whole trip or a random block, half and half",
}
KNOB_TEXT = {
    "relink": ("What is copied", "what a particle copies from the better plan"),
    "c": ("Learning strength c1 = c2", "how often it copies from its own best and from the swarm's best"),
    "inertia": ("Inertia", "how often it makes a random change of its own"),
    "swarm": ("Swarm size", "number of plans that search together"),
}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": SOFT, "text.color": INK,
                     "xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "axes.grid": False})


# ---------------------------------------------------------------------------
def rows_of(name: str, freeze: bool = False) -> list[dict]:
    p = COMP / name / "runs.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if not r["error"] and r["freeze"] == str(int(freeze))]


def alias(m: str) -> str:
    """Round 1 uses the older preset names of the same settings."""
    return setting_name(tp.ROUND1[m]) if m in tp.ROUND1 else m


def parts(m: str) -> dict:
    v = VARIANTS[alias(m)]
    return {"relink": v.get("relink", "segment"), "c": v["c1"], "inertia": v.get("inertia", 0.2), "swarm": v["swarm_size"]}


NAMES: dict = {TODAY: "Basic PSO"}     # main() adds Tuned PSO and Runner-up PSO


def label(m: str) -> str:
    if alias(m) in NAMES:
        return NAMES[alias(m)]
    k = parts(m)
    base = parts(TODAY)
    extra = [f"{n} {k[q]:g}" for q, n in (("c", "learning"), ("inertia", "own changes"), ("swarm", "swarm")) if k[q] != base[q]]
    return MODE_NAMES[k["relink"]] + (", " + ", ".join(extra) if extra else "")


def paired(t: dict, m: str, ref: str) -> dict:
    """Difference to ``ref`` per day (mean over the seeds), with a 95 % interval over the days."""
    a, b = tp.day_means({m: {k: x for k, x in t[m].items() if k in t[ref]}}, m), tp.day_means({ref: {k: x for k, x in t[ref].items() if k in t[m]}}, ref)
    d = [a[k] - b[k] for k in sorted(a)]
    n = len(d)
    half = 1.96 * st.stdev(d) / math.sqrt(n) if n > 1 else 0.0
    return {"mean": st.fmean(d), "low": st.fmean(d) - half, "high": st.fmean(d) + half, "wins": sum(x < 0 for x in d), "n": n, "d": d}


def p_value(d: list[float]) -> float:
    from scipy.stats import wilcoxon
    return float(wilcoxon(d).pvalue) if any(d) else 1.0


def heavy_days(rows: list[dict]) -> set:
    """Days where a start plan breaks the 16 h day: its huge penalty would hide everything else."""
    from experiments.tuning_page import HEAVY
    return {r["instance"] for r in rows if float(r["start_cost"]) > HEAVY * float(r["objective"])}


def calm(rows: list[dict]) -> list[dict]:
    h = heavy_days(rows)
    return [r for r in rows if r["instance"] not in h]


def spread(t: dict, m: str) -> float:
    by: dict = {}
    for (day, _), x in t[m].items():
        by.setdefault(day, []).append(x)
    return st.fmean((max(v) - min(v)) / min(v) * 100 for v in by.values())


def summary(rows: list[dict], ref: str | None) -> list[dict]:
    t = tp.table(rows)
    out = []
    for m in sorted(t, key=lambda x: tp.mean(t, x)):
        mine = [r for r in rows if r["method"] == m]
        r = {"setting": label(m) if alias(m) in VARIANTS else m, "name": m, "runs": len(mine), "mean_cost": st.fmean(float(x["real_cost"]) for x in mine),
             "mean_objective": tp.mean(t, m), "median_objective": st.median(t[m].values()),
             "best": min(t[m].values()), "worst": max(t[m].values()),
             "improvement_over_start": st.fmean(float(x["start_cost"]) - float(x["objective"]) for x in calm(mine) or mine),
             "swarm_share": tp.swarm_share(calm(rows), m), "swarm_share_raw": tp.swarm_share(rows, m), "seed_spread_pct": spread(t, m),
             "feasible_pct": 100 * st.fmean(int(x["feasible"]) for x in mine), "runtime_s": st.median(float(x["runtime_s"]) for x in mine)}
        if ref in t and m != ref:
            p = paired(t, m, ref)
            r.update(vs_today=p["mean"], low=p["low"], high=p["high"], days_won=p["wins"], days=p["n"])
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def save(fig, folder: Path, name: str) -> Path:
    p = folder / name
    fig.tight_layout()
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    return p


def chart_forest(folder, name, t, ref, title):
    ms = sorted((m for m in t if m != ref), key=lambda m: paired(t, m, ref)["mean"])
    if not ms:
        return None
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(ms) + 1.6))
    for i, m in enumerate(reversed(ms)):
        p = paired(t, m, ref)
        col = BLUE if p["high"] < 0 else ORANGE if p["low"] > 0 else SOFT
        ax.plot([p["low"], p["high"]], [i, i], color=col, lw=2)
        ax.plot(p["mean"], i, "o", color=col, ms=8, mec="white", mew=1.5)
        ax.annotate(f"{p['mean']:+.1f} €   {p['wins']}/{p['n']} days won", (1.01, i), xycoords=("axes fraction", "data"), va="center", fontsize=9, color=SOFT)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(ms)), [label(m) for m in reversed(ms)])
    ax.set_xlabel("difference to Basic PSO in € per day (left = cheaper), with 95 % interval")
    ax.set_title(title, loc="left", fontsize=11)
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(right=0.75)
    return save(fig, folder, name)


def chart_knobs(folder, name, t, best):
    base = setting_name(best)
    if base not in t:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.2), sharey=True)
    for ax, (knob, vals) in zip(axes, {"c": (1.5, 2.0, 3.0), "inertia": (0.1, 0.2, 0.4), "swarm": (20, 40, 80)}.items()):
        xs, ys, lo, hi = [], [], [], []
        for v in vals:
            m = setting_name(best, **{knob: v})
            if m in t:
                p = paired(t, m, TODAY) if m != TODAY else {"mean": 0, "low": 0, "high": 0}
                xs.append(f"{v:g}"); ys.append(p["mean"]); lo.append(p["mean"] - p["low"]); hi.append(p["high"] - p["mean"])
        ax.errorbar(xs, ys, yerr=[lo, hi], color=BLUE, marker="o", ms=8, mec="white", mew=1.5, lw=2, elinewidth=1.2)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:+.1f}", (x, y), textcoords="offset points", xytext=(9, 7 if y >= 0 else -14), fontsize=9, color=SOFT)
        ax.axhline(0, color=INK, lw=1)
        ax.margins(x=0.25)
        ax.set_title(KNOB_TEXT[knob][0], loc="left", fontsize=10)
    axes[0].set_ylabel("€ per day against Basic PSO")
    return save(fig, folder, name)


def chart_days(folder, name, t, m, ref, title):
    d = sorted(paired(t, m, ref)["d"])
    fig, ax = plt.subplots(figsize=(8.6, 3))
    ax.bar(range(len(d)), d, width=0.8, color=[BLUE if x < 0 else ORANGE for x in d])
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks([])
    ax.set_xlabel(f"{len(d)} days, sorted   (blue: cheaper on {sum(x < 0 for x in d)} days, orange: more expensive on {sum(x > 0 for x in d)})")
    ax.set_ylabel("€ per day")
    ax.set_title(title, loc="left", fontsize=11)
    return save(fig, folder, name)


def chart_curve(folder, name, comp, methods, title, names=None):
    p = COMP / comp / "curves.json"
    if not p.exists():
        return None
    curves = json.loads(p.read_text(encoding="utf-8"))
    skip = heavy_days(rows_of(comp))
    xs = list(range(0, 20001, 500))
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    for m, col in zip(methods, (BLUE, ORANGE)):
        mine = [v for k, v in curves.items() if k.startswith(m + "|") and k.endswith("|0") and k.split("|")[1] not in skip]
        if not mine:
            continue
        ys = []
        for x in xs:
            pts = []
            for v in mine:
                best = v[0][1]
                for e, b in v:
                    if e > x:
                        break
                    best = b
                pts.append(best)
            ys.append(st.fmean(pts))
        ax.plot(xs, ys, color=col, lw=2, label=(names or {}).get(m) or label(m))
    ax.set_xlabel("plans scored")
    ax.set_ylabel("mean cost of the best plan, €")
    ax.legend(frameon=False)
    ax.set_title(title, loc="left", fontsize=11)
    return save(fig, folder, name)


def chart_start(folder, name, rows, m):
    mine = [r for r in rows if r["method"] == m]
    days: dict = {}
    for r in mine:
        days.setdefault(r["instance"], []).append((float(r["start_cost"]), float(r["objective"])))
    pts = sorted((st.fmean(a for a, _ in v), st.fmean(b for _, b in v)) for v in days.values())
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    for i, (a, b) in enumerate(pts):
        ax.plot([i, i], [a, b], color=GREY, lw=1.2, zorder=1)
    ax.scatter(range(len(pts)), [a for a, _ in pts], s=18, color=ORANGE, label="best start plan", zorder=2)
    ax.scatter(range(len(pts)), [b for _, b in pts], s=18, color=BLUE, label="after the swarm", zorder=2)
    ax.set_xticks([])
    ax.set_xlabel(f"{len(pts)} test days, sorted by the start plan (mean of 5 seeds)")
    ax.set_ylabel("€ per day")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_title("What the optimiser saves on every test day", loc="left", fontsize=11)
    return save(fig, folder, name)


def chart_hist(folder, name, values, xlabel, title):
    fig, ax = plt.subplots(figsize=(8.6, 2.8))
    ax.hist(values, bins=20, color=BLUE, rwidth=0.92)
    ax.axvline(st.fmean(values), color=INK, lw=1.2)
    ax.annotate(f"mean {st.fmean(values):.1f}", (st.fmean(values), ax.get_ylim()[1]), xytext=(5, -4), textcoords="offset points", va="top", fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.set_title(title, loc="left", fontsize=11)
    return save(fig, folder, name)


def chart_freeze(folder, name, on, off, m):
    a = tp.day_means(tp.table(on), m)
    b = tp.day_means(tp.table(off), m)
    ds = sorted(b, key=lambda k: b[k] - a[k])
    fig, ax = plt.subplots(figsize=(8.6, 0.28 * len(ds) + 1.5))
    for i, k in enumerate(ds):
        ax.plot([a[k], b[k]], [i, i], color=GREY, lw=1.5, zorder=1)
    ax.scatter([a[k] for k in ds], range(len(ds)), s=34, color=BLUE, label="learning on", zorder=2)
    ax.scatter([b[k] for k in ds], range(len(ds)), s=34, color=ORANGE, marker="s", label="learning off", zorder=2)
    ax.set_yticks(range(len(ds)), ds, fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("€ per day (mean of 5 seeds)")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    ax.set_title("Does the swarm do the work?", loc="left", fontsize=11)
    return save(fig, folder, name)


def chart_sources(folder, name, rows, m):
    mine = [r for r in rows if r["method"] == m]
    sw = st.fmean(float(r["credit_swarm"] or 0) for r in mine)
    po = st.fmean(float(r["credit_final_polish"] or 0) for r in mine)
    fig, ax = plt.subplots(figsize=(8.6, 1.7))
    for i, (n, x) in enumerate((("final polish", po), ("swarm step (with 2-opt while scoring)", sw))):
        ax.barh(i, x, color=BLUE, height=0.55)
        ax.annotate(f"{x:.1f} €", (x, i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks([0, 1], ["final polish", "swarm step (with 2-opt while scoring)"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(sw, po) * 1.15 or 1)
    ax.set_xlabel("mean improvement per run, €")
    ax.set_title("Where the improvement comes from", loc="left", fontsize=11)
    return save(fig, folder, name)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
CSS = ("body{font:16px/1.55 system-ui,sans-serif;color:#1f2933;max-width:1000px;margin:32px auto;padding:0 20px}"
       "h1{font-size:30px;line-height:1.2}h2{font-size:21px;margin-top:40px}table{border-collapse:collapse;width:100%;font-size:14px;margin:12px 0}"
       "th,td{padding:6px 9px;text-align:right;border-bottom:1px solid #d9dee2;font-variant-numeric:tabular-nums}th:first-child,td:first-child{text-align:left}"
       "th{color:#5b6670;font-weight:500}img{max-width:100%}.box{background:#eef3f8;padding:12px 18px}tr.hit td{font-weight:700;background:#eef3f8}.wrap{overflow-x:auto}")


def img(p: Path | None) -> str:
    if p is None:
        return ""
    return f'<img alt="{html.escape(p.stem)}" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}">'


def tab(head, body, hit=None) -> str:
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in head)
    b = "".join(f"<tr{' class=hit' if hit and r[0] == hit else ''}>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in r) + "</tr>" for r in body)
    return f'<div class="wrap"><table><tr>{h}</tr>{b}</table></div>'


def page(title: str, body: list[str]) -> str:
    return f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><style>{CSS}</style><h1>{html.escape(title)}</h1>{"".join(body)}</html>'


def write_csv(p: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def stage_table(s: list[dict], hit=None) -> str:
    return tab(["Setting", "Runs", "Mean €", "vs Basic PSO €", "95 % interval", "Days won", "Swarm share", "Seed spread", "Seconds"],
               [[r["setting"], r["runs"], f"{r['mean_objective']:,.1f}", f"{r['vs_today']:+.1f}" if "vs_today" in r else "-",
                 f"{r['low']:+.1f} to {r['high']:+.1f}" if "low" in r else "-", f"{r['days_won']}/{r['days']}" if "days" in r else "-",
                 f"{100 * r['swarm_share']:.0f} %", f"{r['seed_spread_pct']:.1f} %", f"{r['runtime_s']:.0f}"] for r in s], hit)


def tuning(dec: dict) -> None:
    TUNING.mkdir(parents=True, exist_ok=True)
    charts = TUNING / "charts"
    charts.mkdir(exist_ok=True)
    all_rows, all_sum, secs = [], [], []
    ref_of = {"tune_trip_r1": "B_c2m1s40"}
    for comp, title, sub in STAGES:
        rows = [r for r in rows_of(comp) if alias(r["method"]) in VARIANTS]
        if not rows:
            secs.append(f"<h2>{title}</h2><p>Not finished yet.</p>")
            continue
        ref = ref_of.get(comp, TODAY)
        s = summary(rows, ref)
        all_rows += [{"stage": title, **r} for r in rows]
        all_sum += [{"stage": title, **r} for r in s]
        t = tp.table(rows)
        out = [f"<h2>{title}: {len(t)} settings, {len(rows)} runs</h2><p>{sub}. Costs are the mean objective (real cost + penalty) per day.</p>", stage_table(s, "Basic PSO")]
        if ref in t:
            out.append(img(chart_forest(charts, f"{comp}_differences.png", t, ref, f"{title}: every setting against Basic PSO")))
        if comp == "tune100_stage1" and dec.get("best_mode"):
            out.append(f"<h3>The effect of each value (mode \"{dec['best_mode']}\")</h3>")
            out.append(img(chart_knobs(charts, "effect_of_each_value.png", t, dec["best_mode"])))
        if comp == "tune100_stage3" and dec.get("decision"):
            c = dec["decision"]["candidate"]
            out.append(img(chart_days(charts, "stage3_day_by_day.png", t, c, TODAY, f"{label(c)} minus Basic PSO, day by day")))
            out.append(img(chart_curve(charts, "stage3_convergence.png", comp, [c, TODAY], "How the cost falls during a run (mean of all runs, without the heavy days)")))
            out.append(f"<p>Heavy days (a start plan breaks the 16 h day): {', '.join(sorted(heavy_days(rows)))}. They count in every cost comparison, but not in this chart and not in the swarm shares of the tables.</p>")
        secs.append("".join(out))

    d = dec.get("decision")
    if d:
        k = parts(d["tuned"])
        s3 = calm(rows_of("tune100_stage3"))
        share = f"{100 * tp.swarm_share(s3, d['candidate']):.1f} % (raw sum with the heavy days: {100 * d['swarm_share']:.1f} %)" if s3 else f"{100 * d['swarm_share']:.0f} %"
        verdict = (f"<div class=box><b>{'The new setting is adopted' if d['adopted'] else 'Basic PSO stays the tuned version'}.</b> "
                   f"The best candidate was <b>{html.escape(label(d['candidate']))}</b>: {d['mean_difference']:+.1f} € per day against Basic PSO on {d['days']} days "
                   f"(cheaper on {d['days_won']}), p = {d['p']:.2g}, swarm share {share}. Rule: cheaper, p below 0.05, swarm share at least 85 %.</div>")
    else:
        k = parts(TODAY)
        verdict = "<div class=box><b>No decision yet.</b> The tuning is still running; the tables below show what is finished.</div>"

    base = parts(TODAY)
    tried = {"relink": "segment, trip, trips, snap, mixed", "c": "1.5, 2, 3", "inertia": "0.1, 0.2, 0.4", "swarm": "20, 40, 80"}
    weights = tab(["Value", "What it controls", "Tried", "Before", "Tuned"],
                  [[KNOB_TEXT[q][0], KNOB_TEXT[q][1], tried[q], base[q] if q == "relink" else f"{base[q]:g}", k[q] if q == "relink" else f"{k[q]:g}"] for q in KNOB_TEXT])
    modes = tab(["Mode", "A particle copies"], [[m, x] for m, x in MODE_TEXT.items()])
    best = sorted((r for r in all_sum if "vs_today" in r), key=lambda r: r["vs_today"])
    good = tab(["Setting", "Stage", "vs Basic PSO €", "95 % interval", "Days won"],
               [[r["setting"], r["stage"], f"{r['vs_today']:+.1f}", f"{r['low']:+.1f} to {r['high']:+.1f}", f"{r['days_won']}/{r['days']}"] for r in best[:8]])
    bad = tab(["Setting", "Stage", "vs Basic PSO €", "95 % interval", "Days won"],
              [[r["setting"], r["stage"], f"{r['vs_today']:+.1f}", f"{r['low']:+.1f} to {r['high']:+.1f}", f"{r['days_won']}/{r['days']}"] for r in best[-8:][::-1]])
    body = [verdict, "<p><b>Basic PSO</b> is our Discrete PSO before this tuning. <b>Tuned PSO</b> is the same algorithm with the best settings found here (shown once a setting is adopted). "
            "Round 1, 2, 3 and the final round are called round 1, stage 1, stage 2 and stage 3 in the logs.</p>", "<h2>The values that were tuned</h2>", weights, modes,
            "<p><b>Not tuned:</b> 20,000 scored plans per run, one move per random change, final polish of 150 moves, penalties, decoder, and the fixed rules (250 customers, 5 vans, 16 h day, 2x overtime).</p>",
            "<h2>How the values were tuned</h2><ol><li>Round 1 compares the ways of copying.</li><li>Round 2 changes one value at a time and tests 14 settings on 8 days.</li>"
            "<li>Round 3 tests the best five on 12 new days.</li><li>The final round tests the best two on 80 new days against Basic PSO.</li><li>The decision rule was written down before the results.</li></ol>"
            "<p>Every setting runs the same days with the same five seeds, so differences are paired. An interval that does not contain 0 is unlikely to be luck; "
            "with many settings tested, the early stages still pick some lucky ones, which is why the decision uses new days.</p>",
            "<h2>Good values</h2>", good, "<h2>Weak values</h2>", bad, *secs,
            "<h2>Files</h2><p>charts/ (PNG), runs.csv (every run), summary.csv, decisions.json, pipeline.log, stage logs, rules.md (the rules and every change of them).</p>"]
    (TUNING / "report.html").write_text(page("Tuning result: Discrete PSO", body), encoding="utf-8")
    write_csv(TUNING / "runs.csv", all_rows)
    write_csv(TUNING / "summary.csv", all_sum)
    shutil.copyfile(RULES, TUNING / "rules.md")
    for log in ("tune_trip_round1.log", "tune_pipeline.log"):
        if (COMP / log).exists():
            shutil.copyfile(COMP / log, TUNING / log)


def testing(dec: dict) -> None:
    rows = rows_of("test100")
    if not rows:
        return
    TESTING.mkdir(parents=True, exist_ok=True)
    charts = TESTING / "charts"
    charts.mkdir(exist_ok=True)
    tuned = (dec.get("decision") or {}).get("tuned", TODAY)
    off = [r for r in rows_of("test100", freeze=True) if r["method"] == tuned]
    t = tp.table(rows)
    s = summary(rows, TODAY)
    mine = [r for r in rows if r["method"] == tuned]
    heavy = heavy_days(rows)
    light = [r for r in mine if r["instance"] not in heavy] or mine
    gain = [float(r["start_cost"]) - float(r["objective"]) for r in light]
    me = next(r for r in s if r["name"] == tuned)
    ndays = len({r["instance"] for r in mine})
    body = [f"<div class=box><b>{html.escape(label(tuned))}</b> on {ndays} days that were never used before, {len(mine)} runs with seeds 1-5: mean cost <b>{me['mean_cost']:,.2f} €</b>, "
            f"{me['feasible_pct']:.1f} % of the plans keep all hard rules, {st.fmean(gain):.1f} € cheaper than the best start plan ({100 * st.fmean(gain) / st.fmean(float(r['start_cost']) for r in light):.1f} %).</div>",
            f"<p>Heavy days (a start plan breaks the 16 h day, so its penalty is thousands of €): {', '.join(sorted(heavy)) or 'none'}. They count in every cost comparison, but not in the start costs, the improvement, the shares and the convergence chart.</p>",
            "<h2>Result</h2>", stage_table(s), img(chart_start(charts, "start_and_result.png", light, tuned)),
            img(chart_hist(charts, "improvement.png", gain, "€ saved against the best start plan of the run", "Improvement per run"))]
    if tuned != TODAY and TODAY in t:
        p = paired(t, tuned, TODAY)
        body += [f"<h2>Against Basic PSO</h2><p>{p['mean']:+.1f} € per day (95 % interval {p['low']:+.1f} to {p['high']:+.1f}), cheaper on {p['wins']} of {p['n']} days, Wilcoxon p = {p_value(p['d']):.2g}.</p>",
                 img(chart_days(charts, "day_by_day.png", t, tuned, TODAY, "Tuned PSO minus Basic PSO, day by day"))]
    else:
        body.append("<h2>Against Basic PSO</h2><p>The tuning did not change the default, so there is no second version to compare.</p>")
    body += ["<h2>Where the improvement comes from</h2>", img(chart_sources(charts, "sources.png", light, tuned)),
             "<p>The swarm step includes the 2-opt inside each trip that is part of scoring a plan. Switching the learning off is the cleaner test:</p>"]
    if off:
        on = [r for r in mine if r["instance"] in {x["instance"] for x in off}]
        a, b = tp.table(on)[tuned], tp.table(off)[tuned]
        diff = [b[k] - a[k] for k in b if k in a]
        body += [f"<p>Learning off: <b>{st.fmean(diff):+.1f} €</b> per run, worse in {sum(x > 0 for x in diff)} of {len(diff)} runs.</p>", img(chart_freeze(charts, "learning_on_off.png", on, off, tuned))]
    else:
        body.append("<p>The runs with learning off are not finished yet.</p>")
    per_seed: dict = {}
    for (_, seed), x in t[tuned].items():
        per_seed.setdefault(seed, []).append(x)
    body += ["<h2>Seeds</h2>", tab(["Seed", "Mean €", "Best €", "Worst €"], [[k, f"{st.fmean(v):,.1f}", f"{min(v):,.1f}", f"{max(v):,.1f}"] for k, v in sorted(per_seed.items())]),
             f"<p>On one day the best and the worst of the five seeds differ by {spread(t, tuned):.1f} % on average. Best of five seeds: {st.fmean(min(x for (d2, _), x in t[tuned].items() if d2 == d) for d in {k[0] for k in t[tuned]}):,.1f} € per day.</p>",
             img(chart_curve(charts, "convergence.png", "test100", list(dict.fromkeys([tuned, TODAY])), "How the cost falls during a run (mean of all runs, without the heavy days)")),
             "<h2>How to read this</h2><p>The test days have the same 250 addresses as the tuning days but other orders, so the result holds for this customer set. The memetic method was left out of this test. "
             "There is no known optimum for these days, so the numbers show improvement, not distance to the best possible plan.</p>"]
    (TESTING / "report.html").write_text(page("Testing result: 100 unused days", body), encoding="utf-8")
    write_csv(TESTING / "runs.csv", rows + off)
    write_csv(TESTING / "summary.csv", s)
    (TESTING / "decisions.json").write_text(json.dumps(dec, indent=1), encoding="utf-8")


def main() -> None:
    p = TUNING / "decisions.json"
    dec = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    NAMES.clear()
    NAMES.update(pso_names(dec))
    tuning(dec)
    testing(dec)
    from experiments import tuning_page
    tuning_page.build(COMP, TUNING)
    print(f"wrote {TUNING}" + (f" and {TESTING}" if TESTING.exists() else ""))


if __name__ == "__main__":
    main()
