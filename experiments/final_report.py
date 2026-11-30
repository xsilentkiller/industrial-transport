"""The final report: one home page and the three reports in one design.

    python -m experiments.final_report        # -> output/final_report/ and live-simulator/public/reports/

    index.html            what was done, the results, links to the reports
    problem.html          constraints, data generation, schemas, formulas, research
    final_test.html       100 unused days
    tuning.html           how the settings were found
    tuning_details.html   copy of the interactive tuning page (every run)
    paper.pdf             copy of the short paper (experiments/paper.py), if there is one
    day.html              one planned day (the plan in output/best_solution.json)
    route_map.html        copy of the street map of that day
    data/                 copies of the CSV files

Only reads saved results: no solver runs, and the original reports stay as they
are.  Run it again after ``python main.py`` to refresh the day page.  Every page
also opens on its own (only the street map needs the internet).
"""

from __future__ import annotations

import csv
import html
import json
import math
import shutil
import statistics as st
from pathlib import Path

from experiments import final_charts as fc
from experiments import final_problem as fp
from experiments import tuning_page as tp
from experiments.b_variants import TODAY

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "final_report"
SIMULATOR = ROOT / "live-simulator" / "public" / "reports"
PAPER = ROOT / "output" / "paper" / "paper.pdf"
TITLE = "Furniture Delivery with a Particle Swarm"
PAGES = [("index.html", "Home"), ("problem.html", "Problem and method"), ("final_test.html", "Final test"), ("tuning.html", "Tuning"), ("day.html", "One day")]
TUNED, BASIC = ("Tuned PSO", fc.TUNED), ("Basic PSO", fc.BASIC)

CSS = """
:root{--bg:#f3f6f6;--card:#fcfdfd;--ink:#24343f;--soft:#5a6b76;--line:#dbe3e6;--wash:#e6eef0;--accent:#a8481a;--mark:#d9622b}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:64px;color-scheme:light}
body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 "Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif}
.in{max-width:1080px;margin:0 auto;padding:0 20px}
nav{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line)}
nav .in{display:flex;gap:6px;overflow-x:auto}
nav a{padding:13px 14px 10px;color:var(--soft);text-decoration:none;white-space:nowrap;border-bottom:3px solid transparent}
nav a:hover{color:var(--ink)}nav a[aria-current]{color:var(--ink);font-weight:600;border-color:var(--mark)}
header{background:var(--wash);padding:38px 0 34px;border-bottom:1px solid var(--line)}
h1{font-size:clamp(28px,4.5vw,42px);line-height:1.15;margin:0;text-wrap:balance}
h2{font-size:27px;line-height:1.2;margin:46px 0 14px}h3{font-size:20px;line-height:1.25;margin:0 0 4px}
p,ul,ol{max-width:72ch;margin:0 0 12px}li{margin-bottom:5px}.lead{font-size:20px;margin-top:12px;max-width:66ch}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:20px;margin:26px 0 0}
.figs div span,.figs div small{display:block;color:var(--soft);font-size:14.5px;line-height:1.35}
.figs div b{display:block;font-size:31px;line-height:1.2;font-variant-numeric:tabular-nums}
.sum,.fig,.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:22px 24px;margin:0 0 20px}
.sum ul,.sum li,.fig li,.fig>p,.fig>.read,.card p{max-width:none}.sum{border-left:5px solid var(--mark)}.sum ul{margin:0;padding-left:20px}.sum h2{margin:0 0 10px;font-size:22px}
.read{color:var(--soft);font-size:15.5px;margin-bottom:14px}
.end{background:var(--wash);border-radius:8px;padding:12px 16px;margin:16px 0 0;max-width:none}
.end b:first-child{color:var(--accent)}
.plot{overflow-x:auto}.plot svg{display:block;width:100%;min-width:620px;height:auto}svg text{font-family:inherit}
.card{display:grid;gap:14px}.card p{margin:0}.go{justify-self:start;background:var(--ink);color:#fff;text-decoration:none;border-radius:8px;padding:10px 18px;font-weight:600}
.go:hover{background:#3a4f5d}a{color:#1f5f99}:focus-visible{outline:3px solid #2a78d6;outline-offset:2px}
.steps{counter-reset:s;list-style:none;padding:0;display:grid;gap:14px;max-width:none;grid-template-columns:repeat(auto-fit,minmax(230px,1fr))}
.steps li{counter-increment:s;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:0}
.steps li::before{content:counter(s);display:block;font-weight:700;font-size:22px;color:var(--accent)}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:15px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
th{color:var(--soft);font-weight:600}th:first-child,td:first-child,td.l,th.l{text-align:left}td.w{white-space:normal;min-width:220px;text-align:left}
details>summary{cursor:pointer;font-weight:600;padding:4px 0}details[open]>summary{margin-bottom:12px}
footer{color:var(--soft);font-size:14.5px;padding:34px 0 46px}
@media print{nav{display:none}.fig,.card,.sum{break-inside:avoid}body{background:#fff}}
"""


# ---------------------------------------------------------------------------
# Page parts
# ---------------------------------------------------------------------------
def nav(current: str) -> str:
    links = "".join(f'<a href="{f}"{" aria-current=page" if f == current else ""}>{n}</a>' for f, n in PAGES)
    links += '<a href="paper.pdf">Paper</a>' if PAPER.exists() else ""
    return f'<nav aria-label="Reports"><div class="in">{links}</div></nav>'


def page(file: str, title: str, lead: str, figs: list[tuple[str, str, str]], body: list[str]) -> str:
    cells = "".join(f"<div><span>{a}</span><b>{b}</b><small>{c}</small></div>" for a, b, c in figs)
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>{nav(file)}"
            f'<header><div class="in"><h1>{html.escape(title)}</h1><p class="lead">{lead}</p><div class="figs">{cells}</div></div></header>'
            f'<main class="in">{"".join(body)}</main><footer><div class="in">'
            f"{' and '.join(fp.TEAM)}, "
            f'<a href="{fp.GIT}">code on GitHub</a>.</div>'
            "</footer></body></html>")


def summary(points: list[str]) -> str:
    return '<section class="sum" style="margin-top:34px"><h2>In short</h2><ul>' + "".join(f"<li>{p}</li>" for p in points) + "</ul></section>"


def fig(title: str, chart: str, read: str, conclusion: str) -> str:
    return (f'<section class="fig"><h3>{title}</h3><p class="read">{read}</p><div class="plot">{chart}</div>'
            f'<p class="end"><b>Conclusion:</b> {conclusion}</p></section>')


def table(head: list[str], rows: list[list], left: int = 1) -> str:
    cls = lambda i: ' class="l"' if i < left else ""  # noqa: E731
    return ('<div class="scroll"><table><thead><tr>' + "".join(f"<th{cls(i)}>{h}</th>" for i, h in enumerate(head)) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td{cls(i)}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows) + "</tbody></table></div>")


def small_p(p: float) -> str:
    return f"p = {p:.2g}" if p >= 0.001 else f"p = {p:.1e}"


def eur(v: float, digits: int = 1) -> str:
    return f"{v:,.{digits}f} €"


# ---------------------------------------------------------------------------
# Tuned against Basic PSO: the same numbers and charts for tuning and test
# ---------------------------------------------------------------------------
def versus(folder: Path, tuned: str) -> dict:
    """Everything the shared charts need, from one folder of ``comparison/``."""
    from scipy.stats import wilcoxon

    rows = [r for r in tp.read(folder) if not r["error"] and r["method"] in (tuned, TODAY)]
    cost: dict = {tuned: {}, TODAY: {}}
    for r in rows:
        cost[r["method"]][r["instance"], r["seed"]] = tp.num(r, "objective")
    common = cost[tuned].keys() & cost[TODAY].keys()
    days = sorted({d for d, _ in common})
    mean = {m: {d: st.fmean(cost[m][k] for k in common if k[0] == d) for d in days} for m in cost}
    diff = [mean[tuned][d] - mean[TODAY][d] for d in days]
    heavy = {r["instance"] for r in rows if tp.num(r, "start_cost") > tp.HEAVY * tp.num(r, "objective")}
    calm = {m: [r for r in rows if r["method"] == m and r["instance"] not in heavy] for m in cost}
    avg = lambda m, k: st.fmean(tp.num(r, k) for r in calm[m])  # noqa: E731
    per: dict = {}
    for (d, _), x in cost[tuned].items():
        per.setdefault(d, []).append(x)
    return {"days": days, "runs": len(rows), "mean": mean, "diff": diff, "ci": tp.interval(diff), "p": float(wilcoxon(diff).pvalue), "heavy": sorted(heavy),
            "tuned": st.fmean(cost[tuned].values()), "basic": st.fmean(cost[TODAY].values()),
            "penalty": st.fmean(tp.num(r, "penalty") for r in rows if r["method"] == tuned), "infeasible": sum(r["feasible"] != "1" for r in rows),
            "parts": {m: (avg(m, "credit_swarm"), avg(m, "credit_final_polish"), tp.share(calm[m])) for m in cost},
            "start": {d: st.fmean(tp.num(r, "start_cost") for r in calm[tuned] if r["instance"] == d) for d in days if d not in heavy},
            "gain": [tp.num(r, "start_cost") - tp.num(r, "objective") for r in calm[tuned]],
            "curves": tp.curves(folder, rows, set(days) - heavy),
            "seeds": {s: tuple(st.fmean(x for (_, q), x in cost[m].items() if q == s) for m in (TODAY, tuned)) for s in sorted({s for _, s in common})},
            "spread": st.fmean((max(v) - min(v)) / min(v) * 100 for v in per.values()), "best5": st.fmean(min(v) for v in per.values()), "cost": cost}


def chart_days(v: dict, tuned: str) -> str:
    return fc.day_bars([(d, x, f"{d}: Tuned {v['mean'][tuned][d]:,.1f} €, Basic {v['mean'][TODAY][d]:,.1f} €, {fc.signed(x)} €") for d, x in zip(v["days"], v["diff"])])


def shared_figures(v: dict, tuned: str) -> list[str]:
    """The same charts, in the same order, for the tuning and for the final test."""
    ci, n = v["ci"], len(v["days"])
    swarm_t, polish_t, share_t = v["parts"][tuned]
    swarm_b, polish_b, share_b = v["parts"][TODAY]
    ahead = sum(t < b for b, t in v["seeds"].values())
    out = [fig("Day by day: Tuned PSO against Basic PSO", chart_days(v, tuned),
               "One bar per delivery day (average of five runs), sorted. Below the line Tuned PSO is cheaper. Point at a bar for its numbers.",
               f"Tuned PSO is cheaper on <b>{ci['wins']} of {n} days</b>, on average by <b>{eur(-ci['mean'])} ({-100 * ci['mean'] / v['basic']:.1f} %)</b>. The true saving is likely "
               f"between {eur(-ci['high'])} and {eur(-ci['low'])}. {'Such a result is very unlikely to be luck' if v['p'] < 0.001 else 'Wilcoxon test'} ({small_p(v['p'])}).")]
    cur = v["curves"]
    if tuned in cur and TODAY in cur:
        xs, a, b = tp.CURVE_X, cur[tuned], cur[TODAY]
        half = next(x for x, y in zip(xs, a) if a[0] - y >= 0.5 * (a[0] - a[-1]))
        behind = [x for x, t, q in zip(xs, a, b) if t > q]
        early = f"Tuned PSO is slower at first and overtakes Basic PSO after about {behind[-1]:,} plans" if behind else "Tuned PSO is ahead all the time"
        out.append(fig("How the cost falls during the search", fc.curves(xs, [(*BASIC, b), (*TUNED, a)], "scored plans"),
                       "Average cost of the best plan found so far. Both versions may score 20,000 plans. The small step at the right end is the final polish.",
                       f"{early}; half of its saving is reached after about {half:,} plans. At the end it is <b>{eur(b[-1] - a[-1])} lower</b>, with the same number of scored plans."))
    items = [(d, v["start"][d], v["mean"][tuned][d]) for d in v["start"]]
    saved = [a - b for _, a, b in items]
    out.append(fig("Before and after: every day", fc.start_end(items),
                   "Grey is the best of the simple start plans, orange the plan after the search (averages of five runs). The line between them is the saving.",
                   f"The search lowers the cost on <b>{sum(x > 0 for x in saved)} of {len(saved)} days</b>, by {eur(min(saved))} to {eur(max(saved))} a day."))
    g = v["gain"]
    out.append(fig("How much one run saves", fc.histogram(g), "How many runs saved how much. A run is one day with one seed (one starting number for the random choices).",
                   f"A run saves <b>{eur(st.fmean(g))}</b> on average. {'Every run' if min(g) > 0 else f'{sum(x > 0 for x in g)} of {len(g)} runs'} ended cheaper than its best start plan; the smallest saving is {eur(min(g))}."))
    rows = [("Basic PSO", [("swarm", swarm_b, fc.BASIC), ("final polish", polish_b, "#cfd8dd")], f"{100 * share_b:.1f} % swarm"),
            ("Tuned PSO", [("swarm ", swarm_t, fc.TUNED), ("final polish ", polish_t, fc.POLISH)], f"{100 * share_t:.1f} % swarm")]
    out.append(fig("Who makes the improvement?", fc.stacked(rows),
                   "Average saving per run in €, split into the swarm step and the short clean-up at the end. Scoring a plan includes a 2-opt inside each trip, which counts in the swarm step.",
                   f"The swarm step makes <b>{100 * share_t:.1f} %</b> of the improvement in Tuned PSO ({100 * share_b:.1f} % in Basic PSO). There is no local search inside the loop."))
    out.append(fig("Does it depend on luck?", fc.pairs([(f"Seed {s}", b, t) for s, (b, t) in v["seeds"].items()], BASIC, TUNED),
                   "Average cost over all days for each of the five seeds.",
                   f"Tuned PSO is cheaper with <b>{ahead} of {len(v['seeds'])} seeds</b>. On one day the worst of five runs is {v['spread']:.1f} % above the best; "
                   f"keeping the best of five gives {eur(v['best5'])} per day."))
    return out


def heavy_note(v: dict) -> str:
    if not v["heavy"]:
        return ""
    days = ", ".join(d.rsplit("_", 1)[-1] for d in v["heavy"])
    return (f'<p class="read">On the days {days} a start plan breaks the 16 h day, so its penalty is thousands of €. These days count in every cost comparison, '
            "but not in the curves, the before-and-after chart, the savings per run and the swarm shares.</p>")


def versus_table(v: dict, tuned: str) -> str:
    rows = []
    for name, m in (("Basic PSO", TODAY), ("Tuned PSO", tuned)):
        x = v["cost"][m].values()
        rows.append([name, len(x), f"{st.fmean(x):,.1f}", f"{st.median(x):,.1f}", f"{min(x):,.1f}", f"{max(x):,.1f}", f"{100 * v['parts'][m][2]:.1f} %"])
    return ("<h2>All numbers</h2>" + '<section class="fig">' + table(["", "Runs", "Average €", "Median €", "Best run €", "Worst run €", "Swarm share"], rows)
            + f'<p class="read" style="margin-top:12px">Cost = real money plus the small penalties of the soft rules ({eur(v["penalty"], 2)} on average for Tuned PSO). '
            f"The interval is a 95 % Student t interval over the days, the p value a Wilcoxon signed-rank test over the days.</p></section>")


# ---------------------------------------------------------------------------
# The three reports
# ---------------------------------------------------------------------------
def final_test(v: dict, tuned: str, off: dict, judged: dict) -> str:
    ci = v["ci"]
    on = v["cost"][tuned]
    days = sorted({d for d, _ in off})
    gap = [off[k] - on[k] for k in off]
    learn = [(d.rsplit("_", 1)[-1], st.fmean(on[k] for k in off if k[0] == d), st.fmean(off[k] for k in off if k[0] == d)) for d in days]
    worse = sum(x > 0 for x in gap)
    start, end = st.fmean(v["start"].values()), st.fmean(v["mean"][tuned][d] for d in v["start"])
    body = [summary([f"Tuned PSO costs <b>{eur(v['tuned'])}</b> per day, Basic PSO {eur(v['basic'])}: <b>{eur(-ci['mean'])} cheaper</b>, on {ci['wins']} of {ci['n']} days.",
                     f"Compared with the best start plan, the search saves {eur(start - end)} ({100 * (start - end) / start:.1f} %).",
                     f"Without learning, the cost rises by <b>{eur(st.fmean(gap))}</b> per run, in {worse} of {len(gap)} runs: the swarm does the work.",
                     f"{v['runs']:,} runs with learning, {v['infeasible']} broke a hard rule. A separate evaluator, which uses no code of the solver, agrees with {judged['plans'] - judged['failed']:,} of {judged['plans']:,} saved plans.",
                     "Nothing was tuned on these days."]),
            "<h2>The results</h2>", heavy_note(v), *shared_figures(v, tuned),
            fig("Learning switched off", fc.pairs(learn, ("with learning", fc.TUNED), ("without learning", fc.BASIC)),
                f"The first {len(days)} test days, average of five runs. Without learning, the plans still change at random and are still scored, but they cannot copy from their own best plan or from the best plan of the swarm. The number at the right is the extra cost.",
                f"Without learning every one of the {len(days)} days gets more expensive" if all(b > a for _, a, b in learn) else "Most days get more expensive without learning")]
    body[-1] = body[-1].replace("</p></section>", f", on average by <b>{eur(st.fmean(gap))}</b>. This is the clearest sign that the copying helps. Most steps then score an unchanged tour, so it compares with a weak variant and not with another search.</p></section>")
    body += [versus_table(v, tuned), '<section class="fig"><h3>How to read this</h3><p>The test days have the same 250 addresses as the tuning days but other orders, so the result holds for this customer set. '
             'There is no known best plan for these days: the numbers show the improvement, not the distance to the best possible plan.</p>'
             '<p>Raw data: <a href="data/final_test_runs.csv">all runs</a>, <a href="data/final_test_summary.csv">summary</a>.</p></section>']
    return page("final_test.html", "Final test on 100 unused days", f"Do the tuned settings hold on days that nobody had used before? Yes: <b>{ci['wins']} of {ci['n']} days</b> are cheaper.",
                [("Tuned PSO", eur(v["tuned"]), "average cost of a day"), ("Saved per day", eur(-ci["mean"]), f"likely {-ci['high']:.1f} to {-ci['low']:.1f} €"),
                 ("Cheaper on", f"{ci['wins']} of {ci['n']}", "days"), ("Found by the swarm", f"{100 * v['parts'][tuned][2]:.1f} %", f"Basic PSO: {100 * v['parts'][TODAY][2]:.1f} %"),
                 ("Verified plans", f"{judged['plans'] - judged['failed']:,}", f"of {judged['plans']:,}")], body)


def setting_rows(D: dict, s: dict, tuned: str) -> list[tuple]:
    out = []
    for r in s["rows"]:
        if "vs" not in r:
            continue
        i, label = r["vs"], D["settings"][r["name"]]["label"]
        out.append((label, i["mean"], i["low"], i["high"], fc.TUNED if r["name"] == tuned else "#5f7f95", f"{fc.signed(i['mean'])} €"))
    return sorted(out, key=lambda r: r[1])


def tuning(D: dict, v: dict, tuned: str) -> str:
    ci, runs = v["ci"], sum(s["finished_runs"] for s in D["stages"])
    hours = sum(s["cpu_hours"] for s in D["stages"])
    a, b = D["settings"][TODAY], D["settings"][tuned]
    knobs = [["What is copied", "a random piece of a better plan", "1 to 4 whole van trips of a better plan"], ["Swarm size", f"{a['swarm']} plans", f"{b['swarm']} plans"],
             ["Learning strength (c1 = c2)", f"{a['c']:g}", f"{b['c']:g}"], ["Own random changes (inertia)", f"{a['inertia']:g}", f"{b['inertia']:g}"]]
    rounds = []
    for s in D["stages"]:
        rows = setting_rows(D, s, tuned)
        if not rows:
            continue
        first = rows[0]
        cheaper = sum(r[3] < 0 for r in rows)
        text = {"tune_trip_r1": f"The way <b>{first[0]}</b> was the best on these days, but with only {len(s['compared_days'])} days the intervals are wide. The two best ways of copying went on.",
                "tune100_stage1": f"Best setting: <b>{first[0]}</b> ({fc.signed(first[1])} €). {cheaper or 'None'} of {len(rows)} settings {'is' if cheaper < 2 else 'are'} clearly cheaper than Basic PSO (interval left of the line). The best five went on.",
                "tune100_stage2": f"Best setting: <b>{first[0]}</b> ({fc.signed(first[1])} €). {cheaper} of {len(rows)} settings are clearly cheaper. The two best became the finalists.",
                "tune100_stage3": f"<b>{first[0]}</b> wins with {fc.signed(first[1])} € per day" + (f"; {rows[1][0]} is {rows[1][1] - first[1]:.1f} € behind, which is not a clear difference." if len(rows) > 1 else ".")}[s["id"]]
        rounds.append(fig(f"{s['title']}: {s['days']}", fc.forest(rows), f"{s['why']} Average difference to Basic PSO per day with its 95 % interval; {s['finished_runs']:,} runs.", text))
    eff = [(e, s) for s in D["stages"] for e in s.get("effects", []) if s["id"] == "tune100_stage1"]
    knob = {"c": "learning strength", "inertia": "own changes", "swarm": "swarm size"}
    rows = [(f"{tp.MODE_NAMES[e['mode']]}: {knob[e['knob']]} {e['value']:g}", e["mean"], e["low"], e["high"], "#5f7f95", f"{fc.signed(e['mean'])} €") for e, _ in eff]
    clear = [r for r in rows if r[2] > 0 or r[3] < 0]
    best = min(rows, key=lambda r: r[1]) if rows else None
    effects = [fig("What one changed value does", fc.forest(rows), "Round 2: one value changed, everything else as in the same way of copying with learning strength 2, own changes 0.2 and swarm size 40.",
                   f"Single values change little: {len(clear) or 'none'} of {len(rows)} changes {'is' if len(clear) == 1 else 'are'} clear on these 8 days. The biggest help was <b>{best[0]}</b> ({fc.signed(best[1])} €).")] if rows else []
    path = [("Rounds 1 and 2", 12, "16 settings", 16), ("Round 3", 12, "7 settings", 7), ("Final round", 80, "3 settings", 3), ("Winner", 0, "Tuned PSO", 1)]
    funnel = fc.stacked([(n, [("settings" if k > 1 else "winner", float(k), fc.BASIC if k > 1 else fc.TUNED)], f"{t}" + (f" on {d} days" if d else "")) for n, d, t, k in path], "")
    body = [summary([f"Two things changed: a plan now copies <b>whole van trips</b> instead of a random piece, and <b>{b['swarm']} plans</b> search together instead of {a['swarm']}.",
                     f"On 80 days that were not used to pick the finalists, Tuned PSO is <b>{eur(-ci['mean'])} per day cheaper</b> ({-100 * ci['mean'] / v['basic']:.1f} %) and wins {ci['wins']} of {ci['n']} days.",
                     f"17 settings, {runs:,} runs, five seeds on every day, {hours:.0f} hours of computer time. Every setting may score the same 20,000 plans per run.",
                     "The rules were written down before the results. Each round used new days."]),
            "<h2>What changed</h2>", '<section class="fig">' + table(["", "Basic PSO", "Tuned PSO"], knobs, 3) + '<p class="end"><b>Conclusion:</b> The learning strength and the random changes stayed the same. '
            "On the 20 days of rounds 2 and 3 nearly all of the saving came from copying whole trips (10.7 € per day with 40 plans); 80 instead of 40 plans added only 0.5 €, which is not a clear difference.</p></section>",
            "<h2>How the settings were found</h2>",
            fig("A tournament", funnel, "How many settings were in each round. Only the best moved on.", "17 different settings were tested (16 in the first two rounds and one new combination in round 3). Only the final round on 80 new days decided."),
            *rounds, *effects, "<h2>The final round in detail</h2>", heavy_note(v), *shared_figures(v, tuned), versus_table(v, tuned),
            '<section class="fig"><h3>More</h3><p><a href="tuning_details.html">Every setting, round and run (interactive page)</a>. Raw data: <a href="data/tuning_runs.csv">all runs</a>, <a href="data/tuning_summary.csv">summary</a>.</p></section>']
    return page("tuning.html", "How the settings were found", f"After tuning, the swarm plans a day <b>{eur(-ci['mean'])} cheaper</b> than before.",
                [("Saved per day", eur(-ci["mean"]), f"likely {-ci['high']:.1f} to {-ci['low']:.1f} €"), ("Cheaper on", f"{ci['wins']} of {ci['n']}", "new days"),
                 ("Found by the swarm", f"{100 * v['parts'][tuned][2]:.1f} %", f"Basic PSO: {100 * v['parts'][TODAY][2]:.1f} %"), ("Runs", f"{runs:,}", f"{sum(s['failed_runs'] for s in D['stages'])} failed"),
                 ("Computer time", f"{hours:.0f} h", "all runs added up")], body)


def day(data, payload: dict, geometry: dict | None) -> str:
    from src.report import _geometry_by_trip, _trip_records, _vehicle_records

    sol, cfg, p = payload["best_solution"], payload["config"], data.params
    trips = _trip_records(data, sol)
    vans = _vehicle_records(data, sol, trips)
    start_h, last = -p.minutes_after_start("00:00") / 60, sol.get("vehicle_last_delivery_min") or []
    clock = lambda h: f"{int(round(h * 60)) // 60:02d}:{int(round(h * 60)) % 60:02d}"  # noqa: E731
    name = lambda k: f"V{vans[k]['vehicle_id']} {vans[k]['type']}"  # noqa: E731
    litres = lambda r: r["distance_km"] * data.vehicles[r["vehicle_index"]].fuel_l_per_km  # noqa: E731
    fuel = sum(litres(t) for t in trips)
    color = lambda k: fc.VANS[k % len(fc.VANS)]  # noqa: E731
    cost, body = float(sol["objective"]), []

    hist = [(int(r["evaluations"]), float(r["best_score"])) for r in payload.get("history") or [] if math.isfinite(float(r["best_score"]))]
    figs = []
    if len(hist) > 1 and hist[0][1] < tp.HEAVY * cost:
        credits = payload["history"][-1].get("credits") or {}
        s0, saved = hist[0][1], hist[0][1] - cost
        figs.append(fig("How the cost falls during the search", fc.curves([h[0] for h in hist], [(*TUNED, [h[1] for h in hist])], "scored plans"),
                        "Cost of the best plan found so far, from the best start plan to the final plan (one run, not an average).",
                        f"The search lowers the cost from {eur(s0, 2)} to <b>{eur(cost, 2)}</b>, a saving of {eur(saved, 2)} ({100 * saved / s0:.1f} %)."))
        if "swarm" in credits:
            sw, po = float(credits["swarm"]), float(credits.get("final_polish", 0))
            figs.append(fig("Who makes the improvement?", fc.stacked([("This run", [("swarm", sw, fc.TUNED), ("final polish", po, fc.POLISH)], f"{100 * sw / ((sw + po) or 1):.1f} % swarm")]),
                            "The saving of this run in €, split into the swarm step and the short clean-up at the end.",
                            f"The swarm made {eur(sw, 2)}, the final polish {eur(po, 2)}. One run is one sample; the average over the 100 days of the final test is the number to quote."))

    rows = []
    for k, v in enumerate(vans):
        mine = [t for t in trips if t["vehicle_index"] == k]
        rows.append({"name": name(k), "color": color(k), "last": start_h + last[k] / 60 if k < len(last) and mine else None, "overtime": v["overtime_h"],
                     "trips": [(f"T{t['trip']} · {t['customers']} cust.", t["time_h"], f"Trip {t['trip']}: {t['customers']} customers, {t['distance_km']:.1f} km, {t['time_h']:.1f} h") for t in mine]})
    shift_end = start_h + p.shift_minutes / 60
    day_end = None if p.day_end_min is None else start_h + p.day_end_min / 60
    ot = payload.get("overtime_summary") or {}
    late = max(v["time_h"] for v in vans)
    figs.append(fig("The working day of every van", fc.timeline(rows, start_h, shift_end, day_end, clock),
                    f"Each bar is one trip with its customers. Hatched = after the {p.shift_hours:g}-hour shift, paid {p.overtime_multiplier:g}x. The triangle is the last delivery.",
                    f"Every van is back in time; the longest day is {late:.2f} h. " if day_end is None or start_h + late <= day_end + 1e-6 else "A van is back too late. "))
    figs[-1] = figs[-1].replace("</p></section>", (f"The overtime is {sum(v['overtime_h'] for v in vans):.1f} h, of which {float(ot.get('unavoidable_overtime_h', 0)):.1f} h cannot be avoided: "
                                                   "this plan has more work than the normal shifts can hold." if ot else "") + "</p></section>")
    parts = {"Wages": "wage_base_cost", "Overtime premium": "overtime_cost", "Fuel": "fuel_cost", "Maintenance": "maintenance_cost"}
    total = {n: sum(v[k] for v in vans) for n, k in parts.items()}
    grand = sum(total.values())
    figs.append(fig("What the day costs", fc.stacked([("All vans", [(n, total[n], fc.COSTS[n]) for n in parts], eur(grand, 2))]), "Real money of the whole day, in €.",
                    f"People are the main cost: wages and overtime make <b>{100 * (total['Wages'] + total['Overtime premium']) / grand:.0f} %</b> of it, fuel and maintenance {100 * (total['Fuel'] + total['Maintenance']) / grand:.0f} %."))
    top = max(vans, key=lambda v: v["total_cost"])
    figs.append(fig("What every van costs", fc.stacked([(name(k), [(n, v[key], fc.COSTS[n]) for n, key in parts.items()], eur(v["total_cost"], 2)) for k, v in enumerate(vans)]),
                    "The same parts for each van, in €.", f"V{top['vehicle_id']} {top['type']} is the most expensive van ({eur(top['total_cost'], 2)}, {top['trips']} trips, {top['customers']} customers, {top['overtime_h']:.1f} h overtime)."))
    reserve = 100 * (1 - p.required_free_volume_ratio)
    over = sum(t["volume_util_pct"] > reserve + 1e-6 for t in trips)
    few, many = min(t["customers"] for t in trips), max(t["customers"] for t in trips)
    empty = min(trips, key=lambda t: t["volume_util_pct"])
    figs.append(fig("How full the trips are", fc.capacity([{"name": f"T{t['trip']} V{t['vehicle_id']}", "color": color(t["vehicle_index"]), "volume": t["volume_util_pct"], "weight": t["weight_util_pct"], "customers": t["customers"]} for t in trips], reserve),
                    f"Share of the cargo volume and of the payload. Above {reserve:.0f} % a trip uses the reserve and gets a penalty; 100 % is the hard limit.",
                    f"Volume is the limit, not weight: no trip uses more than {max(t['weight_util_pct'] for t in trips):.0f} % of its payload. "
                    f"{'No trip uses' if over == 0 else f'{over} trips use'} the reserve, and the trips have {few} to {many} customers "
                    f"({'inside' if few >= p.min_customers_per_trip and many <= p.max_customers_per_trip else 'outside'} the wanted {p.min_customers_per_trip} to {p.max_customers_per_trip}). "
                    f"The emptiest is trip {empty['trip']} ({empty['volume_util_pct']:.0f} %)."))
    squeeze = math.cos(math.radians(float(data.lat.mean())))
    xy = lambda c: (float(data.lon[c]) * squeeze, float(data.lat[c]))  # noqa: E731
    legs, dashes = _geometry_by_trip(sol, geometry), ["", "9 3", "2 3", "9 3 2 3", "5 5"]
    panels = [{"title": f"All vans: {len(trips)} trips, {sum(t['distance_km'] for t in trips):,.0f} km", "lines": [], "stops": [], "marks": []}]
    for k, v in enumerate(vans):
        q = {"title": f"{name(k)}: {v['trips']} trips, {v['distance_km']:,.0f} km", "lines": [], "stops": [], "marks": []}
        for j, (i, t) in enumerate((i, t) for i, t in enumerate(sol["trips"]) if int(t["vehicle_index"]) == k):
            cs = [int(c) for c in t["customers"]]
            if legs[i]:
                path = [(lon * squeeze, lat) for leg in legs[i] for lat, lon in leg["points"]]
                path = [a for n, a in enumerate(path) if n in (0, len(path) - 1) or math.dist(a, path[n - 1]) > 2e-4 or n % 3 == 0]
            else:
                path = [xy(c) for c in [0, *cs, 0]]
            q["lines"].append((color(k), dashes[j % len(dashes)], path))
            panels[0]["lines"].append((color(k), "", path))
            q["stops"] += [(color(k), *xy(c)) for c in cs]
            if cs:
                q["marks"].append((f"T{i + 1}", *xy(max(cs, key=lambda c: float(data.distance[0, c])))))
        panels[0]["stops"] += q["stops"]
        panels.append(q)
    far, near = max(trips, key=lambda t: t["distance_km"]), min(trips, key=lambda t: t["distance_km"])
    figs.append(fig("Where the vans drive", fc.maps(panels, xy(0), [xy(c) for c in range(1, len(data.lat))]),
                    'The first map shows all vans, the others one van each. The house is the depot, T numbers are the trips. <a href="route_map.html">Open the street map</a> (needs internet).',
                    f"The {len(trips)} trips drive {sum(t['distance_km'] for t in trips):,.1f} km. The shortest is trip {near['trip']} ({near['distance_km']:.1f} km), the longest trip {far['trip']} ({far['distance_km']:.1f} km)."
                    + (" The lines follow the streets." if any(legs) else "")))
    body.append("<h2>The plan</h2>")
    body += figs
    body += ["<h2>Tables</h2>", '<section class="fig"><h3>Vans</h3>' + table(["Van", "Trips", "Customers", "km", "Litres", "Hours", "Overtime h", "Cost €"], [[name(k), v["trips"], v["customers"], f"{v['distance_km']:.1f}", f"{litres(v):.1f}", f"{v['time_h']:.2f}", f"{v['overtime_h']:.2f}", f"{v['total_cost']:.2f}"] for k, v in enumerate(vans)]) + "</section>",
             '<section class="fig"><details><summary>All trips</summary>' + table(["Trip", "Van", "Customers", "km", "Litres", "Hours", "kg", "m³", "Volume %"], [[f"T{t['trip']}", t["vehicle_label"], t["customers"], f"{t['distance_km']:.1f}", f"{litres(t):.2f}", f"{t['time_h']:.2f}", f"{t['weight_kg']:.0f}", f"{t['volume_m3']:.2f}", f"{t['volume_util_pct']:.0f}"] for t in trips], 2) + "</details></section>"]
    sim = payload.get("delivery_simulation")
    if sim:
        c, mc, sc = sim["counts"], sim["monte_carlo"], sim["config"]
        body += ["<h2>If customers are not at home (simulated)</h2>",
                 fig("What happens to the deliveries", fc.stacked([("One day", [("delivered", c["delivered"], "#4f8f78"), ("not home", c["attempted"], "#eda100"), ("refused", c["refused"], fc.ALERT)], f"{c['total']} deliveries")], "deliveries"),
                     f"One simulated day. Assumptions: {100 * sc['p_not_home']:.0f} % of the customers are not at home, {100 * sc['p_refused']:.0f} % refuse.",
                     f"{c['delivered']} of {c['total']} deliveries succeed. Over {mc['days']:,} simulated days {mc['failed']['mean']:.1f} fail on average (usually {mc['failed']['p5']:.0f} to {mc['failed']['p95']:.0f}). The cost of the plan does not change."),
                 '<section class="fig"><details><summary>Every delivery of the simulated day</summary>' + table(["Van", "Trip", "Stop", "Arrives", "Address", "Items", "Status"], [[html.escape(r["vehicle"]), r["trip"], r["stop"], r["arrive"], html.escape(r["address"]), html.escape(r["items"]), r["status"]] for r in sim["records"]], 7) + "</details>"
                 '<p class="read" style="margin-top:12px">Raw data: ' + ", ".join(f'<a href="data/{n}">{n}</a>' for n in DAY_FILES) + "</p></section>"]
    soft = float(sol.get("penalty", 0))
    intro = summary([f"The plan costs <b>{eur(float(sol['true_cost_eur']), 2)}</b> of real money{f' (plus {soft:.2f} penalty)' if soft > 0.005 else ', with no penalty'}. It serves {sum(t['customers'] for t in trips)} customers in {len(trips)} trips.",
                     f"{'All hard rules hold' if sol.get('feasible') and not payload.get('check_errors') else 'A hard rule is broken'}: capacity, one visit per customer, and the working day.",
                     f"Wages and overtime are {100 * (total['Wages'] + total['Overtime premium']) / grand:.0f} % of the cost, so time matters more than kilometres.",
                     f"The vans use <b>{fuel:.1f} litres</b> of fuel, {eur(total['Fuel'], 2)} at {p.fuel_price_per_l:.2f} € per litre. Litres = km times the fixed litres per km of the van; the load does not change it.",
                     f"Dataset <code>{html.escape(str(payload.get('dataset')))}</code>, seed {cfg.get('seed')}, {cfg.get('swarm_size')} plans in the swarm, {int(payload.get('evaluations', 0)):,} scored plans, {float(payload.get('runtime_sec', 0)):.0f} s. One seed is one sample; the final test is the fair result."])
    return page("day.html", "One planned day", "What a plan of the swarm looks like: who drives where, when, and what it costs.",
                [("Cost", eur(float(sol["true_cost_eur"]), 2), "real money"), ("Trips", str(len(trips)), f"{few} to {many} customers"), ("Distance", f"{sum(t['distance_km'] for t in trips):,.1f} km", "on real roads" if data.road_mode else "straight line x 1.3"),
                 ("Working time", f"{sum(v['time_h'] for v in vans):.1f} h", f"{sum(v['overtime_h'] for v in vans):.1f} h overtime"), ("Longest day", f"{late:.2f} h", "limit 16 h" if day_end and abs(day_end - start_h - 16) < 1e-6 else "")], [intro, *body])


def problem(data, root: Path, payload: dict) -> str:
    p = data.params
    points = ["<b>Task:</b> deliver furniture to 250 customers with 5 vans in one day, as cheaply as possible. Every customer is visited once.",
              "<b>Data:</b> real addresses and roads of Budapest, generated orders. The same seed always gives the same day.",
              "<b>Cost:</b> fuel, maintenance, wages and overtime in €. Soft rules add a small penalty that only steers the search.",
              "<b>Method:</b> a discrete particle swarm. Plans learn by copying whole van trips from better plans."]
    toc = " &middot; ".join(f'<a href="#{i}">{t}</a>' for i, t in (("how", "How it works"), ("constraints", "Constraints"), ("data", "Data generation"), ("schema", "Schemas"), ("formulas", "Formulation and formulas"), ("architecture", "Architecture"), ("workflow", "Work flow"), ("method", "Flow chart"), ("code", "Pseudocode"), ("research", "Research")))
    return page("problem.html", "Problem and method", "The rules we have to keep, where the data comes from, all formulas, how the program and the algorithm work, and the research behind them.",
                [("Customers", f"{len(data.lat) - 1}", "in Budapest"), ("Vans", f"{data.n_vehicles}", "3 models"), ("Working day", "16 h", f"{p.day_start} to {p.hard_day_end}"), ("Overtime", f"{p.overtime_multiplier:g}x", f"after {p.shift_hours:g} h"),
                 ("Addresses", "1,500", "on real roads")], [summary(points), f'<p style="max-width:none">{toc}</p>', *fp.body(data, root, fig, table, payload)])


def home(v: dict, vt: dict, D: dict, tuned: str, off_gap: list[float], judged: dict, payload: dict, params) -> str:
    ci, ct, sol = v["ci"], vt["ci"], payload["best_solution"]
    share = 100 * v["parts"][tuned][2]
    runs = sum(s["finished_runs"] for s in D["stages"])

    def card(file: str, title: str, about: str, end: str) -> str:
        return (f'<section class="card"><div><h3>{title}</h3><p>{about}</p></div><p class="end"><b>Conclusion:</b> {end}</p>'
                f'<a class="go" href="{file}">Open this report</a></section>')

    rules = [r for r in fp.constraint_rows(params) if r[0] not in ("Trips", "Loading and unloading")]
    body = ['<section class="sum" style="margin-top:34px"><h2>Project</h2><ul>'
            f"<li><b>Contributors:</b> {' and '.join(fp.TEAM)}</li><li><b>Course:</b> {fp.COURSE}</li><li><b>Code:</b> <a href=\"{fp.GIT}\">{fp.GIT.removeprefix('https://')}</a></li></ul></section>",
            "<h2>What we did</h2>",
            "<p>A furniture company delivers to 250 customers in Budapest with 5 vans in one day. Who drives where, and in which order? There are far too many possible plans to try them all.</p>"
            "<p>We use <b>Discrete Particle Swarm Optimization</b>. Every particle is one complete delivery plan. The plans change a little at random and copy good pieces from their own best plan and from the best plan of the swarm, "
            "so good ideas spread. There is no local search inside this loop: the swarm has to find the improvement itself.</p>",
            f'<ol class="steps"><li><b>Built the solver.</b> Real road distances, five different vans, capacity limits, a 16 h day and double pay after 8 h.</li>'
            f"<li><b>Tuned it.</b> 17 settings on 104 tuning days, {runs:,} runs. The winner is called Tuned PSO, the version before is Basic PSO.</li>"
            f"<li><b>Tested it once.</b> {len(v['days'])} days that nobody had used, {judged['plans']:,} runs including runs without learning.</li>"
            f"<li><b>Checked it.</b> A separate evaluator recalculated all {judged['plans']:,} saved plans of the test.</li></ol>",
            summary([f"<b>It is better:</b> Tuned PSO costs {eur(v['tuned'])} per day instead of {eur(v['basic'])}. That is {eur(-ci['mean'])} ({-100 * ci['mean'] / v['basic']:.1f} %) less, on {ci['wins']} of {ci['n']} unused days.",
                     f"<b>The swarm does the work:</b> it finds {share:.1f} % of the improvement. Without learning a run costs {eur(st.fmean(off_gap))} more, in {sum(x > 0 for x in off_gap)} of {len(off_gap)} runs.",
                     f"<b>It is reliable:</b> {judged['plans'] - judged['failed']:,} of {judged['plans']:,} plans were confirmed by the evaluator."]),
            "<h2>The rules</h2>", '<section class="fig">' + table(["Rule", "Kind", "What it means"], rules, 3)
            + '<p class="read" style="margin:14px 0 0">In one line: minimise fuel + maintenance + wages + overtime premium, plus the penalties of the soft rules.</p>'
            '<p class="end"><b>Conclusion:</b> Hard rules may never be broken, soft rules cost a penalty. <a href="problem.html">Problem and method</a> has all rules, the data generators, the file schemas, the architecture, the algorithm, every formula and the research.</p></section>',
            "<h2>The reports</h2>",
            card("final_test.html", "Final test: 100 unused days", "The fair result, because nothing was tuned on these days. Seven graphs: day by day, before and after, who makes the improvement, luck, and learning switched off.",
                 f"Tuned PSO wins {ci['wins']} of {ci['n']} days and saves {eur(-ci['mean'])} per day. The gain from tuning holds on new days."),
            card("tuning.html", "Tuning: how the settings were found", "The last round of the tuning, on 80 days that were not used to pick the finalists, and the rounds before it.",
                 f"Copying whole van trips and using 80 plans saves {eur(-ct['mean'])} per day, on {ct['wins']} of {ct['n']} days. The final test gave almost the same number."),
            card("day.html", "One day: what a plan looks like", "One run on the main dataset: who drives where, when, and what it costs.",
                 f"The plan costs {eur(float(sol['true_cost_eur']), 2)}, keeps all hard rules and serves 250 customers in {len(sol['trips'])} trips." if sol.get("feasible") else "This plan breaks a hard rule."),
            *([card("paper.pdf", "Paper: the short version to read", "The whole project in IEEE style: problem, method, experiments, limitations and sources (PDF).", "Copying whole trips made the swarm cheaper on unused days, and without relinking the plans are clearly more expensive.")] if PAPER.exists() else []),
            "<h2>What the words mean</h2>", '<section class="fig">' + table(["Word", "Meaning"], [["Basic PSO", "Our Discrete PSO before the 100-day tuning"], ["Tuned PSO", "The same algorithm with the best settings found"],
                                                                                  ["Seed", "Start of the random choices; five seeds show how much is luck"], ["Swarm share", "Part of the improvement found by the swarm step, not by the final polish"],
                                                                                  ["Learning off", "The plans may not copy from their own best or the swarm best plan"], ["Cost", "Real money plus small penalties for soft rules"]], 2) + "</section>"]
    return page("index.html", TITLE, f"A swarm of delivery plans learns from itself and plans a day for 250 customers. On 100 unused days the tuned swarm is <b>{eur(-ci['mean'])} per day cheaper</b> than before.",
                [("Cost of a day", eur(v["tuned"]), f"Basic PSO: {eur(v['basic'])}"), ("Saved per day", eur(-ci["mean"]), f"likely {-ci['high']:.1f} to {-ci['low']:.1f} €"), ("Cheaper on", f"{ci['wins']} of {ci['n']}", "unused days"),
                 ("Found by the swarm", f"{share:.1f} %", "of the improvement"), ("Without learning", f"+{st.fmean(off_gap):.1f} €", "per run")], body)


# ---------------------------------------------------------------------------
# Copies and main
# ---------------------------------------------------------------------------
DAY_FILES = ("trips.csv", "vehicles.csv", "deliveries.csv", "history.csv")


def details_copy(src: str) -> str:
    """The interactive tuning page: same content, light colours, fonts and menu of this report."""
    src = src.replace('<html lang="en">', '<html lang="en" data-theme="light">', 1)
    i = src.find('<link rel="stylesheet" href="https://fonts')
    if i >= 0:
        src = src[:i] + src[src.index(">", i) + 1:]
    look = ("<style>:root,:root[data-theme]{--bg:#f3f6f6;--surface:#fcfdfd;--ink:#24343f;--soft:#5a6b76;--line:#dbe3e6;--wash:#e6eef0;--band:#e6eef0;--band-ink:#24343f;--band-soft:#5a6b76;--mark:#a8481a;"
            '--trips:#d9622b;--segment:#8497a3;--head:"Segoe UI",system-ui,sans-serif;--text:"Segoe UI",system-ui,sans-serif}nav.top{position:static}'
            'nav.top .in a{padding-inline:8px}nav.top a[aria-current]{color:var(--ink);font-weight:600}</style>')
    menu = nav("tuning.html").replace("<nav ", '<nav class="top" ', 1)
    i = src.index("<body>") + len("<body>")
    j = src.index("<header>")
    return src[:i] + src[i:j] + look + menu + src[j:]


def build(out: Path = OUT) -> Path:
    from src.data_loader import load_problem

    comp, output = ROOT / "comparison", ROOT / "output"
    D = tp.collect(comp, output / "tuning_result")
    tuned = D["decisions"]["decision"]["tuned"]
    judged = D["decisions"]["judged"]
    v, vt = versus(comp / "test100", tuned), versus(comp / "tune100_stage3", tuned)
    off = {(r["instance"], r["seed"]): tp.num(r, "objective") for r in tp.read(comp / "test100", "1") if not r["error"] and r["method"] == tuned}
    payload = json.loads((output / "best_solution.json").read_text(encoding="utf-8"))
    g = output / "route_geometry.json"
    geometry = json.loads(g.read_text(encoding="utf-8")) if g.exists() else None
    data = load_problem(ROOT / payload["dataset"])

    (out / "data").mkdir(parents=True, exist_ok=True)
    pages = {"index.html": home(v, vt, D, tuned, [off[k] - v["cost"][tuned][k] for k in off], judged, payload, data.params), "problem.html": problem(data, ROOT / payload["dataset"], payload), "final_test.html": final_test(v, tuned, off, judged),
             "tuning.html": tuning(D, vt, tuned), "day.html": day(data, payload, geometry),
             "tuning_details.html": details_copy((output / "tuning_result" / "index.html").read_text(encoding="utf-8"))}
    m = output / "report" / "route_map.html"
    if m.exists():
        text = m.read_text(encoding="utf-8")
        pages["route_map.html"] = text if "road_ga" in payload["dataset"] else text.replace(" (GA team&#x27;s road network)", "").replace(" (GA team's road network)", "")
    for name, text in pages.items():
        (out / name).write_text(text, encoding="utf-8")
    if PAPER.exists():
        shutil.copyfile(PAPER, out / "paper.pdf")
    copies = [("testing_result/runs.csv", "final_test_runs.csv"), ("testing_result/summary.csv", "final_test_summary.csv"), ("tuning_result/runs.csv", "tuning_runs.csv"), ("tuning_result/summary.csv", "tuning_summary.csv")]
    for src, name in [*copies, *((f"report/{n}", n) for n in DAY_FILES)]:
        if (output / src).exists():
            shutil.copyfile(output / src, out / "data" / name)
    return out


def publish(out: Path = OUT, site: Path = SIMULATOR) -> Path:
    """The same pages for the live simulator, with a link back to it in the menu of every page."""
    (site / "data").mkdir(parents=True, exist_ok=True)
    back = '<a href="../index.html">Simulator</a>'
    for p in sorted(out.glob("*.html")):
        text = p.read_text(encoding="utf-8")
        mark = 'aria-label="Reports"><div class="in">'
        (site / p.name).write_text(text.replace(mark, mark + back, 1), encoding="utf-8")
    if (out / "paper.pdf").exists():
        shutil.copyfile(out / "paper.pdf", site / "paper.pdf")
    for p in sorted((out / "data").iterdir()):
        shutil.copyfile(p, site / "data" / p.name)
    return site


if __name__ == "__main__":
    print(build() / "index.html")
    print(publish() / "index.html")
