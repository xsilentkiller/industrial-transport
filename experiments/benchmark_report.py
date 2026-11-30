"""Reports of the two experiments after the 100-day test.

    python -m experiments.benchmark_report

    output/benchmark_result/    Tuned and Basic PSO against PyVRP (test days 5001-5020)
    output/trip_price_result/   the price per trip in the Split step (tuning days)

Both show whatever is finished and say what is missing.
"""

from __future__ import annotations

import csv
import html
import json
import statistics as st

from experiments import tuning_report as tr
from experiments.b_variants import TODAY

TUNED = "T_trips_c2_i0.2_s80"
BENCH, PRICE = tr.ROOT / "output" / "benchmark_result", tr.ROOT / "output" / "trip_price_result"
NAMES = {"basic": "Basic PSO", "tuned": "Tuned PSO", "repair": "PyVRP + repair", "pyvrp": "PyVRP alone (not all rules)"}
SETTING = {"control": "Tuned PSO again (control)", "price_5": "price 5 € per trip", "price_10": "price 10 € per trip", "price_20": "price 20 € per trip",
           "truck_block": "truck block"}


def read(p) -> list[dict]:
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compare(a: dict, b: dict) -> dict:
    """Day means of a minus day means of b ({(day, seed): cost}), only common runs, with a t interval and Wilcoxon p."""
    from scipy.stats import t as student

    per: dict = {}
    for k in a:
        if k in b:
            per.setdefault(k[0], []).append((a[k], b[k]))
    d = [st.fmean(x - y for x, y in v) for _, v in sorted(per.items())]
    half = float(student.ppf(0.975, len(d) - 1)) * st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else 0.0
    base = st.fmean(st.fmean(y for _, y in v) for v in per.values())
    return {"diff": st.fmean(d), "pct": 100 * st.fmean(d) / base, "low": st.fmean(d) - half, "high": st.fmean(d) + half,
            "wins": sum(x < 0 for x in d), "days": len(d), "p": tr.p_value(d), "d": d}


def benchmark() -> dict | None:
    rows = [r for r in read(tr.COMP / "bench_pyvrp" / "runs.csv")]
    good = [r for r in rows if not r["error"]]
    if not good:
        return None
    key = lambda r: (r["instance"], r["seed"])  # noqa: E731
    keys = {key(r) for r in good}
    swarm = [r for r in tr.rows_of("test100") if key(r) in keys]
    sets = {"basic": [r for r in swarm if r["method"] == TODAY], "tuned": [r for r in swarm if r["method"] == TUNED], "repair": good, "pyvrp": good}
    col = {"repair": "fixed_objective", "pyvrp": "objective"}
    cost = {n: {key(r): float(r[col.get(n, "objective")]) for r in v} for n, v in sets.items()}
    lead = {n: compare(cost[n], cost["tuned"]) for n in ("basic", "repair", "pyvrp")}
    feas = {"repair": "fixed_feasible", "pyvrp": "feasible"}
    real = {"repair": "fixed_real_cost", "pyvrp": "real_cost"}

    def best_mean(n):
        per: dict = {}
        for (d, _), x in cost[n].items():
            per.setdefault(d, []).append(x)
        return st.fmean(min(v) for v in per.values())

    table = []
    for n, v in sets.items():
        c = lead.get(n)
        table.append([NAMES[n], len(v), f"{st.fmean(float(r[real.get(n, 'real_cost')]) for r in v):,.1f}", f"{st.fmean(cost[n].values()):,.1f}",
                      f"{c['diff']:+.1f} ({c['pct']:+.1f} %)" if c else "-", f"{c['low']:+.1f} to {c['high']:+.1f}" if c else "-",
                      f"{c['wins']}/{c['days']}" if c else "-", f"{c['p']:.2g}" if c else "-", f"{best_mean(n):,.1f}",
                      f"{100 * st.fmean(int(r[feas.get(n, 'feasible')]) for r in v):.0f} %", f"{st.median(float(r['runtime_s']) for r in v):.0f}"])
    folder = BENCH / "charts"
    folder.mkdir(parents=True, exist_ok=True)
    days = sorted({k[0] for k in keys})
    fig, ax = tr.plt.subplots(figsize=(8.6, 0.3 * len(days) + 1.4))
    mean = lambda n, d: st.fmean(x for (a, _), x in cost[n].items() if a == d)  # noqa: E731
    for i, d in enumerate(reversed(days)):
        ax.plot([mean("repair", d), mean("basic", d)], [i, i], color=tr.GREY, lw=1.2, zorder=1)
    for n, c, mark in (("basic", tr.SOFT, "s"), ("tuned", tr.BLUE, "o"), ("repair", tr.ORANGE, "D")):
        ax.scatter([mean(n, d) for d in reversed(days)], range(len(days)), s=34, color=c, marker=mark, label=NAMES[n], zorder=2)
    ax.set_yticks(range(len(days)), list(reversed(days)), fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("€ per day (mean of 5 seeds, left = cheaper)")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    chart = tr.save(fig, folder, "day_by_day.png")
    r, bad = lead["repair"], [x for x in rows if x["error"]]
    used = sum(float(x["fixed_penalty"]) > 0.01 for x in good)
    short = sum(int(x["short_trips"]) > 0 for x in good)
    first = {x["instance"] + x["seed"] for x in good}
    missing = 100 - len(first)
    swarm_best = compare(cost["tuned"], cost["basic"])
    word = "cheaper" if r["diff"] < 0 else "more expensive"
    body = [f"<div class=box><b>PyVRP + repair is {abs(r['diff']):.1f} € per day ({abs(r['pct']):.1f} %) {word} than Tuned PSO</b> on {r['days']} test days "
            f"(95 % interval {r['low']:+.1f} to {r['high']:+.1f}, cheaper on {r['wins']} of {r['days']} days, p = {r['p']:.2g}). "
            f"On the same days Tuned PSO is {-swarm_best['diff']:.1f} € per day cheaper than Basic PSO.</div>"]
    if missing or bad:
        body.append(f"<p><b>Not complete:</b> {missing} of 100 runs are missing, {len(bad)} rows have an error.</p>")
    body += ["<h2>Result</h2>", tr.tab(["Method", "Runs", "Real cost €", "Cost with penalties €", "vs Tuned PSO €", "95 % interval", "Days cheaper", "p", "Best of 5 seeds €", "Keeps hard rules", "Seconds"],
                                       table, "Tuned PSO"), tr.img(chart),
             f"<p>\"Hard rules\" are weight, volume, the 16 h day and serving every customer once. The minimum of 10 and the maximum of 50 customers and the last 10 % of the volume are soft rules: "
             f"breaking them costs a penalty. PyVRP alone has a trip with fewer than 10 customers in {short} of {len(good)} runs, because PyVRP has no such rule; so the fair comparison is PyVRP + repair. "
             f"After the repair every trip has 10 to 50 customers; in {used} of {len(good)} plans a little of the volume reserve is used, which costs {st.fmean(float(x['fixed_penalty']) for x in good):.1f} € per plan on average and is part of the cost above.</p>",
             "<h2>What was compared</h2><ul>"
             "<li><b>Tuned PSO and Basic PSO:</b> the stored runs of the 100-day test. Nothing was rerun.</li>"
             "<li><b>PyVRP 0.14.1</b> is a well-known open solver (hybrid genetic search with strong local search). It knows the mixed fleet, several trips per van, weight, volume, the 8 h shift, overtime and the 16 h day.</li>"
             "<li><b>Repair</b> is 90 s of plain local search (simulated annealing). It starts from the PyVRP plan, removes the short trips and also improves the plan. It is not part of PyVRP. Tuned PSO did not get this extra local search, because the swarm is what we measure, so part of the gap may come from the repair.</li>"
             "<li>Every plan, ours and PyVRP's, is scored by the same independent evaluator (experiments/evaluate_plan.py).</li></ul>",
             "<h2>How to read this</h2><ul>"
             "<li>PyVRP and the repair both work with local search. Our project asks a different question: how far does a swarm get that does the optimising itself, with no local search inside the loop? PyVRP is the yardstick, not a swarm method.</li>"
             "<li>The time per run is similar, but the languages are not: PyVRP is compiled C++, our solver is Python with compiled parts, and the repair is pure Python. So this compares the finished tools, not only the ideas.</li>"
             "<li>There is no known optimum for these days. PyVRP + repair is the best known result here, so the gap above is the distance to a strong solver, not to the optimum.</li>"
             "<li>Only the first 20 test days are used, with the same 250 addresses. Nothing in our solver was changed after this comparison.</li></ul>",
             "<h2>Rules, written before the runs</h2><pre style='white-space:pre-wrap'>" + html.escape((tr.COMP / "bench_pyvrp" / "rules.txt").read_text(encoding="utf-8")) + "</pre>"]
    (BENCH / "report.html").write_text(tr.page("How far is our swarm from a known solver?", body), encoding="utf-8")
    tr.write_csv(BENCH / "runs.csv", rows)
    out = {"runs": len(good), "missing": missing, "errors": len(bad), "vs_tuned": {n: {k: v for k, v in c.items() if k != "d"} for n, c in lead.items()}}
    (BENCH / "result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def sources(rows: list[dict], tuned: list[dict], setting: str) -> list[list]:
    """[name, runs, start plan, final cost, improvement, of that made by the swarm]: the setting on the confirmation days and Tuned PSO on the same runs."""
    mine = [r for r in rows if r["setting"] == setting and r["instance"] > "day_8008"]
    keys = {(r["instance"], r["seed"]) for r in mine}
    base = [r for r in tuned if r["method"] == TUNED and r["freeze"] == "0" and not r["error"] and (r["instance"], r["seed"]) in keys]
    out = []
    for name, v in (("Tuned PSO", base), (setting, mine)):
        start, cost, swarm = (st.fmean(float(r[k]) for r in v) for k in ("start_cost", "objective", "credit_swarm"))
        out.append([name, len(v), start, cost, start - cost, swarm])
    return out


def trip_price() -> dict | None:
    src = tr.COMP / "trip_price"
    rows = [r for r in read(src / "runs.csv") if not r["error"]]
    if not rows or not (src / "result.json").exists():
        return None
    res = json.loads((src / "result.json").read_text(encoding="utf-8"))
    PRICE.mkdir(parents=True, exist_ok=True)
    line = lambda c: [SETTING[c["setting"]], c["runs"], f"{c['tuned']:,.1f}", f"{c['mean']:,.1f}", f"{c['diff']:+.1f}", f"{c['low']:+.1f} to {c['high']:+.1f}", f"{c['wins']}/{c['days']}", f"{c['p']:.2g}"]  # noqa: E731
    head = ["Setting", "Runs", "Tuned PSO €", "This setting €", "Difference €", "95 % interval", "Days cheaper", "p"]
    conf, dia = res.get("confirmation"), res["diagnosis"]
    gain = st.fmean(x["before"] - x["after"] for x in dia)
    pct = 100 * gain / st.fmean(x["before"] for x in dia)
    if conf is None:
        verdict = "No setting was cheaper than Tuned PSO on the first 8 days, so the idea does not help."
    elif conf["helps"]:
        verdict = f"The {SETTING[res['best']]} helps: {conf['diff']:+.1f} € per day on 12 tuning days that were not used to pick the price (p = {conf['p']:.2g})."
    else:
        verdict = f"The idea does not help by the rule: the best setting ({SETTING[res['best']]}) gave {conf['diff']:+.1f} € per day on 12 new tuning days (p = {conf['p']:.2g})."
    shape = []
    for s in SETTING:
        v = [r for r in rows if r["setting"] == s and r["instance"] <= "day_8008"]
        if v:
            m = lambda k: st.fmean(float(r[k]) for r in v)  # noqa: E731
            shape.append([SETTING[s], len(v), f"{m('trips'):.1f}", f"{m('truck_trips'):.1f}", f"{m('truck_fill_pct'):.0f} %", f"{m('distance_km'):,.0f}", f"{m('overtime_h'):.2f}", f"{m('runtime_s'):.0f}"])
    origin: list = []
    if conf:
        t, s = src_rows = sources(rows, read(tr.COMP / "tune100_stage1" / "runs.csv") + read(tr.COMP / "tune100_stage2" / "runs.csv"), res["best"])
        res["sources"] = src_rows
        origin = ["<h2>Where the gain comes from (days 8009-8020)</h2>",
                  f"<p>Average cost of the best start plan: <b>{s[2] - t[2]:+.1f} €</b> with the price. Final cost: <b>{s[3] - t[3]:+.1f} €</b>. "
                  f"Improvement made during the run: <b>{s[4] - t[4]:+.1f} €</b>. The share made by the swarm is {100 * s[5] / s[4]:.1f} % instead of {100 * t[5] / t[4]:.1f} %. "
                  + ("So the gain is already there in the start plans, because the Split cuts better; the swarm does not improve more than before.</p>" if s[4] <= t[4] else "So the swarm also improves more than before.</p>"),
                  tr.tab(["Setting", "Runs", "Start plan €", "Final cost €", "Improvement €", "By the swarm €"],
                         [[SETTING.get(x[0], x[0]), x[1], *(f"{y:,.1f}" for y in x[2:])] for x in src_rows])]
    body = [f"<div class=box><b>{verdict}</b> Nothing was changed in the solver.</div>",
            "<h2>The idea</h2><p>Our plans sometimes leave the truck half empty and drive many km. A small price per trip in the Split step could make it cut fewer and fuller trips. "
            "The price only steers where the tour is cut; it is never part of the cost. The truck block lets the front of the tour become one truck trip.</p>",
            f"<p><b>Control:</b> Tuned PSO was run again on {res['control_runs']} runs; {res['control_identical']} gave exactly the stored cost. "
            f"The evaluator agrees with the solver on {sum(int(r['judge_ok']) for r in rows)} of {len(rows)} plans.</p>",
            "<h2>Choice: tuning days 8001-8008, 5 seeds</h2>", tr.tab(head, [line(c) for c in sorted(res["choice"], key=lambda c: c["diff"])]),
            "<h2>Confirmation: tuning days 8009-8020, 5 seeds</h2>", tr.tab(head, [line(conf)]) if conf else "<p>Skipped, because no setting was cheaper on the first days (rule 4).</p>", *origin,
            "<h2>What the plans look like (days 8001-8008)</h2>", tr.tab(["Setting", "Runs", "Trips", "Truck trips", "Truck fill", "km", "Overtime h", "Seconds"], shape),
            "<p>The control has seed 1 only.</p>",
            f"<h2>Diagnosis: what a local search would still gain</h2><p>90 s of local search (simulated annealing), started from the Tuned PSO plans of seed 1, saves <b>{gain:.1f} € ({pct:.1f} %)</b> on average, "
            f"and the distance goes from {st.fmean(x['km_before'] for x in dia):,.0f} to {st.fmean(x['km_after'] for x in dia):,.0f} km. It moves customers between trips. This is only a measurement and not part of the solver.</p>",
            tr.tab(["Day", "Tuned PSO €", "After local search €", "Difference €", "km before", "km after", "Keeps hard rules"],
                   [[x["instance"], f"{x['before']:,.1f}", f"{x['after']:,.1f}", f"{x['after'] - x['before']:+.1f}", f"{x['km_before']:,.0f}", f"{x['km_after']:,.0f}", "yes" if x["feasible_after"] else "no"] for x in dia]),
            "<h2>Rules, written before the runs</h2><pre style='white-space:pre-wrap'>" + html.escape((src / "rules.txt").read_text(encoding="utf-8")) + "</pre>"]
    (PRICE / "report.html").write_text(tr.page("Does a price per trip help?", body), encoding="utf-8")
    tr.write_csv(PRICE / "runs.csv", rows)
    (PRICE / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main() -> None:
    for f in (benchmark, trip_price):
        r = f()
        print(f.__name__, "not ready" if r is None else "written")


if __name__ == "__main__":
    main()
