r"""Short research paper in IEEE style, with every result read from the saved runs.

    python -m experiments.paper      # -> output/paper/paper.html, paper.pdf, paper.tex, figures/

The PDF is printed with Edge or Chrome.  ``paper.tex`` is the same text for
IEEEtran (for example on Overleaf; upload ``figures`` too).
"""

from __future__ import annotations

import csv
import html
import json
import re
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments import final_how as fh  # noqa: E402
from experiments import final_report as fr  # noqa: E402
from experiments import tuning_page as tp  # noqa: E402
from experiments.b_variants import TODAY  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "paper"
TITLE = "A Discrete Particle Swarm with Whole-Trip Path Relinking for Multi-Trip Furniture Delivery on Real Roads"
AUTHORS = ["Usama Sajjad", "Hima Prasanna"]
PLACE = "Eötvös Loránd University (ELTE), Budapest, Hungary"
CODE, SITE = "https://github.com/xsilentkiller/industrial-transport", "https://pso-delivery-simulator.vercel.app"
REFS = [            # numbered in the order in which the text cites them
    ("tan", "S.-Y. Tan and W.-C. Yeh, “The vehicle routing problem: State-of-the-art classification and review,” *Applied Sciences*, vol. 11, no. 21, art. 10295, 2021."),
    ("sahin", "M. K. Şahin and H. Yaman, “A branch and price algorithm for the heterogeneous fleet multi-depot multi-trip vehicle routing problem with time windows,” *Transportation Science*, vol. 56, no. 6, pp. 1636–1657, 2022."),
    ("reong", "S. Reong, H.-M. Wee, and Y.-L. Hsiao, “20 years of particle swarm optimization strategies for the vehicle routing problem: A bibliometric analysis,” *Mathematics*, vol. 10, no. 19, art. 3669, 2022."),
    ("islam", "M. A. Islam, Y. Gajpal, and T. Y. ElMekkawy, “Hybrid particle swarm optimization algorithm for solving the clustered vehicle routing problem,” *Appl. Soft Comput.*, vol. 110, art. 107655, 2021."),
    ("wu", "Q. Wu, X. Xia, H. Song, H. Zeng, X. Xu, Y. Zhang, F. Yu, and H. Wu, “A neighborhood comprehensive learning particle swarm optimization for the vehicle routing problem with time windows,” *Swarm Evol. Comput.*, vol. 84, art. 101425, 2024."),
    ("thammano", "A. Thammano and P. Rungwachira, “Hybrid modified ant system with sweep algorithm and path relinking for the capacitated vehicle routing problem,” *Heliyon*, vol. 7, no. 9, art. e08029, 2021."),
    ("vidal", "T. Vidal, “Hybrid genetic search for the CVRP: Open-source implementation and SWAP∗ neighborhood,” *Comput. Oper. Res.*, vol. 140, art. 105643, 2022."),
    ("hollo", "Á. Holló-Szabó and J. Botzheim, “Bacterial memetic algorithm for asymmetric capacitated vehicle-routing problem,” *Electronics*, vol. 11, no. 22, art. 3758, 2022."),
    ("benticha", "H. Ben Ticha, N. Absi, D. Feillet, A. Quilliot, and T. Van Woensel, “The time-dependent vehicle routing problem with time windows and road-network information,” *Oper. Res. Forum*, vol. 2, no. 1, art. 4, 2021."),
    ("osm", "OpenStreetMap contributors. Map data, Geofabrik extract of Hungary, Nov. 25, 2026. https://www.openstreetmap.org"),
    ("pso", "J. Kennedy and R. Eberhart, “Particle swarm optimization,” in *Proc. ICNN’95 – Int. Conf. Neural Networks*, vol. 4, 1995, pp. 1942–1948."),
]
NUMBER = {k: i for i, (k, _) in enumerate(REFS, 1)}

ALGORITHM = """for i = 1..m:  x[i] = start tour;  P[i] = SCORE(x[i])
G = cheapest P[i]
while scored plans < B:
  for i = 1..m:
    if rand < w:         x[i] = swap or insert (x[i])
    if rand < c1*rand:   x[i] = RELINK(x[i], P[i])
    if rand < c2*rand:   x[i] = RELINK(x[i], G)
    s = SCORE(x[i])
    update P[i] and G if s is cheaper
G = POLISH(G)

SCORE(x):   trips = SPLIT(x);  plan = ASSIGN(trips)
            2-opt in each trip, ASSIGN again
            return the cheaper of the two plans
RELINK(x, g): copy 1 to 4 random whole trips of g;
            put each as one block between two trips
            of x, nearest to its place in g"""


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------
def numbers() -> dict:
    comp = ROOT / "comparison"
    D = tp.collect(comp, ROOT / "output" / "tuning_result")
    tuned = D["decisions"]["decision"]["tuned"]
    v, vt = fr.versus(comp / "test100", tuned), fr.versus(comp / "tune100_stage3", tuned)
    frozen: dict = {}
    for r in tp.read(comp / "test100", "1"):
        if not r["error"]:
            frozen.setdefault(r["method"], {})[r["instance"], r["seed"]] = tp.num(r, "objective")
    seconds = st.median(tp.num(r, "runtime_s") for r in tp.read(comp / "test100") if r["method"] == tuned and not r["error"])
    plan = json.loads((ROOT / "output" / "best_solution.json").read_text(encoding="utf-8"))
    return {"D": D, "tuned": tuned, "v": v, "vt": vt, "frozen": frozen, "seconds": seconds, "plan": plan, "separate": separate(tuned), "soft": soft_rules(tuned), "judged": D["decisions"]["judged"]}


def separate(tuned: str) -> list[dict]:
    """The two changes alone, from the runs of rounds 2 and 3 (tuning days), against Basic PSO on the same days and seeds."""
    from scipy.stats import wilcoxon

    from experiments.b_variants import setting_name

    cost: dict = {}
    for folder in ("tune100_stage1", "tune100_stage2"):
        for r in tp.read(ROOT / "comparison" / folder):
            if not r["error"]:
                cost.setdefault(r["method"], {})[r["instance"], r["seed"]] = tp.num(r, "objective")
    trips40, block80 = setting_name("trips"), setting_name("segment", swarm=80)
    out = []
    for name, a, b in (("Whole trips, m = 40", trips40, TODAY), ("Whole trips, m = 80", tuned, TODAY), ("Random block, m = 80", block80, TODAY), ("Whole trips, 80 vs. 40", tuned, trips40)):
        per: dict = {}
        keys = (cost[a].keys() & cost[b].keys()) & (cost[trips40].keys() if a != block80 else cost[a].keys())
        for k in keys:
            per.setdefault(k[0], []).append(cost[a][k] - cost[b][k])
        d = [st.fmean(v) for _, v in sorted(per.items())]
        out.append({"name": name, **tp.interval(d), "p": float(wilcoxon(d).pvalue)})
    return out


def soft_rules(tuned: str) -> dict:
    """How often the saved plans of the final test (with learning) break a soft rule, counted from the plan files."""
    from experiments import evaluate_plan as ev

    days: dict = {}
    out = {m: {"plans": 0, "trips": 0, "volume_plans": 0, "volume_trips": 0, "count": 0} for m in (tuned, TODAY)}
    for p in sorted((ROOT / "comparison" / "test100" / "plans").glob("*.json")):
        method = p.name.split("__")[0]
        if "frozen" in p.name or method not in out:
            continue
        j = json.loads(p.read_text(encoding="utf-8"))
        path = ROOT / j["instance_path"]
        if path not in days:
            days[path] = ev.read_day(path)
        day, c, full = days[path], out[method], 0
        for t in j["trips"]:
            v = sum(day["orders"][x]["volume"] for x in t["customers"])
            full += v > 0.9 * day["vehicles"][t["vehicle_id"]]["max_volume_m3"] + 1e-6
            c["count"] += not 10 <= len(t["customers"]) <= 50
        c["plans"] += 1
        c["trips"] += len(j["trips"])
        c["volume_trips"] += full
        c["volume_plans"] += full > 0
    return out


def gap(n: dict, method: str) -> list[float]:
    return [x - n["v"]["cost"][method][k] for k, x in n["frozen"][method].items()]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42}
ORANGE, GREY = "#c9541c", "#70828d"


def figures(n: dict, folder: Path) -> None:
    from src.data_loader import load_problem

    folder.mkdir(parents=True, exist_ok=True)
    v, tuned = n["v"], n["tuned"]

    def save(fig, name: str) -> None:
        fig.savefig(folder / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
        fig.savefig(folder / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=400)
        plt.close(fig)

    with plt.rc_context(STYLE):
        base, data = fh.Base(), load_problem(ROOT / "data" / "osm")
        img = plt.imread(fh.MAP / "budapest.png")
        fig, ax = plt.subplots(figsize=(3.4, 3.4))
        ax.imshow(img, extent=(base.w, base.e, base.s, base.n), interpolation="bilinear")
        ax.scatter(data.lon[1:], data.lat[1:], s=7, color=ORANGE, edgecolor="white", linewidth=0.3)
        ax.scatter(data.lon[:1], data.lat[:1], s=60, marker="^", color="black", edgecolor="white", linewidth=0.6)
        ax.annotate("depot", (data.lon[0], data.lat[0]), xytext=(6, -2), textcoords="offset points", fontsize=8, fontweight="bold")
        ax.set_aspect(1 / 0.675)
        ax.set_xlim(18.93, 19.26)
        ax.set_ylim(47.375, 47.615)
        ax.set_axis_off()
        save(fig, "map")

        fig, ax = plt.subplots(figsize=(3.4, 1.8))
        xs, cur = tp.CURVE_X, v["curves"]
        ax.plot(xs, cur[TODAY], color=GREY, lw=1.3, ls="--", label="Basic PSO")
        ax.plot(xs, cur[tuned], color=ORANGE, lw=1.5, label="Tuned PSO")
        ax.set_xlabel("scored plans")
        ax.set_ylabel("mean cost of best plan (EUR)")
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
        ax.yaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
        ax.legend()
        save(fig, "convergence")

        fig, ax = plt.subplots(figsize=(3.4, 1.55))
        d = sorted(v["diff"])
        ax.bar(range(len(d)), d, width=0.8, color=[ORANGE if x < 0 else GREY for x in d])
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks([])
        ax.set_xlabel("100 test days, sorted")
        ax.set_ylabel("Tuned − Basic (EUR)")
        save(fig, "days")

        fig, ax = plt.subplots(figsize=(3.4, 1.85))
        off = n["frozen"][tuned]
        days = sorted({q for q, _ in off})
        on_m = [st.fmean(v["cost"][tuned][k] for k in off if k[0] == q) for q in days]
        off_m = [st.fmean(off[k] for k in off if k[0] == q) for q in days]
        for i, (a, b) in enumerate(zip(on_m, off_m)):
            ax.plot([i, i], [a, b], color="#b9c4ca", lw=1)
        ax.scatter(range(len(days)), on_m, s=14, color=ORANGE, label="with relinking", zorder=3)
        ax.scatter(range(len(days)), off_m, s=14, marker="s", color=GREY, label="relinking off", zorder=3)
        ax.set_xticks(range(0, len(days), 2), [q.rsplit("_", 1)[-1] for q in days[::2]], rotation=60, fontsize=7)
        ax.set_ylabel("mean cost (EUR)")
        ax.yaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
        ax.set_ylim(top=max(off_m) + 45)
        ax.legend(ncol=2, loc="upper center", columnspacing=1.2)
        save(fig, "learning")


# ---------------------------------------------------------------------------
# Content: (kind, ...) blocks with one small markup for both outputs
#   $...$ maths, *italic*, **bold**, [[key,key]] citation, {{fig:x}} reference
# ---------------------------------------------------------------------------
def content(n: dict) -> list[tuple]:
    v, vt, tuned, D = n["v"], n["vt"], n["tuned"], n["D"]
    ci, ct = v["ci"], vt["ci"]
    g, gb = gap(n, tuned), gap(n, TODAY)
    sep, soft = n["separate"], n["soft"]
    t40, t80, b80, t8040 = sep
    neg = lambda x: ("−" if x < 0 else "+") + f"{abs(x):.1f}"  # noqa: E731
    s3 = next(s for s in D["stages"] if s["id"] == "tune100_stage3")
    run = {r["name"]: r for r in s3["rows"]}
    other = next(m for m in run if m not in (tuned, TODAY))
    from scipy.stats import wilcoxon

    p_other = float(wilcoxon([a - b for a, b in zip(s3["day_means"][other], s3["day_means"][tuned])]).pvalue)
    sci = lambda p: "$" + f"{p:.1e}".replace("e-", r" \times 10^{-").replace("{-0", "{-") + "}$"  # noqa: E731
    runs = sum(s["finished_runs"] for s in D["stages"])
    sol, hist = n["plan"]["best_solution"], n["plan"]["history"]
    ot = n["plan"]["overtime_summary"]
    start_mean = st.fmean(v["start"].values())
    cur = v["curves"]
    cross = [x for x, a, b in zip(tp.CURVE_X, cur[tuned], cur[TODAY]) if a > b][-1]
    share = lambda m: f"{100 * v['parts'][m][2]:.1f}"  # noqa: E731
    cost = lambda m: list(v["cost"][m].values())  # noqa: E731
    from src.data_loader import load_problem

    data = load_problem(ROOT / "data" / "osm")
    litres = sum(t["distance_km"] * data.vehicles[int(t["vehicle_index"])].fuel_l_per_km for t in sol["trips"])
    with open(ROOT / "data" / "osm" / "orders.csv", encoding="utf-8") as f:
        orders = list(csv.DictReader(f))
    kg, m3 = sum(float(o["total_weight_kg"]) for o in orders), sum(float(o["total_volume_m3"]) for o in orders)
    service = float(data.loading.sum() + data.unloading.sum()) / 60

    return [
        ("abstract", f"We plan the daily furniture deliveries to 250 customers in Budapest with five vans of three types. Vans may drive several trips, overtime is paid double, and a 16-hour day and the van capacities must be kept. "
         f"We solve this with a discrete particle swarm: a particle is one order of all customers, a dynamic program cuts it into trips, and particles learn by copying one to four whole trips from their own best plan and from the best plan of the swarm. "
         f"No local search is applied to the best plan inside the loop. The settings were tuned on {sum(len(s['compared_days']) for s in D['stages'])} days ({runs:,} runs) and then tested once on {ci['n']} unused days with five seeds. "
         f"The tuned swarm costs {v['tuned']:,.1f} EUR per day, {-ci['mean']:.1f} EUR ({-100 * ci['mean'] / v['basic']:.1f} %) less than our swarm before tuning (95 % interval {-ci['high']:.1f} to {-ci['low']:.1f} EUR, cheaper on {ci['wins']} of {ci['n']} days). "
         f"With relinking switched off, the cost rises by {st.fmean(g):.1f} EUR per run on 20 of these days, in {sum(x > 0 for x in g)} of {len(g)} runs. An evaluator that uses no code of the solver confirmed all {n['judged']['plans']:,} plans of the test."),
        ("keywords", "particle swarm optimization, vehicle routing, path relinking, multiple trips, OpenStreetMap"),
        ("h1", "Introduction"),
        ("p", "Planning which van delivers to which customer, and in which order, is a vehicle routing problem (VRP) [[tan]]. In our course project the problem has a fixed, mixed fleet, several trips per van [[sahin]], paid overtime, and real directed roads. The project asks for a solution with swarm intelligence."),
        ("p", "Particle swarms have been used for the VRP for two decades [[reong]]. Two recent examples combine the swarm with a neighbourhood search: Islam et al. [[islam]] use variable neighbourhood search to bring solutions to local optima, and Wu et al. [[wu]] add a remove-and-reinsert search. Thammano and Rungwachira [[thammano]] combine an ant system with a sweep start, path relinking, and local search. "
              "Vidal [[vidal]] describes an open genetic search for the capacitated VRP that decodes giant tours with the Split algorithm. Holló-Szabó and Botzheim [[hollo]] treat the capacitated VRP with asymmetric distances and use variants of 2-opt, and Ben Ticha et al. [[benticha]] plan with travel times on the segments of a road network. Our solver is built from the same kinds of parts: a giant tour with Split, path relinking, 2-opt inside trips, a sweep as one of the start rules, and directed road data. Unlike [[islam,wu,thammano]], it applies no local search to the best plans inside the loop; its relinking move copies complete van trips, as cut by Split, and puts them at trip borders of the particle."),
        ("p", "Our first solver was a particle swarm with random keys and a local search in every round. Measuring one run on the main dataset showed a weakness: the swarm had improved the best plan by 1.03 EUR and the local search by 135.2 EUR. We therefore built a discrete swarm in which the particles have to find the improvement themselves. "
              "A comparison on 21 days with five seeds confirmed the difference: in the first solver the local search made 97.0 % of the improvement and the swarm step 2.9 %; in the new swarm, the swarm step made 93.1 %. It also showed a drawback: the new swarm (*Basic PSO* below) was 0.9 % more expensive. This paper describes the discrete swarm, how we tuned it, and a test on unused days."),
        ("p", "We report three things: (i) a swarm move that copies whole trips, so that a set of customers that fits one van stays together; (ii) tuning and testing on separate days, with rules written down before the results were evaluated; and (iii) a test with relinking switched off."),
        ("h1", "Problem"),
        ("h2", "Task and Rules"),
        ("p", f"One depot serves 250 customers in one day (Fig. {{{{fig:map}}}}). Table {{{{tab:fleet}}}} lists the vans. Every customer is visited exactly once, every trip starts and ends at the depot, and a van may drive several trips. Weight and cargo volume are hard limits. All vans start at 08:00 and must be back by 24:00. "
              "Loading and unloading are working time; time above 8 h per van and day is paid double. Three rules are soft; breaking them only adds a penalty in the search: using more than 90 % of the cargo volume, fewer than 10, or more than 50 customers on a trip."),
        ("table", "fleet", "Fleet: Payload, Volume, Fuel, Maintenance, Wage", ["Van", "No.", "kg", "m³", "L/100 km", "EUR/1,000 km", "EUR/h"],
         [["VW Caddy", "2", "680", "3.1", "5.35", "80", "12"], ["MB Sprinter", "2", "1,231", "10.5", "9.05", "120", "13"], ["MAN TGL", "1", "5,480", "42.7", "21.00", "250", "16"]]),
        ("fig", "map", "The 250 customers of the main dataset and the depot. Map data: OpenStreetMap contributors [[osm]]."),
        ("h2", "Data"),
        ("p", f"The 250 customers are drawn from 1,500 real addresses of Budapest. Orders are generated: one to four pieces of furniture per customer (probabilities 0.4, 0.3, 0.2, 0.1) from a cleaned list of 168 products with real sizes and weights. Loading an order takes 3 min plus 0.05 min/kg, unloading 5 min plus 0.05 min/kg. "
              f"In the main dataset the orders weigh {kg:,.0f} kg and fill {m3:.1f} m³, and loading and unloading alone take {service:.1f} h, more than five normal shifts. A *day* is the same 250 addresses with new orders from a new random seed."),
        ("p", "Distances and driving times come from the road network of OpenStreetMap [[osm]]. Dijkstra’s algorithm gives the fastest path between all pairs of addresses, with one-way streets, fixed speeds per road class (15 to 60 km/h), and speed limits where they are lower. Both the distance and the time matrix are asymmetric. Traffic is not modelled."),
        ("h2", "Objective"),
        ("p", "Let $D_r$ be the distance in km and $T_r$ the working time in minutes of trip $r$ (driving, loading, unloading). Van $k$ uses $f_k$ litres of fuel per km at price $p$ = 1.60 EUR, $m_k$ EUR of maintenance per 1,000 km, and has the hourly wage $w_k$. With the trips $R_k$ of van $k$, the shift $S$ = 480 min and the overtime factor $\\mu$ = 2, the real cost is"),
        ("eq", r"C=\sum_{k}\sum_{r\in R_k}\Big[\Big(f_k p+\frac{m_k}{1000}\Big)D_r+\frac{w_k T_r}{60}\Big]+\sum_{k}\frac{w_k(\mu-1)}{60}\,O_k",
         "<i>C</i> = Σ<sub><i>k</i></sub> Σ<sub><i>r</i>∈<i>R<sub>k</sub></i></sub> [(<i>f<sub>k</sub> p</i> + <i>m<sub>k</sub></i>/1000) <i>D<sub>r</sub></i> + <i>w<sub>k</sub>T<sub>r</sub></i>/60]<br>+ Σ<sub><i>k</i></sub> <i>w<sub>k</sub></i>(<i>μ</i>−1)<i>O<sub>k</sub></i>/60"),
        ("p", "with the overtime $O_k = max(0, T_k - S)$ and $T_k$ the sum of $T_r$ over the trips of van $k$. The search minimises $z = C + P$ with"),
        ("eq", r"\begin{aligned}P=&\sum_r\big[100\,(q_r-0.9\,V_k)^{+}+500\,(10-n_r)^{+}\\&+100\,(n_r-50)^{+}\big]+1000\,L\end{aligned}",
         "<i>P</i> = Σ<sub><i>r</i></sub> [100 (<i>q<sub>r</sub></i> − 0.9 <i>V<sub>k</sub></i>)<sup>+</sup> + 500 (10 − <i>n<sub>r</sub></i>)<sup>+</sup> <br>+ 100 (<i>n<sub>r</sub></i> − 50)<sup>+</sup>] + 1000 <i>L</i>"),
        ("p", "where $q_r$ and $n_r$ are the volume and the number of customers of a trip, $V_k$ the cargo volume of its van, $L$ the minutes after 24:00, and $x^{+}$ stands for $max(0, x)$. $P$ is never money; $C$ is reported separately. A plan is feasible if no hard rule is broken."),
        ("h1", "Method"),
        ("h2", "Particle and Scoring"),
        ("p", "A particle is a permutation of all customers (a giant tour) without trip borders, as in [[vidal]]. SCORE in Fig. {{fig:algorithm}} turns it into a plan. *Split* finds the cheapest way to cut the tour into consecutive trips by dynamic programming,"),
        ("eq", r"F(0)=0,\qquad F(j)=\min_{i<j}\{F(i)+g(i+1,j)\}", "<i>F</i>(0) = 0, &emsp; <i>F</i>(<i>j</i>) = min<sub><i>i</i>&lt;<i>j</i></sub> {<i>F</i>(<i>i</i>) + <i>g</i>(<i>i</i>+1, <i>j</i>)}"),
        ("p", "where $g$ is the cost of one trip with these customers, including the overtime of this trip and the soft penalties, on the cheapest van that can carry them. *Assign* then gives the trips to the five vans, biggest volume first, each to the van that makes the day cheapest, and moves or swaps trips between vans while the cost falls; here overtime is counted on the whole day of a van. "
              "Finally, one pass of 2-opt improves the order inside every trip, the trips are assigned again, and the cheaper plan is kept. Because the roads are directed, reversing a part of a trip also changes the cost of the legs inside it; prefix sums of both directions give the change in constant time."),
        ("h2", "Swarm Move"),
        ("p", "The swarm keeps the idea of particle swarms [[pso]] that every particle is guided by its own best and by the best of the swarm, with path relinking on permutations instead of velocities. In every step a particle (i) makes one random swap or insert with probability $\\omega$, (ii) relinks towards its own best with probability $min(1, c_1 r_1)$, "
              "and (iii) relinks towards the swarm best with probability $min(1, c_2 r_2)$, where $r_1$ and $r_2$ are uniform in [0, 1]. For $c$ = 2, each of the two relinking moves is applied in 75 % of the steps on average."),
        ("p", "*Relinking* copies one to four randomly chosen whole trips of the better plan. Each trip stays one block and is put at a border between two trips of the particle, as close as possible to its position in the better tour. All other customers keep their order, so the result is again a permutation. Basic PSO instead copies a random block of the better tour, which may start and end in the middle of a trip."),
        ("algorithm", "algorithm", "The solver. $m$ particles, budget $B$ scored plans."),
        ("h2", "Start and End"),
        ("p", "The start tours come from nearest neighbour, a polar sweep, two versions that put small orders first, and a randomised nearest neighbour; all but the first four tours get two to six random changes. The search stops after $B$ = 20,000 scored plans. A final polish of 150 random 2-opt, relocate and swap moves follows, each kept only if it is cheaper. It is counted separately from the swarm."),
        ("h1", "Experiments"),
        ("h2", "Protocol"),
        ("p", f"All settings get the same budget of 20,000 scored plans and the same five seeds on every day. We tuned four values: what is copied (five ways), the learning strength $c$ = $c_1$ = $c_2$, $\\omega$, and the number of particles $m$. Four rounds used separate days: 5 settings on 4 days that had already been used in earlier work, 14 settings on 8 new days, 7 settings on 12 new days, and 3 settings on 80 new days; 17 different settings and {runs:,} runs in total. "
              "The rule for the last round was fixed before its results: adopt the better finalist if it is cheaper than Basic PSO with Wilcoxon p < 0.05 over the 80 day means and a swarm share of at least 85 %. The plan of the rounds was changed twice while the first round was running, before its results were evaluated; the changes are dated in the repository. Both versions were run once on the 100 test days, after the decision; nothing was tuned on them."),
        ("p", f"We average the five seeds of a day first and treat days as the sample: 95 % intervals are Student t intervals over the day differences and p values come from the Wilcoxon signed-rank test. The *swarm share* is the part of the improvement over the best start plan that was found in the loop and not by the polish. On {len(v['heavy'])} test days and {len(vt['heavy'])} days of the last round a start plan breaks the 16-hour day and carries a penalty of thousands of euros; these days count in all cost comparisons, but not in the shares and in Fig. {{{{fig:convergence}}}}. "
              f"The runs used a laptop with an Intel Core i7-1165G7; several runs shared the processor, and the median run took {n['seconds']:.0f} s. The inner loops are compiled with Numba."),
        ("h2", "Tuning"),
        ("p", f"Table {{{{tab:tuning}}}} shows the last round. *Tuned PSO* copies one to four whole trips and uses $m$ = 80 particles instead of 40; $c$ = 2 and $\\omega$ = 0.2 stayed as in Basic PSO. It is {-ct['mean']:.1f} EUR per day cheaper and wins {ct['wins']} of {ct['n']} days (p = {sci(vt['p'])}). "
              f"The runner-up, which widens a random block to whole trips ($m$ = 80, $\\omega$ = 0.4), is {run[other]['objective'] - run[tuned]['objective']:.1f} EUR behind, which is not a clear difference (p = {p_other:.2f})."),
        ("table", "tuning", "Last Tuning Round (80 Days, 400 Runs Each)", ["Setting", "Mean EUR", "vs. Basic", "95 % interval", "Wins"],
         [["Basic PSO", f"{run[TODAY]['objective']:,.1f}", "–", "–", "–"]] + [[name, f"{run[m]['objective']:,.1f}", f"−{-run[m]['vs']['mean']:.1f}", f"−{-run[m]['vs']['low']:.1f} to −{-run[m]['vs']['high']:.1f}", f"{run[m]['vs']['wins']}/80"] for name, m in (("Runner-up", other), ("Tuned PSO", tuned))]),
        ("table", "separate", "The Two Changes Separately (Tuning Days)", ["Setting", "Days", "EUR", "95 % interval", "p"],
         [[s["name"], str(s["n"]), neg(s["mean"]), f"{neg(s['low'])} to {neg(s['high'])}", f"{s['p']:.3f}"] for s in sep]),
        ("p", f"Table {{{{tab:separate}}}} separates the two changes with runs of the second and third round; the first three rows are differences to Basic PSO. On the {t40['n']} days that both settings ran, whole trips alone ($m$ = 40) save {-t40['mean']:.1f} EUR, and doubling the particles saves only {-t8040['mean']:.1f} EUR more (p = {t8040['p']:.2f}). "
              f"Random blocks with $m$ = 80 were run on {b80['n']} days and are not cheaper than Basic PSO. This points to copying whole trips as the source of the saving. These are tuning days on which settings were also selected, so the sizes are less certain than in the final test."),
        ("h2", "Final Test"),
        ("p", f"Table {{{{tab:test}}}} and Fig. {{{{fig:days}}}} show the test on {ci['n']} unused days. Tuned PSO is {-ci['mean']:.1f} EUR ({-100 * ci['mean'] / v['basic']:.1f} %) cheaper than Basic PSO (95 % interval {-ci['high']:.1f} to {-ci['low']:.1f} EUR, p = {sci(v['p'])}), on {ci['wins']} of {ci['n']} days and with each of the five seeds. The worst day is {max(v['diff']):.1f} EUR more expensive, the best {-min(v['diff']):.1f} EUR cheaper. "
              f"The saving agrees with the {-ct['mean']:.1f} EUR of the last tuning round. Fig. {{{{fig:convergence}}}} shows that Tuned PSO is slower at first and overtakes Basic PSO after about {cross:,} scored plans. Against the best start plan ({start_mean:,.1f} EUR) the search saves {st.fmean(v['gain']):.1f} EUR ({100 * st.fmean(v['gain']) / start_mean:.1f} %) on average (over the {len(v['start'])} days without a penalised start plan). All {v['runs']:,} plans are feasible. The soft rules are not always kept: {soft[tuned]['volume_plans']} of {soft[tuned]['plans']} Tuned and {soft[TODAY]['volume_plans']} of {soft[TODAY]['plans']} Basic plans have at least one trip above 90 % of the cargo volume ({soft[tuned]['volume_trips']} of {soft[tuned]['trips']:,} and {soft[TODAY]['volume_trips']} of {soft[TODAY]['trips']:,} trips); no trip has fewer than 10 or more than 50 customers. The mean penalty, which is included in all costs, is {v['penalty']:.2f} EUR for Tuned PSO."),
        ("table", "test", "Final Test (100 Unused Days, 500 Runs Each)", ["", "Basic PSO", "Tuned PSO"],
         [["Mean (EUR)", f"{v['basic']:,.1f}", f"{v['tuned']:,.1f}"], ["Median (EUR)", f"{st.median(cost(TODAY)):,.1f}", f"{st.median(cost(tuned)):,.1f}"], ["Best / worst run (EUR)", f"{min(cost(TODAY)):,.1f} / {max(cost(TODAY)):,.1f}", f"{min(cost(tuned)):,.1f} / {max(cost(tuned)):,.1f}"],
          ["Days cheaper", f"{ci['n'] - ci['wins']}", f"{ci['wins']}"], ["Plans using the volume reserve", f"{soft[TODAY]['volume_plans']} / {soft[TODAY]['plans']}", f"{soft[tuned]['volume_plans']} / {soft[tuned]['plans']}"], ["Relinking off (EUR per run)", f"+{st.fmean(gb):.1f}", f"+{st.fmean(g):.1f}"]]),
        ("fig", "convergence", f"Mean cost of the best plan during the search on the test days ({ci['n'] - len(v['heavy'])} days, five seeds). The step at the end is the polish."),
        ("fig", "days", f"Difference between Tuned and Basic PSO on each test day (mean of five seeds). Tuned PSO is cheaper on {ci['wins']} days."),
        ("h2", "Effect of Relinking"),
        ("p", f"To see what relinking adds, we keep everything else and switch both relinking moves off, on the first 20 test days (Fig. {{{{fig:learning}}}}): the cost rises by {st.fmean(g):.1f} EUR per run on average ({min(g):.1f} to {max(g):.1f} EUR), in {sum(x > 0 for x in g)} of {len(g)} runs. "
              f"For Basic PSO it rises by {st.fmean(gb):.1f} EUR, in {sum(x > 0 for x in gb)} of {len(gb)} runs. The swarm share, {share(tuned)} % for Tuned and {share(TODAY)} % for Basic PSO, only says that little is left for the final polish: it includes the 2-opt and the assignment inside SCORE and does not measure the effect of relinking."),
        ("fig", "learning", "Tuned PSO with and without relinking on the first 20 test days (mean of five seeds)."),
        ("h2", "Verification"),
        ("p", f"The final test saved all {n['judged']['plans']:,} plans, {v['runs']:,} with and {n['judged']['plans'] - v['runs']:,} without relinking. A separate evaluator, which reads only the data files and uses no code of the solver, recomputed distance, load, time, cost and every rule. It agrees with the solver on all {n['judged']['plans'] - n['judged']['failed']:,} plans."),
        ("h2", "One Plan"),
        ("p", f"On the main dataset (seed 42) the cost falls from {float(hist[0]['best_score']):,.2f} EUR (best start plan) to {sol['true_cost_eur']:,.2f} EUR without penalty. The plan has {sol['n_trips']} trips with 10 to 34 customers, {sol['total_distance_km']:,.1f} km, {litres:.1f} litres of fuel, and {sol['total_time_min'] / 60:.1f} h of work. Its {ot['overtime_h']:.1f} h of overtime are exactly the work that does not fit into five shifts. Wages and the overtime premium are 85 % of the cost."),
        ("h1", "Limitations"),
        ("p", "All days use the same 250 addresses, so the results hold for this customer set. The orders are generated, wages and maintenance costs are assumptions, and fuel use does not depend on the load. Roads are static. The optimum of these days is not known, so we measure improvement and not the distance to the best plan. A comparison with other solvers is not part of this paper."),
        ("p", "Scoring contains local improvements inside the trips and between the vans, in all versions. With relinking off, a particle changes only with probability 0.2 per step, so most steps score an unchanged tour; the test shows what relinking adds to our algorithm, not how it compares with another search. A stricter control would copy from a random plan. Tuned PSO was not compared with our first solver on the same days. Both are left for future work."),
        ("h1", "Conclusion"),
        ("p", f"Copying whole trips instead of random blocks and using 80 instead of 40 particles made our discrete swarm {-ci['mean']:.1f} EUR per day ({-100 * ci['mean'] / v['basic']:.1f} %) cheaper on {ci['n']} unused days. The effect is small but consistent, and it is nearly the same as in the tuning. On the tuning days nearly all of the saving came from copying whole trips and not from the larger swarm. Without relinking, the plans are clearly more expensive, so the swarm does contribute to the result."),
        ("h1*", "Code and Data"),
        ("p", f"The code, the data, all runs and the plans of the test are available at {CODE}. Five simulated delivery days and the detailed reports can be seen at {SITE}."),
    ]


# ---------------------------------------------------------------------------
# Two outputs
# ---------------------------------------------------------------------------
GREEK = {r"\mu": "μ", r"\omega": "ω", r"\times": "×"}


def math_html(s: str) -> str:
    for a, b in GREEK.items():
        s = s.replace(a, b)
    s = html.escape(s).replace("max(", "@max@(").replace("min(", "@min@(").replace("-", "−")
    s = re.sub(r"([A-Za-zμω])_\{?(\w)\}?", r"<i>\1</i><sub>\2</sub>", s)
    s = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"(?<![\w<@/&])([A-Za-zμω])(?![\w>@;])", r"<i>\1</i>", s)
    return re.sub(r"<sub>([a-z])</sub>", r"<sub><i>\1</i></sub>", s.replace("@max@", "max").replace("@min@", "min"))


def to_html(s: str, refs: dict) -> str:
    parts = re.split(r"(\$[^$]+\$)", s)
    out = []
    for p in parts:
        if p.startswith("$"):
            out.append(math_html(p[1:-1]))
            continue
        p = html.escape(p, quote=False)
        p = re.sub(r"\{\{(\w+:\w+)\}\}", lambda m: refs[m[1]], p)
        p = re.sub(r" ?\[\[([\w,]+)\]\]", lambda m: " " + ", ".join(f"[{NUMBER[k]}]" for k in m[1].split(",")), p)
        p = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", p)
        p = re.sub(r"(https://[^\s<]*[^\s<.])", r'<a href="\1">\1</a>', p)
        p = re.sub(r"\b(Fig\.|Table) ", r"\1&nbsp;", p)
        out.append(re.sub(r"(\d) (km|h|s|min|kg|days|runs|litres)\b", r"\1&nbsp;\2", p.replace(" %", "&nbsp;%").replace(" EUR", "&nbsp;EUR")))
    return "".join(out)


def to_tex(s: str) -> str:
    parts = re.split(r"(\$[^$]+\$)", s)
    out = []
    for p in parts:
        if p.startswith("$"):
            out.append(p.replace("max(", r"\max(").replace("min(", r"\min("))
            continue
        p = re.sub(r"(https://[^\s]*[^\s.])", lambda m: "@@" + m[1] + "@@", p)
        for a, b in (("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("–", "--"), ("“", "``"), ("”", "''"), ("’", "'"), ("−", "$-$"), ("³", "$^3$"), ("∗", r"$\ast$"), ("<", "$<$"), (" EUR", "~EUR"), (" \\%", r"~\%")):
            p = p.replace(a, b)
        p = re.sub(r" ?\{\{(\w+:\w+)\}\}", r"~\\ref{\1}", p)
        p = re.sub(r" ?\[\[([\w,]+)\]\]", r"~\\cite{\1}", p)
        p = re.sub(r"\*([^*]+)\*", r"\\emph{\1}", p)
        p = re.sub(r"@@(.+?)@@", r"\\url{\1}", p)
        out.append(p)
    return "".join(out)


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]
CSS = """@page{size:A4;margin:19mm 15mm 20mm}*{box-sizing:border-box}
body{margin:0;font:9.8pt/1.2 "Times New Roman",Times,serif;color:#000;background:#fff}
@media screen{body{max-width:210mm;margin:0 auto;padding:19mm 15mm}}
h1{font-size:22pt;font-weight:400;line-height:1.12;text-align:center;margin:0 4mm 5mm;text-wrap:balance}.au{text-align:center;font-size:11pt;margin-bottom:7mm}.au i{font-size:10pt}
main{column-count:2;column-gap:5.5mm;text-align:justify;hyphens:auto}p{margin:0;text-indent:3.5mm}
.abs,.key{font-weight:700;font-size:9pt;line-height:1.16;text-indent:3.5mm;margin-bottom:2mm}h2{font-size:9.8pt;font-weight:400;font-variant:small-caps;text-align:center;margin:3.2mm 0 1.4mm;break-after:avoid}
h3{font-size:9.8pt;font-weight:400;font-style:italic;margin:2.2mm 0 1mm;break-after:avoid}figure{margin:2.5mm 0;break-inside:avoid}figure img{display:block;width:100%}figure.map img{width:76%;margin:0 auto}figcaption{font-size:8pt;line-height:1.15;margin-top:1.2mm}
table{width:100%;border-collapse:collapse;font-size:8pt;margin-top:1mm;border-top:1pt solid #000;border-bottom:1pt solid #000}th,td{padding:.5mm 1mm;text-align:center}th:first-child,td:first-child{text-align:left}th{font-weight:400;border-bottom:.5pt solid #000}
.tab{break-inside:avoid;margin:2.5mm 0}.cap{text-align:center;font-size:8pt;font-variant:small-caps;text-indent:0}
.eq{display:flex;justify-content:center;align-items:center;gap:2mm;margin:1.6mm 0;text-align:center;break-inside:avoid;font-size:9.4pt}.eq span:last-child{margin-left:auto}.eq span:first-child{margin-left:auto}
pre{font:7.3pt/1.25 Consolas,monospace;margin:0;padding:1.2mm 0;border-top:1pt solid #000;border-bottom:1pt solid #000;white-space:pre;text-align:left}
ol{list-style:none;margin:0;padding:0;font-size:8pt;line-height:1.15}ol li{break-inside:avoid;padding-left:6mm;text-indent:-6mm;margin-bottom:.7mm}ol li b{display:inline-block;width:6mm;text-indent:0;font-weight:400}a{color:inherit;text-decoration:none;overflow-wrap:anywhere}.eq+p,.eq+figure+p{text-indent:0}p.left{text-align:left}"""


def render_html(blocks: list[tuple]) -> str:
    refs, figs, tabs = {}, 0, 0
    for b in blocks:
        if b[0] in ("fig", "algorithm"):
            figs += 1
            refs[f"fig:{b[1]}"] = str(figs)
        elif b[0] == "table":
            tabs += 1
            refs[f"tab:{b[1]}"] = ROMAN[tabs - 1]
    out, h1, h2, eq = [], 0, 0, 0
    for b in blocks:
        k = b[0]
        if k == "abstract":
            out.append(f'<p class="abs"><i>Abstract</i>—{to_html(b[1], refs)}</p>')
        elif k == "keywords":
            out.append(f'<p class="key"><i>Index Terms</i>—{b[1]}</p>')
        elif k == "h1":
            h1, h2 = h1 + 1, 0
            out.append(f"<h2>{ROMAN[h1 - 1]}. {b[1]}</h2>")
        elif k == "h1*":
            out.append(f"<h2>{b[1]}</h2>")
        elif k == "h2":
            h2 += 1
            out.append(f"<h3>{'ABCDEFGH'[h2 - 1]}. {b[1]}</h3>")
        elif k == "p":
            out.append(f"<p{' class=left' if 'https' in b[1] else ''}>{to_html(b[1], refs)}</p>")
        elif k == "eq":
            eq += 1
            out.append(f'<div class="eq"><span>{b[2]}</span><span>({eq})</span></div>')
        elif k == "fig":
            out.append(f'<figure class="{b[1]}"><img src="figures/{b[1]}.png" alt=""><figcaption>Fig. {refs["fig:" + b[1]]}. {to_html(b[2], refs)}</figcaption></figure>')
        elif k == "algorithm":
            out.append(f'<figure><pre>{html.escape(ALGORITHM)}</pre><figcaption>Fig. {refs["fig:" + b[1]]}. {to_html(b[2], refs)}</figcaption></figure>')
        elif k == "table":
            out.append(f'<div class="tab"><p class="cap">TABLE {refs["tab:" + b[1]]}<br>{b[2]}</p><table><tr>' + "".join(f"<th>{to_html(h, refs)}</th>" for h in b[3]) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{to_html(c, refs)}</td>" for c in r) + "</tr>" for r in b[4]) + "</table></div>")
    out.append("<h2>References</h2><ol>" + "".join(f"<li><b>[{i}]</b>{to_html(t, refs)}</li>" for i, (_, t) in enumerate(REFS, 1)) + "</ol>")
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(TITLE)}</title><style>{CSS}</style></head><body><h1>{html.escape(TITLE).replace("-", "&#8209;")}</h1>'
            f'<div class="au">{" and ".join(AUTHORS)}<br><i>{PLACE}</i></div><main>{"".join(out)}</main></body></html>')


def render_tex(blocks: list[tuple]) -> str:
    out = [r"\documentclass[conference,a4paper]{IEEEtran}", r"\usepackage[utf8]{inputenc}", r"\usepackage[T1]{fontenc}", r"\usepackage{amsmath,graphicx,cite,url}", r"\begin{document}",
           rf"\title{{{TITLE}}}", r"\author{\IEEEauthorblockN{" + " and ".join(AUTHORS) + r"}\IEEEauthorblockA{\textit{" + PLACE + "}}}", r"\maketitle"]
    for b in blocks:
        k = b[0]
        if k == "abstract":
            out.append("\\begin{abstract}\n" + to_tex(b[1]) + "\n\\end{abstract}")
        elif k == "keywords":
            out.append("\\begin{IEEEkeywords}\n" + b[1] + "\n\\end{IEEEkeywords}")
        elif k in ("h1", "h1*", "h2"):
            out.append({"h1": r"\section", "h1*": r"\section*", "h2": r"\subsection"}[k] + "{" + b[1] + "}")
        elif k == "p":
            out.append(to_tex(b[1]) + "\n")
        elif k == "eq":
            out.append("\\begin{equation}\n" + (r"\resizebox{0.9\columnwidth}{!}{$\displaystyle " + b[1] + "$}" if len(b[1]) > 100 and "aligned" not in b[1] else b[1]) + "\n\\end{equation}")
        elif k == "fig":
            width = "0.8" if b[1] == "map" else "1"
            out.append(f"\\begin{{figure}}[t]\\centering\\includegraphics[width={width}\\columnwidth]{{figures/{b[1]}.pdf}}\\caption{{{to_tex(b[2])}}}\\label{{fig:{b[1]}}}\\end{{figure}}")
        elif k == "algorithm":
            out.append("\\begin{figure}[t]\n\\footnotesize\n\\begin{verbatim}\n" + ALGORITHM + "\n\\end{verbatim}\n" + f"\\caption{{{to_tex(b[2])}}}\\label{{fig:{b[1]}}}\n\\end{{figure}}")
        elif k == "table":
            out.append(f"\\begin{{table}}[t]\\caption{{{to_tex(b[2])}}}\\label{{tab:{b[1]}}}\\centering\\footnotesize\n\\begin{{tabular}}{{l{'c' * (len(b[3]) - 1)}}}\\hline\n"
                       + " & ".join(to_tex(h) for h in b[3]) + " \\\\ \\hline\n" + "".join(" & ".join(to_tex(c) for c in r) + " \\\\\n" for r in b[4]) + "\\hline\\end{tabular}\\end{table}")
    out.append("\\begin{thebibliography}{99}\n" + "\n".join(f"\\bibitem{{{k}}} {to_tex(t)}" for k, t in REFS) + "\n\\end{thebibliography}\n\\end{document}\n")
    return "\n\n".join(out)


def build(out: Path = OUT) -> Path:
    n = numbers()
    figures(n, out / "figures")
    blocks = content(n)
    (out / "paper.html").write_text(render_html(blocks), encoding="utf-8")
    (out / "paper.tex").write_text(render_tex(blocks), encoding="utf-8")
    return out


def browser() -> Path | None:
    """Edge or Chrome on this computer."""
    import os

    roots = [os.environ.get(k) for k in ("ProgramFiles(x86)", "ProgramFiles")]
    return next((p for r in roots if r for p in (Path(r) / "Microsoft/Edge/Application/msedge.exe", Path(r) / "Google/Chrome/Application/chrome.exe") if p.exists()), None)


def pdf(out: Path = OUT) -> Path | None:
    """Print the page with Edge or Chrome; None without a browser."""
    import subprocess
    import tempfile

    exe = browser()
    if exe is None:
        return None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        subprocess.run([str(exe), "--headless", "--disable-gpu", f"--user-data-dir={tmp}", "--no-pdf-header-footer", f"--print-to-pdf={out / 'paper.pdf'}", (out / "paper.html").as_uri()],
                       check=True, capture_output=True, timeout=120)
    return out / "paper.pdf"


if __name__ == "__main__":
    print(build() / "paper.html")
    print(pdf() or "no browser found: print paper.html to PDF yourself")
