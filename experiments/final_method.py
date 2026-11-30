"""Architecture, work flow, flow chart and pseudocode (experiments/final_report.py).

The pseudocode follows ``src/pso_discrete.py`` (swarm) and ``src/decoder.py``
(scoring) line by line, with the default settings (Tuned PSO).
"""

from __future__ import annotations

import html

from experiments import final_charts as fc

WHITE, SWARM, CORE, OUT = "#fcfdfd", "#fdf1ea", "#e6eef0", "#eef3ea"


def architecture() -> str:
    layers = [("Data", [("generators", ["data/base/generators"], WHITE), ("road pool", ["OpenStreetMap, Dijkstra"], WHITE), ("dataset files", ["CSV and params.json"], WHITE), ("data_loader.py", ["the only CSV reader"], CORE)]),
              ("Core", [("cost.py", ["time, cost, penalty"], CORE), ("decoder.py", ["Split, vans, check"], CORE), ("kernels.py", ["fast compiled loops"], CORE), ("trip 2-opt", ["in pso.py"], CORE)]),
              ("Optimiser", [("start plans", ["simple rules, in pso.py"], WHITE), ("pso_discrete.py", ["the swarm"], SWARM), ("final polish", ["once, after the swarm"], WHITE), ("main.py", ["one command for all"], WHITE)]),
              ("Output", [("report.py, map", ["report of the day"], OUT), ("delivery_sim.py", ["simulated delivery day"], OUT), ("evaluator", ["no code of the solver"], OUT), ("final report", ["these pages"], OUT)])]
    items: list = []
    for i, (name, parts) in enumerate(layers):
        y = 8 + 142 * i
        items.append((0, y, 1000, 104, name, [], "#f0f4f5"))
        items += [(128 + 217 * k, y + 14, 203, 76, t, ls, color) for k, (t, ls, color) in enumerate(parts)]
    gap = lambda i: 8 + 142 * i + 104  # noqa: E731
    arrows = [(560, gap(0) + 2, 560, gap(0) + 36), (545, gap(1) + 36, 545, gap(1) + 2), (575, gap(1) + 2, 575, gap(1) + 36), (560, gap(2) + 2, 560, gap(2) + 36)]
    notes = [fc.text(572, gap(0) + 24, "problem data", size=13), fc.text(535, gap(1) + 24, "tour", "end", 13), fc.text(587, gap(1) + 24, "scored plan", size=13), fc.text(572, gap(2) + 24, "best plan", size=13)]
    return fc.boxes(items, arrows, 8 + 142 * 3 + 112, "Architecture").replace("</svg>", "".join(notes) + "</svg>")


def work_flow() -> str:
    step = [("1 Understand", ["rules of the course,", "cost and constraints"], WHITE), ("2 Generate data", ["addresses, furniture,", "orders, fleet"], WHITE), ("3 Real roads", ["OpenStreetMap, checked", "with the GA team data"], WHITE), ("4 First solver", ["random keys and", "local search"], WHITE),
            ("5 Review", ["who makes the", "improvement?"], CORE), ("6 New swarm", ["discrete PSO with", "path relinking"], SWARM), ("7 Compare", ["several kinds of", "swarm"], CORE), ("8 Tune", ["17 settings,", "104 days"], SWARM),
            ("9 Final test", ["100 unused days,", "used once"], SWARM), ("10 Verify", ["independent evaluator,", "automatic tests"], CORE), ("11 Report", ["these pages, street", "map, simulator"], OUT)]
    lanes = ["Prepare", "Develop", "Prove"]
    items: list = [(0, 8 + 138 * i, 1000, 118, name, [], "#f0f4f5") for i, name in enumerate(lanes)]
    arrows: list = []
    place = lambda i: (112 + 222 * (i % 4), 22 + 138 * (i // 4))  # noqa: E731
    for i, (name, lines, color) in enumerate(step):
        x, y = place(i)
        items.append((x, y, 200, 90, name, lines, color))
        if i + 1 < len(step):
            if i % 4 < 3:
                arrows.append((x + 200, y + 45, x + 220, y + 45))
            else:
                nx, ny = place(i + 1)
                arrows.append([(x + 100, y + 90), (x + 100, y + 114), (nx + 100, y + 114), (nx + 100, ny - 2)])
    body = fc.boxes(items, [], 8 + 138 * 3, "Work flow")
    return body.replace("</svg>", "".join(fc.elbow(list(a) if isinstance(a, list) else [(a[0], a[1]), (a[2], a[3])]) for a in arrows) + "</svg>")


def flow_chart() -> str:
    """The solver from the first to the last step, with its two questions."""
    cx, w = 380, 400
    box = lambda y, h, title, lines, color: (cx - w / 2, y, w, h, title, lines, color)  # noqa: E731
    items = [box(10, 52, "Read the data", [], CORE), box(92, 72, "Build 80 start plans and score them", ["nearest neighbour, sweep, volume-aware rules, shuffled"], WHITE),
             box(194, 72, "Remember the best plans", ["own best of every particle, best of the swarm"], SWARM), box(296, 52, "Take the next particle", [], WHITE),
             box(378, 72, "Random change", ["chance 20 %: one swap or insert"], SWARM), box(480, 72, "Learn from the own best plan", ["chance 75 % on average: copy 1 to 4 whole trips"], SWARM),
             box(582, 72, "Learn from the best plan of the swarm", ["chance 75 % on average: copy 1 to 4 whole trips"], SWARM),
             box(684, 72, "Score the new plan", ["Split, choose vans, 2-opt inside each trip"], CORE), box(1010, 72, "Final polish, once", ["150 local moves, 2-opt, score again"], WHITE),
             box(1112, 52, "Best plan that keeps all hard rules", [], OUT),
             (680, 778, 300, 72, "Update the memory", ["own best plan, best plan of the swarm"], SWARM)]
    ys = [(62, 90), (164, 192), (266, 294), (348, 376), (450, 478), (552, 580), (654, 682), (756, 780), (1082, 1110)]
    arrows = [(cx, a, cx, b) for a, b in ys] + [(cx, 848, cx, 880), (cx, 948, cx, 1008)]
    body = fc.boxes(items, arrows, 1180, "Flow chart of the solver")

    def diamond(y: float, label: str) -> str:
        return (f'<path d="M{cx},{y} l170,34 l-170,34 l-170,-34 z" fill="#fff8e2" stroke="{fc.LINE}" stroke-width="1.5"/>' + fc.text(cx, y + 39, label, "middle", 14, fc.INK, True))

    def way(d: str) -> str:
        return f'<path d="{d}" fill="none" stroke="{fc.SOFT}" stroke-width="1.8" marker-end="url(#ar)"/>'

    extra = [diamond(780, "cheaper than a best plan?"), diamond(880, "20,000 plans scored?"),
             way(f"M{cx + 170},814 H678"), fc.text(cx + 190, 806, "yes"), way(f"M830,850 V914 H{cx + 172}"), fc.text(cx + 10, 868, "no"),
             way(f"M{cx - 170},914 H60 V322 H{cx - w / 2 - 2}"), fc.text(cx - 178, 906, "no: next particle", "end"), fc.text(cx + 10, 982, "yes"),
             fc.text(640, 420, "Orange: the swarm", size=14), fc.text(640, 442, "Blue: rules and scoring", size=14)]
    return body.replace("</svg>", "".join(extra) + "</svg>")


CODE = {
    "Main loop": """SOLVE(data, swarm = 80, budget = 20000, omega = 0.2, c1 = c2 = 2)
    for i = 1 .. swarm:                              # start plans
        x[i]     = START_TOUR(i)                     # simple rules, most of them shuffled a little
        plan[i]  = SCORE(x[i])
        pbest[i] = plan[i]
    gbest = the cheapest pbest

    while scored plans < budget:
        for i = 1 .. swarm:                          # one round
            if random() < omega:          x[i] = MUTATE(x[i])
            if random() < c1 * random():  x[i] = RELINK(x[i], pbest[i])
            if random() < c2 * random():  x[i] = RELINK(x[i], gbest)
            plan[i] = SCORE(x[i])
            if cost(plan[i]) < cost(pbest[i]):  pbest[i] = plan[i]
            if cost(plan[i]) < cost(gbest):     gbest    = plan[i]     # known at once to all others

    gbest = POLISH(gbest, 150 moves)                 # only once, after the swarm
    return the cheapest plan that keeps all hard rules""",
    "Copying whole trips": """RELINK(x, better)
    k = random number from 1 to min(4, number of trips in better)
    for each of k different random trips T of better:
        s    = place where T starts in the tour of better
        rest = x without the customers of T          # their order stays
        x    = rest with T put in as one piece, at the border between two trips that is nearest to s
    return x                                         # every customer is still in it once

MUTATE(x)
    choose two different places i and j
    half of the time:  swap the customers at i and j
    otherwise:         take the customer at i out and insert it at j""",
    "Scoring one tour": """SCORE(tour)
    trips = SPLIT(tour)                              # best way to cut this tour
    plan  = ASSIGN(trips)
    better = 2-opt inside every trip, then ASSIGN again
    return the cheaper one of plan and better

SPLIT(tour)
    F[0] = 0;  F[j] = infinity for j = 1 .. n
    for i = 0 .. n-1:
        for j = i+1 .. min(n, i + longest trip):
            g = min over the vans that can carry customers i+1 .. j of
                (fuel + maintenance + wage + overtime of this trip + soft penalties)
            if F[i] + g < F[j]:  F[j] = F[i] + g;  from[j] = i
    walk back from n along from[] and return the trips

ASSIGN(trips)
    for each trip, the biggest volume first:
        give it to the van that makes the day cheapest (capacity, overtime, end of the day)
    move trips to other vans or swap them while the cost falls
    return the plan with real cost + penalty""",
    "Final polish": """POLISH(plan, moves)
    repeat moves times:
        choose a customer and one of its near neighbours
        try a 2-opt, a relocation or a swap of the two in the tour
        keep the new tour only if SCORE is cheaper
    2-opt inside every trip, then SCORE the tour once more with the full decoder
    return the cheapest plan seen""",
}


def code(title: str, about: str) -> str:
    return (f'<section class="fig"><h3>{title}</h3><p class="read">{about}</p><pre style="background:var(--wash);border-radius:8px;padding:16px 18px;margin:0;overflow-x:auto;'
            f'font:14.5px/1.6 Consolas,ui-monospace,monospace">{html.escape(CODE[title])}</pre></section>')


def body(fig) -> list[str]:
    return [
        '<h2 id="architecture">Architecture</h2>',
        fig("The parts of the program", architecture(), "From top to bottom: data, rules and scoring, optimiser, output. The optimiser sends a tour to the core and gets a scored plan back.",
            "Only one module reads the files and inside the solver only the core knows the rules, so every method is judged in the same way. The evaluator is separate on purpose: it checks the saved plans without any code of the solver."),
        '<h2 id="workflow">Work flow of the project</h2>',
        fig("From the task to the result", work_flow(), "The order in which we worked, in three phases. Orange: the swarm. Blue: steps that check the work.",
            "The review in step 5 changed the direction: the first solver was driven by local search, so we built a new swarm. The test days were used only once, after all decisions."),
        '<h2 id="method">The algorithm</h2>',
        fig("Flow chart", flow_chart(), "Discrete particle swarm with path relinking. A particle is one order of all 250 customers (a big tour). After all 80 particles a new round starts.",
            "Only the orange steps are the swarm. There is no local search on the best plan inside the loop, so an improvement has to come from moving, learning and scoring."),
        '<h2 id="code">Pseudocode</h2>',
        code("Main loop", "One run. <code>random()</code> is a new number between 0 and 1 each time, <code>cost</code> is real cost plus penalty."),
        code("Copying whole trips", "The two moves of a particle."),
        code("Scoring one tour", "Turns an order of 250 customers into a plan with vans, times and costs."),
        code("Final polish", "A short clean-up. It is not part of the swarm and is counted separately."),
    ]
