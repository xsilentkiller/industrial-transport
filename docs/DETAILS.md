# Furniture Delivery Optimiser: all details

The short version is the [README](../README.md). Paths below are relative to the project folder.

A Python implementation of a **Split-based discrete particle swarm optimiser
(PSO) with path relinking** for a 250-customer furniture delivery problem in
Budapest. The swarm does the search: there is no local search on the global
best inside the loop. The earlier Split-based memetic random-key PSO is kept
unchanged as the comparison method (`--method memetic`).

The same 250 customers and orders exist in three versions under `data/`, which
differ only in how distance and travel time are measured:

| Folder | Distances | Role |
|---|---|---|
| `data/osm/` | **our own real-road matrices** built from OpenStreetMap | **default** for `main.py` |
| `data/road_ga/` | the GA team's real-road matrices | shared reference with the GA team |
| `data/base/` | straight line × 1.3 | original model + source data (address pool, furniture, generators) |

The solver reads the dataset files once. Each particle is a giant tour (an
order of the 250 customers); a Split dynamic program cuts it into trips and the
trips are assigned to the mixed fleet. Particles learn from their own best tour
and from the best tour of the swarm. Infeasible candidates are never repaired:
their true EUR cost and a proportional penalty are stored separately.

---

## Quick start

Requirements: Python 3.10+, NumPy, Matplotlib and Numba
(`pip install -r requirements.txt`; `osmium` only to rebuild the OSM road
data, see below).  Numba compiles the solver's inner loops (Split DP,
trip-to-vehicle assignment, 2-opt) in `src/kernels.py`: a PSO run is about
18x faster with identical results (`tests/test_kernels.py` compares every
kernel with the original Python code).  The first run after installing
compiles the kernels (a few seconds); the machine code is then cached in
`src/__pycache__/`.  Without Numba the same code runs as plain Python, much
slower.

`main.py` is the single entry point:

```powershell
# Full run on data/osm (the default): decoder checks + PSO + street geometry + report
python main.py
# another dataset
python main.py --dataset data/base        # straight-line
python main.py --dataset data/road_ga     # GA team's road matrices
python main.py --dataset instances_osm/road_tuning/road_tune_7001

python main.py --mode decoder     # decoder checks only (first 20, full 250, timing)
python main.py --mode pso         # PSO + street geometry + report
python main.py --mode report      # rebuild the report from output/best_solution.json
python main.py --mode road-data   # rebuild data/osm from OpenStreetMap (see below)

# All tests at once, with a per-file summary (what each file checks, which data)
python run_tests.py               # add -v to list every test
python main.py --mode tests       # the same
```

Useful options:

```powershell
python main.py --mode pso --swarm 80 --evaluations 20000 --seed 42   # the defaults
python main.py --mode pso --time-limit 60
python main.py --mode pso --method memetic        # the memetic random-key PSO instead
python main.py --mode pso --method memetic --swarm 30 --iterations 120   # its own options
python main.py --mode pso --no-geometry           # map with straight lines (no OSM extract needed)
python main.py --not-home 0.05 --refused 0.02 --sim-seed 42 --sim-days 1000   # delivery outcomes (defaults)
python main.py --no-sim                           # skip the delivery-outcome simulation
python main.py --mode report --input output/best_solution.json --report-dir somewhere/report
```

**`output/` always holds the latest run only** (any dataset; the next run
replaces it; `--output-dir` picks another folder):

```text
output/
  best_solution.json     the plan; its "dataset" field says which dataset it was
  route_geometry.json    road datasets only: street geometry of the routes
  report/                report.html, route_map.html, PNG charts, CSV tables
```

`best_solution.json` holds the trip list, per-trip metrics, fleet totals, PSO
configuration, runtime, and search history. `report/report.html` is a single
self-contained HTML file with embedded charts. On a road dataset `main.py`
also computes `route_geometry.json` when `cache/budapest_osm.json` exists, so
the map follows the streets. To keep a result, copy `output/` or run with
`--output-dir` elsewhere.

---

## Real road network (with the GA team)

`data/road_ga/` is the same 250-customer dataset on **real Budapest roads**:
directed road distances and driving times taken from the GA team's
OpenStreetMap graph (`data/shared_pso_250_road.json` in
huyuxuan028/transport-algorithms, sha256 `6d794dff…`). In road mode a leg's
driving time is the road time (same for every vehicle) and fuel/maintenance
are paid on road km. The road benchmark keeps the brief's **250 customers**
and the 5-vehicle fleet, with the **shared 16-hour workday** of the GA team
(start 08:00, back at the depot by 24:00, first 8 h at the normal wage, the
rest at 2x): on roads, 250 customers do not fit the 08:00-23:00 window with
this fleet. All other rules are unchanged.

```powershell
# solve on the GA matrices (routes drawn along streets if cache/budapest_osm.json exists)
python main.py --dataset data/road_ga

# road benchmark instances (250 customers, orders vary by seed)
python -m experiments.make_road_instances --set all            # from data/road_ga
python -m experiments.make_road_instances --set all --check    # verify against the manifest

# re-import (only if the GA team publishes a new road file; the old one is gone)
python -m experiments.import_road --source ..\transport-algorithms\data\shared_pso_250_road.json
```

Our evaluator reproduces the GA validator's cost of the shared reference plan
exactly (1,472.0597 EUR, `tests/test_road.py`).

### Own road data from OSM (`data/osm/`, the default)

`data/osm/` is built here, without the GA team's file: the road network is
taken from OpenStreetMap, **all 1500 addresses** of
`data/base/places_pool.csv` are routed once (a "pool"), and a dataset is a
slice of that pool (no re-routing). Same road classes, speeds, one-way rules
and time-shortest Dijkstra as the GA team. **The routed pool is committed in
`data/osm_pool/`** (1,501 × 1,501 directed km and minutes, 30 MB; see its
README), so a new road dataset needs neither the map file nor the routing:
`python -m experiments.make_osm_dataset --out data/osm_s9 --seed 9`. Only the
raw map and the OSM extract are cached in `cache/` (not committed).

```powershell
# once: the Geofabrik Hungary map file (316 MB) and pyosmium
pip install osmium
curl.exe -L -o cache\geofabrik\hungary-latest.osm.pbf https://download.geofabrik.de/europe/hungary-latest.osm.pbf

# OSM extract -> routed pool (~3 min on 7 workers) -> data/osm/ ; cached steps are skipped
python main.py --mode road-data                    # --rebuild-pool to route again
```

The same steps one by one (more options):

```powershell
python -m experiments.osm_from_geofabrik           # map file -> cache/budapest_osm.json (~20 s)
python -m experiments.build_road_pool [--download] # route the pool; --download = Overpass tiles instead
python -m experiments.make_osm_dataset --out data/osm                       # same customers/orders as data/base
python -m experiments.make_osm_dataset --out data/osm_s9 --customers 250 --seed 9   # other customers
python -m experiments.make_road_instances --road-dir data/osm --set road_tuning --out instances_osm
```

Checks (Geofabrik extract of 25 Nov 2026, all in `tests/test_road.py::TestOsmData`):

* all 251 locations snap to the same OSM road vertex as the GA data;
* 97.7 % of the km and 99.1 % of the minutes agree with the GA matrices within
  0.1 % (mean difference 0.01 %); the rest are OSM edits since the GA snapshot;
* every customer fits the largest vehicle and can be served alone in the day;
* a PSO solution draws 269/269 legs exactly on the cost matrix.

Pool places that snap more than 150 m from a road or have a depot round trip
over 180 min are excluded (3 of 1500; listed in `data/osm_pool/pool_meta.json`).
`make_osm_dataset` refuses to finish (no `params.json`) unless every order fits
the largest vehicle and every customer can be served alone inside the day.

`cache/budapest_osm.json` (42 MB) is the exact map snapshot all `data/osm`
numbers come from; it is not in git, so keep a copy of it.

---

## Data loading

`src/data_loader.py` is the **only module that opens a CSV file**. It reads the
following files once and returns plain NumPy arrays and small dataclasses via
`ProblemData`:

| File | Contents used |
|---|---|
| `params.json` | shift length, overtime multiplier, fuel price, free-volume ratio, trip limits |
| `vehicles.csv` | capacity, speed, fuel use, wage, maintenance |
| `locations.csv` | depot and customer coordinates |
| `orders.csv` | weight, volume, loading and unloading time per customer |
| `distances.csv` | straight-line datasets: 251 × 251 symmetric distance matrix in km |
| `road_distance_km.csv`, `road_duration_min.csv` | road datasets (`"distance_source": "road"`): directed 251 × 251 km and minutes |
| `road_meta.json` | road datasets: OSM vertex of every location (for the street map), source, checks |
| `furniture_clean.csv` | item table used to validate each order's weight and volume |

Index `0` is the depot; customers are `1..250`, matching `location_id` in the
dataset. `load_problem()` validates the matrix shape (symmetry for straight-line,
finite and non-negative for road), the location numbering, and every order
against the furniture table before returning.

---

## Model assumptions

### Fleet and working day

The fleet is fixed: two VW Caddy vans, two Mercedes Sprinter vans, and one MAN
TGL truck. Every vehicle may perform several trips in one day, and every trip
starts and ends at the depot.

| Vehicle | Type | Weight cap | Raw volume | Usable volume (10% free) | Avg. speed | Wage |
|---|---|---:|---:|---:|---:|---:|
| 1, 2 | Caddy | 680 kg | 3.10 m³ | 2.79 m³ | 50 km/h | 12 EUR/h |
| 3, 4 | Sprinter | 1,231 kg | 10.50 m³ | 9.45 m³ | 48 km/h | 13 EUR/h |
| 5 | MAN TGL | 5,480 kg | 42.70 m³ | 38.43 m³ | 40 km/h | 16 EUR/h |

The 8-hour shift applies **per vehicle-day**, not per trip:

- Overtime is allowed and paid at the `overtime_multiplier` (2.0).
- There is **no penalty for exceeding the shift**; overtime is a real cost.
- The overtime premium is charged once on the vehicle's total day time, not
  separately on each trip.
- Loading at the depot and unloading at the customer both count as work time.

### Trip time

For an ordered customer sequence `c1..ck`:

```text
distance = d(0,c1) + d(c1,c2) + ... + d(ck,0)
driving  = distance / avg_speed * 60          (straight-line datasets)
driving  = t(0,c1) + ... + t(ck,0)            (road datasets: road minutes, same for every vehicle)
service  = sum(loading_i) + sum(unloading_i)
total    = driving + service
```

On road data `d` and `t` are directed (one-way streets), so the order of a trip matters.

### Trip cost

```text
fuel         = distance * fuel_l_per_km * fuel_price_per_l
maintenance  = distance * maintenance_per_1000km / 1000
wage_base    = total / 60 * wage_per_h
base_cost    = fuel + maintenance + wage_base

vehicle OT   = max(0, vehicle_day_total - 480 min)
OT premium   = vehicle_OT / 60 * wage_per_h * (overtime_multiplier - 1)

solution cost = sum(trip base_cost) + sum(vehicle OT premium)
```

`TripPlan.cost_eur` is the **standalone** cost of one trip:
`base_cost + trip-level overtime premium`. Because overtime is a vehicle-day
concept, a trip's standalone cost can differ from its contribution to the
solution cost when the same vehicle performs several trips. The solution
evaluator always aggregates overtime correctly over the vehicle-day.

### Constraints and penalties

| Constraint | Handling | Penalty |
|---|---|---:|
| Weight over vehicle capacity | hard: the trip cannot go on that vehicle | none (impossible) |
| Volume over 100 % of the cargo space | hard: the trip cannot go on that vehicle | none (impossible) |
| Volume 90-100 % of the cargo space (the 10 % reserve) | soft, discouraged | 100 EUR per m³ (`volume_overflow_eur_per_m3`) |
| Fewer than 10 customers | soft | 500 EUR per missing customer |
| More than 50 customers | soft | 100 EUR per extra customer |
| Shift overrun | allowed, paid as overtime | 0 EUR penalty |
| Last delivery late / back after the day end | hard, priced so that breaking it never pays | 1,000 EUR per minute |

Penalties only steer the search; they are never company money and never part
of the real cost. A plan is feasible when every **hard** rule holds (capacity
and the daily window); breaking a soft rule costs a penalty but the plan stays
legal. When the soft partition is infeasible, the decoder also tries a
hard-minimum partition (at least 10 customers per trip) as a safety net.

### Objective

```text
objective = true_cost_eur + penalty
feasible  = no hard rule is broken (capacity, daily window)
```

`true_cost_eur` and `penalty` are stored separately on every `Solution` and
`TripMetrics`. `Solution.feasible` is never used to hide the true cost.

---

## Daily working window

Every vehicle starts at 08:00 and drives its trips back to back. The rules are
set in `data/base/params.json` and enforced in `src/cost.py` (`day_metrics`):

| Time | Rule | Wage |
|---|---|---|
| 08:00-16:00 | normal 8 h shift | 1x |
| 16:00-23:00 | overtime | 2x (`overtime_multiplier`) |
| 22:00 | last customer must be served (`last_delivery_by`) | |
| 22:00-23:00 | only the drive back to the depot | 2x |
| 23:00 | vehicle must be back (`hard_day_end`) | |

Overtime is real money and part of the true cost. A late
last delivery or a return after 23:00 is a planning penalty of 1,000 EUR per
minute, reported separately and never part of the true cost. Inside a
vehicle-day, the trip with the longest return leg runs last, so the last
delivery is as early as possible. The trip-to-vehicle assignment prices every
move with these rules.

**Road datasets** (`data/osm`, `data/road_ga`) use the shared 16-hour workday
agreed with the GA team instead: start 08:00, back at the depot by **24:00**,
no separate last-delivery time (first 8 h at the normal wage, the rest at 2x).
On real roads the 250 customers do not fit the 08:00-23:00 window with this
fleet.

Each run also reports the longest vehicle-day, each vehicle's start, last
delivery and finish time, and overtime against the unavoidable minimum
(total work minus 8 h per vehicle). Remove the window keys (`last_delivery_by`, `hard_day_end`) from
`params.json` to get the original model without a daily limit.

---

## Delivery outcomes (simulated)

The optimiser plans the day at 08:00 and cannot know which customers will not
be home or will refuse the furniture. After the PSO, `main.py` runs
`src/delivery_sim.py` on the chosen plan (`--no-sim` switches it off):

* **Stop times:** the planned arrival and departure of every stop (each trip
  loads at the depot, drives stop to stop, unloads each order, drives back);
  they add up exactly to the trip times of the plan.
* **Simulated day:** every stop is independently **not home** with
  probability 5 % (status *attempted*) or **refused** with 2 % (status
  *refused*), otherwise *delivered* (`--not-home`, `--refused`, seed
  `--sim-seed`). The driver keeps a failed item, finishes the trip and brings
  it back to the depot. A failed stop takes the same time as a delivery, so
  **times and real cost do not change**: the benchmark number is the plan's.
  Not-home orders go to a re-delivery list (tomorrow), refused orders back to
  stock.
* **Monte Carlo:** 1,000 simulated days (`--sim-days`): expected attempted,
  refused and failed deliveries per day with 5–95 % ranges, and for each van
  the share of days on which it brings at least one item back.

Results are stored in `best_solution.json` (`delivery_simulation`), so
`--mode report` rebuilds them. The report gains a section **Delivery records
(simulated day)** with count cards, the Monte Carlo table, every delivery
(van, trip, stop, arrival, departure, order, address, district, items, kg,
m³, status; filter by status and search) and the items returned to the depot,
plus `deliveries.csv`, `redelivery.csv` and `returned_to_stock.csv`.
Customers are shown by order ID and address (the data has no names).

## Benchmark instances

`python -m experiments.make_instances` builds the 100 test instances
(250 customers each) into `instances/test/`; `--set all` also builds the
tuning (4), validation (20) and scaling (4 each at 50, 100, 250, 500 and
1,000 customers) sets. Each instance is a complete dataset folder that the
solver reads like `data/base/` (`python main.py --dataset instances/test/test_3001`).

* Same rules as `data/base/generators/`; only the seed changes. Seed 42 with 250
  customers reproduces `data/base/` byte for byte (`tests/test_instances.py`).
* Disjoint seeds per set: tuning 1001-1004, validation 2001-2020,
  test 3001-3100, scaling 4001-4004 (seed 42 is never used).
* Scaling instances repeat the 5-vehicle fleet once per 250 customers.
* The folders (about 90 MB) are not committed. `instances/manifest.json`
  records the SHA-256 of every file;
  `python -m experiments.make_instances --set all --check` verifies a rebuild.
  (The straight-line manifest predates the last `data/base/params.json`
  change; rebuild it with `python -m experiments.make_instances --set all`.)

Road instances work the same way: `python -m experiments.make_road_instances`
builds `road_test` (100), `road_validation` (20) and `road_tuning` (4) from
`data/road_ga` (manifest `instances/road_manifest.json`); all 250 customers,
only the orders change with the seed. `instances_osm/road_tuning/` holds the 4
tuning instances built from **our** `data/osm` (committed in full, ready to run:
`python main.py --dataset instances_osm/road_tuning/road_tune_7001`).

| Test set (100 instances) | Mean | Min | Max |
|---|---:|---:|---:|
| Furniture volume (m3) | 116.1 | 104.2 | 128.3 |
| Furniture weight (kg) | 5,128 | 4,706 | 5,610 |
| Loading + unloading time (h) | 41.9 | 41.2 | 42.7 |
| Fleet rounds needed by volume | 1.85 | 1.66 | 2.04 |

---

## Convergence fixes (memetic method)

This section is about the memetic random-key PSO (`--method memetic`), measured
on the cost model of that time. Diagnosis (default instance, daily window): in V0 the best plan came from the
start heuristics and the swarm never improved it. Two causes were found and
fixed; each fix is a setting in `PSOConfig` (`src/pso.py`), measured once
over seeds 1-3 and tested in `tests/test_convergence.py`. (The one-off study
scripts and their raw results were removed; they are in the git history.)

| Variant | Mean final cost | Swarm improvements | Runtime | Kept |
|---|---:|---:|---:|---|
| V0 | 1,207.40 EUR | 1.7 | 180 s | |
| Fix 1: polish every candidate (`polish_candidates`) | 1,195.45 EUR | 9.7 | 223 s | yes |
| + Lamarckian write-back (`lamarckian`) | 1,197.34 EUR | 6.7 | 250 s | no |
| Fix 2: start near good tours (`seeded_init`) | 1,191.94 EUR | 18.7 | 227 s | yes |
| Fix 3: diversity restart (`diversity_threshold=0.02`) | 1,191.94 EUR | 18.7 | 226 s | no, never needed |
| Fix 4: `v_max=0.10` | 1,191.15 EUR | 18.7 | 229 s | no, within noise |

* **Fix 1.** The incumbent was polished (2-opt inside each trip) but every
  candidate was scored without the polish, about 10 % worse for the same
  tour, so the memetic step could never accept a move. Candidates are now
  scored the same way. The trip 2-opt was rewritten with O(1) move deltas
  (same results, about 6x faster) to make this affordable.
* **Fix 2.** Under the daily window random tours are 0 % feasible; the swarm
  spent its iterations escaping penalties. Particles now start (and restart)
  as perturbed copies of good tours.

Three seeds on one instance show the direction, not significance.

---

## Solution format

`Solution.trips` is the required list of trips. Each `TripPlan` contains:

| Field | Meaning |
|---|---|
| `vehicle_index` | 0-based index into `ProblemData.vehicles` |
| `vehicle_id` | dataset vehicle id |
| `customers` | ordered tuple of customer ids |
| `time_min` | driving + loading + unloading |
| `cost_eur` | standalone trip cost |
| `base_cost_eur` | fuel + maintenance + all trip minutes at normal wage |
| `distance_km` | trip distance |
| `metrics` | full `TripMetrics` record, including weight, volume, penalty, and feasibility flags |

`Solution` also exposes fleet totals (`true_cost_eur`, `penalty`, `objective`,
`n_trips`, distance, working time, overtime, per-vehicle times/costs) and
`as_dict()` for JSON serialisation. `Solution` is iterable, so
`for trip in solution:` works directly.

---

## Algorithm

### The solver: discrete PSO with path relinking (`src/pso_discrete.py`)

The whole run (purple = swarm intelligence, grey = supporting parts that are
not swarm):

```mermaid
flowchart TD
    A["Build 80 start plans<br/>simple heuristics, lightly shuffled"] --> B
    B["Move every plan<br/>mutate, then learn from the bests"] --> C["Score the plan<br/>Split, assign vans, 2-opt"]
    C --> D["Update the memory<br/>own best, swarm best"]
    D --> E{"20,000 plans<br/>scored?"}
    E -- "no: next of 249 rounds" --> B
    E -- yes --> F["Final polish, once<br/>150 local search moves"]
    F --> G["Best feasible plan"]
    classDef swarm fill:#e4e0fb,stroke:#534ab7,color:#26215c
    classDef other fill:#f1efe8,stroke:#5f5e5a,color:#2c2c2a
    class B,D swarm
    class A,C,E,F,G other
```

1. **Particle** — a giant tour: one order of all 250 customers (a permutation).
   No random keys and no velocity vector.
2. **Start** — 80 particles built from nearest neighbour, polar sweep,
   volume-aware sweep, volume-aware nearest neighbour and randomised nearest
   neighbour. The first four are used as they are, the others get 2-6 random
   changes.
3. **Move** — one step of every particle (next chart).
4. **Score** — the tour becomes a real plan with one price (chart after that).
5. **Remember** — the particle's own best tour and the swarm's best tour change
   only if the new plan is cheaper.
6. **Repeat** until 20,000 plans are scored: 80 at the start, then 249 rounds
   of 80.
7. **Polish once** — 150 random 2-opt, relocate and swap moves (kept only if
   cheaper), a last trip 2-opt and a re-decode.

#### One step of a particle

```mermaid
flowchart TD
    A["Current tour<br/>one order of 250 customers"] --> B["Inertia: one random swap or insert<br/>in 20 % of the steps"]
    B --> C["Cognitive pull: relink to the own best<br/>c1 = 2, about 75 % of the steps"]
    C --> D["Social pull: relink to the swarm best<br/>c2 = 2, about 75 % of the steps"]
    D --> E["New tour, ready to score"]
    classDef swarm fill:#e4e0fb,stroke:#534ab7,color:#26215c
    classDef other fill:#f1efe8,stroke:#5f5e5a,color:#2c2c2a
    class B,C,D swarm
    class A,E other
```

A pull happens with probability `min(1, c * r)`, `r` uniform in 0-1, which is
75 % on average for `c = 2`. **Relinking** copies 1 to 4 whole trips of the
better plan. Each trip stays one piece and is placed between two trips of the
particle, as close as possible to its place in the better tour. The other
customers keep the particle's order, so every customer stays in the tour
exactly once (`|` = end of a trip):

```text
better plan (guide)   3 1 | [7 5 2] | 8 4 6     copy the trip 7 5 2
particle              1 2 | 3 4 5 | 6 7 8       the others in their order: 1 | 3 4 | 6 8
new tour              1 [7 5 2] 3 4 6 8         the trip sits between two own trips
```

Before the tuning of 29 November 2026 a pull copied a random block, which often
cut a trip in the middle (`relink="segment"`, still available).

#### How one tour is scored

```mermaid
flowchart TD
    A["Tour of 250 customers"] --> B["Split dynamic program<br/>cuts the tour into trips"]
    B --> C["Assign the trips to the 5 vans<br/>capacity, overtime, day end"]
    C --> D["2-opt inside each trip<br/>one pass, kept if cheaper"]
    D --> E["Score = real cost + penalties"]
    classDef decode fill:#dff3ec,stroke:#0f6e56,color:#04342c
    classDef other fill:#f1efe8,stroke:#5f5e5a,color:#2c2c2a
    class B,C,D decode
    class A,E other
```

#### What changed from the first optimiser

| Part | Before: Split-based random-key memetic PSO | Now: discrete PSO with path relinking |
|---|---|---|
| Particle | 250 decimal numbers, sorted to get a tour | the tour itself |
| Movement | velocity (inertia 0.72, c1 = c2 = 1.49) | copying whole trips from the own best and the swarm best (c1 = c2 = 2) |
| Randomness | velocity and restarts | one swap or insert in 20 % of the steps |
| Swarm size | 30 | 80 |
| Split and van assignment | yes | yes, the same decoder |
| 2-opt inside trips while scoring | yes | yes |
| Local search on the global best inside the loop | every round | **none** |
| Final polish | yes | yes, once |
| Improvement made in the swarm step * | 2.9 % | **93.1 %** |
| Cost when the swarm's learning is switched off * | +13.9 EUR | **+63.5 EUR** |
| Mean cost (21 days x 5 seeds) * | **1,412 EUR** | 1,425 EUR (+0.9 %) |

\* measured with Basic PSO, the settings before the tuning of 29 November 2026
(random block, swarm 40). See Tuning below for Tuned PSO.

In the first optimiser a small change of one random key could move a customer
far across the tour, and local search made 97 % of the improvement. Now a move
keeps whole blocks of a good tour, so the particles learn from each other.

**What is not swarm.** The start heuristics, the decoder (Split DP, assignment,
2-opt inside each trip) and the final polish. Improvements found while scoring
a particle, including its 2-opt, are credited to the swarm step (the 93.1 %
above); the cleaner evidence is the test with the learning switched off, where
all 30 runs got worse (see Method comparison). Against Basic PSO the first
optimiser was about 0.9 % cheaper on average, and that difference is
statistically significant. Tuned PSO has not been compared with it.

Optional, off by default: ring neighbourhood, inertia schedule and restarts.
They were tested and did not help (table in `src/pso_discrete.py`).

### Shared decoder (`src/decoder.py`)

1. **Greedy cut** — a quick capacity-aware partition used as a decoder
   baseline.
2. **Split DP** — computes the optimal contiguous partition of the giant tour.
   Each segment is costed with the cheapest vehicle that can carry it, with the
   soft customer-count penalties.
3. **Vehicle assignment** — trips are assigned to the five vehicles
   most-constrained-first (largest volume/weight), followed by improvement
   moves. Vehicle-day overtime is evaluated on the aggregated day.
4. **Final validation** — `check_solution(data, solution)` verifies full
   customer coverage, duplicates, trip sizes, capacity, the daily window and
   vehicle indices.

The Split DP is an exact partition algorithm **for a fixed giant tour**; the
swarm searches over giant tours. The overall method is a heuristic, not a
certified global optimum.

### The comparison method: memetic random-key PSO (`src/pso.py`)

Standard global-best PSO on a vector of random keys (sorted into a giant tour),
with 2-opt / relocate / swap local search on the global best in every
iteration, diversity restarts and the same kind of final polish. Run it with
`--method memetic`. A third method, a cluster-centre PSO
(`src/pso_cluster.py`), was tried and dropped.

---

## Project layout

```text
main.py                          CLI: decoder checks, PSO, report, road-data, tests
run_tests.py                     runs every test once, prints a per-file summary

src/data_loader.py               the only CSV reader; returns ProblemData
src/cost.py                      trip metrics, cost formulas, penalties, overtime
src/decoder.py                   random keys, greedy cut, Split DP, assignment, checks
src/pso_discrete.py              the solver: discrete PSO with path relinking
src/pso.py                       memetic random-key PSO, construction heuristics, polish
src/pso_cluster.py               cluster-centre PSO (tried in the comparison)
src/kernels.py                   Numba-compiled inner loops: Split DP, assignment, 2-opt
src/report.py                    HTML/PNG/CSV report, street/satellite route map
src/delivery_sim.py              stop times, simulated delivery outcomes, Monte Carlo
src/road_geometry.py             OSM road graph and Dijkstra (shared by pool and map)

experiments/osm_from_geofabrik.py   Geofabrik map file -> cache/budapest_osm.json
experiments/build_road_pool.py      route depot + 1500 pool addresses -> data/osm_pool/
experiments/make_osm_dataset.py     slice the pool -> data/osm/ (feasibility gate)
experiments/road_geometry.py        street geometry of a solution (route_geometry.json)
experiments/import_road.py          one-time import of the GA road file -> data/road_ga/
experiments/make_instances.py       straight-line benchmark instances -> instances/
experiments/make_road_instances.py  road benchmark instances -> instances/, instances_osm/
experiments/compare_methods.py      same-budget comparison of the methods -> comparison/
experiments/b_variants.py           settings tried while tuning the discrete swarm (Basic_PSO, Tuned_PSO)
experiments/make_osm_days.py        100 tuning and 100 test days -> cache/osm_days/
experiments/tune_pipeline.py        the 100-day tuning (--test: the final test)
experiments/tuning_report.py        its report -> output/tuning_result/, output/testing_result/
experiments/tuning_page.py          its web page (template: tuning_page.html)
experiments/evaluate_plan.py        independent judge of saved plans, no solver code
experiments/trip_price.py           price per trip in the Split step, on tuning days
experiments/benchmark_report.py     its report -> output/trip_price_result/
experiments/final_report.py         home page and the three reports in one design -> output/final_report/
experiments/final_charts.py         its charts
experiments/readme_images.py        pictures of the README -> docs/images/
experiments/paper.py                short paper in IEEE style -> output/paper/
experiments/final_how.py            how it works, 2-opt example, OpenStreetMap map
experiments/osm_basemap.py          real map picture from OpenStreetMap -> data/osm_map/
experiments/final_method.py         architecture, work flow, flow chart, pseudocode
experiments/final_problem.py        its page on constraints, data, formulas and research
experiments/tune_b_summary.py       summary table of the tuning runs
experiments/instrumented_pso.py     the memetic PSO with a budget and credited improvements
experiments/build_live_package.py   delivery days for live-simulator/ (solve, route, export)
experiments/tune.py                 tuning of the memetic PSO -> tuning/

tests/test_cost.py               hand-checked cost, overtime, volume reserve
tests/test_constraints.py        hard capacity, soft customer counts
tests/test_day_window.py         working day, 2x overtime, day-end rules
tests/test_decoder.py            first-20, full-250, Split/coverage/timing
tests/test_convergence.py        PSO fixes (fast 2-opt, scoring, seeding)
tests/test_kernels.py            Numba kernels give exactly the original results
tests/test_delivery_sim.py       stop times, outcomes, Monte Carlo, main.py integration
tests/test_report.py             report files, tables, charts
tests/test_instances.py          straight-line instance generator
tests/test_road.py               road mode, GA cross-check, OSM data, OSM pipeline
tests/test_live_package.py       days for live-simulator
tests/test_main_method.py        main.py --method swarm / memetic
tests/test_pso_discrete.py       discrete swarm: moves, options, results
tests/test_tune_pipeline.py      rules of the 100-day tuning
tests/test_tuning_report.py      tuning report and web page
tests/test_evaluate_plan.py      independent evaluator
tests/test_readme.py             README: links, images, main numbers
tests/test_paper.py              short paper: numbers, sources, LaTeX balance
tests/test_final_report.py       final report: pages, links, graphs, conclusions
tests/test_benchmark_report.py   report of the trip price runs
tests/test_pso_cluster.py        cluster-centre PSO
tests/test_compare_methods.py    comparison: runs, resume, recorded settings
tests/test_instrumented_pso.py   budgeted memetic PSO
tests/test_tune.py               tuning of the memetic PSO

data/base/                       straight-line instance + source data (places pool, furniture, generators)
data/road_ga/                    same instance on the GA team's road matrices (shared reference)
data/osm/                        same instance on our own OSM road matrices (main.py default)
data/osm_map/                    OpenStreetMap picture of Budapest for the final report
data/osm_pool/                   routed OSM pool: 1501 x 1501 km + minutes (depot + 1500 addresses)
instances/                       benchmark manifests (instance folders rebuilt from seeds)
instances_osm/                   4 road instances on data/osm
cache/                           OSM map file, extract and routed pool (local, not committed)
live-simulator/                  React page that plays the days (own README)
comparison/                      results of the method comparisons (main_v2 = latest)
output/                          latest run: best_solution.json, route_geometry.json, report/
output/tuning_result/            100-day tuning: index.html (web page), report, charts, all runs
output/testing_result/           final test on 100 unused days
output/final_report/             start here: index.html, final test, tuning, one day
output/paper/                    short paper: paper.pdf, paper.tex, figures
output/trip_price_result/        price per trip experiment
```

---

## Verification and test results

`python run_tests.py` runs all 240 tests (24 files) in about 60 s. All pass.

Hand-checked cases include:

- **Three-customer trip:** 49.910 km, 87.692 min, 39.418 kg, 0.9288 m³,
  25.803496 EUR, with the expected 7-customer soft-minimum penalty.
- **Overtime trip:** 600 min = 10 h, 120 min overtime, 20 EUR extra premium,
  120 EUR total on a 10 EUR/h vehicle.
- **Vehicle-day aggregation:** two 5-hour trips produce 2 hours of overtime
  once for the day, not per trip.
- **Volume reserve:** a trip in the 90-100 % volume band pays a search penalty
  (100 EUR/m³, not real cost) and stays feasible; below 90 % there is none;
  above 100 % it cannot be put on the vehicle.
- **Report generator:** produces the HTML report, PNG charts and CSV tables
  from a saved solution.
- **Solver choice:** `main.py` gives exactly the result of the chosen solver
  called directly, and refuses options that belong to the other one.
- **Road data:** the GA validator's cost is reproduced exactly; our `data/osm`
  matches the GA matrices, every customer is feasible, instances are exact
  slices (`TestOsmData`); the OSM pipeline is tested on a tiny synthetic map.

`python main.py --mode decoder` (on `data/osm`):

- First 20 customers: 2 trips of 10 customers, every customer exactly once,
  all capacity and count checks pass, penalty 0.
- Full 250 customers decoded from a plain nearest-neighbour tour: every
  customer exactly once, no trip over 50. This raw tour is **not** feasible
  (vehicles back after 24:00); that is expected: the check shows what the decoder does with a naive tour, and the
  PSO turns it into a feasible plan.
- Decoder timing: about 4 ms per full 250-customer decode on the development
  machine (with Numba).

---

## Visual report

`python main.py --mode report` builds `output/report/report.html` from an
existing `output/best_solution.json` (use the same `--dataset` as the run).
The same report is generated automatically after `--mode pso` and `--mode all`.

The HTML file is self-contained (charts are embedded), so it can be opened
directly in a browser without a web server. It includes:

| Output | What it shows |
|---|---|
| Summary cards | true cost, penalty, trips, distance, working time, overtime, runtime, evaluations |
| `convergence.png` | PSO loss/convergence curve, penalty, and cumulative decoder calls |
| `vehicle_timeline.png` | vehicle-day Gantt chart with the 8-hour shift and overtime region |
| `cost_breakdown.png` | fuel, maintenance, wages and overtime premium per vehicle (bar totals = vehicle cost), plus total cost composition with EUR legend |
| `trip_capacity.png` | weight/usable-volume utilisation and customers per trip |
| `route_map.png` | routes on the Budapest map (along the streets on road data) and trip distance vs cost |
| `route_map.html` | interactive map: street map, satellite, or satellite + labels (Esri tiles, needs internet); one layer per vehicle, popups per trip and stop |
| Tables | summary, per-vehicle aggregates, and per-trip details |
| CSV files | `summary.csv`, `vehicles.csv`, `trips.csv`, `history.csv`, `deliveries.csv`, `redelivery.csv`, `returned_to_stock.csv` |

The final polished cost is marked separately on the convergence chart because
the trip-level polish runs after the last PSO iteration.

---

## Benchmark result

Dataset: 250 customers, 5 vehicles, total demand **5,265.18 kg / 123.98 m³**,
total loading + unloading service time **2,525.6 min (42.1 h)**.

The run below was made on 30 November 2026 with the defaults (Tuned PSO).
Basic PSO, the default before, reached 1,461.19 EUR with the same seed.

Configuration of the run: discrete swarm, whole-trip relinking
(`relink="trips"`), 80 particles, 20,000 evaluations, inertia 0.2,
`c1 = c2 = 2`, one mutation move, final local-search budget 150, no early stop
and no time limit, seed 42. The settings were chosen on the tuning days (see
"Tuning on 100 days"); `data/osm` is not one of them.

Result on **`data/osm`** (our OSM road data, the default; the run in `output/`):

| Metric | Value |
|---|---:|
| True cost | **1,457.01 EUR** |
| Penalty | 0.00 EUR (feasible, `check_solution`: no errors) |
| Trips | 16 (10-34 customers each) |
| Distance | 813.9 km |
| Working time | 66.93 h |
| Overtime | 26.93 h, all unavoidable (avoidable 0.00 h) |
| Overtime premium | 354.79 EUR |
| Improvement over the best start plan | 65.42 EUR, all in the swarm loop (final polish 0.00) |
| Runtime | about 68 s, 20,000 evaluations in the loop |

| Vehicle | Type | Trips | Day | Overtime | Cost |
|---|---|---:|---|---:|---:|
| 1 | Caddy | 2 | 08:00-18:00 | 2.01 h | 166.39 EUR |
| 2 | Caddy | 3 | 08:00-21:11 | 5.19 h | 248.15 EUR |
| 3 | Sprinter | 5 | 08:00-23:49 | 7.82 h | 358.32 EUR |
| 4 | Sprinter | 4 | 08:00-23:56 | 7.93 h | 367.38 EUR |
| 5 | MAN TGL | 2 | 08:00-19:59 | 3.98 h | 316.76 EUR |

Every vehicle is back before 24:00. The street map draws all 266 legs exactly
on the cost matrix. One seed is one sample: on this dataset the memetic method
reaches 1,429.38 EUR with seed 42, but over seeds 1-5 its mean is 1,441.7 EUR
(1,423-1,487) and that of Basic PSO is 1,437.2 EUR (1,417-1,445). The 100-day
test below is the fair comparison of Basic and Tuned PSO.

Same configuration on **`data/base`** (straight line × 1.3, 08:00-23:00 day):
**1,161.68 EUR**, 15 trips, 720.3 km, 17.13 h overtime (all unavoidable),
feasible.

---

## Method comparison

`python -m experiments.compare_methods --name main_v2 --methods current B_discrete`

21 days (`data/osm` and the 20 `instances_osm/road_validation` days), seeds
1-5, the same 20,000 evaluations each. All 270 runs, including the frozen ones,
are feasible. `current` is the memetic method, `B_discrete` the discrete swarm as
it was then (Basic PSO; Tuned PSO is not part of this comparison).
Full report: `comparison/main_v2/report.html`.

| 105 runs per method | Memetic random-key PSO | Discrete swarm (Basic PSO) |
|---|---:|---:|
| Mean cost | **1,412.34 EUR** | 1,425.46 EUR (+0.93 %) |
| Median cost | **1,408.46 EUR** | 1,431.47 EUR (+1.63 %) |
| Best / worst run | **1,328.52** / 1,505.17 EUR | 1,354.97 / **1,494.67** EUR |
| Cheaper on the same day and seed | **72** | 33 |
| Improvement made in the swarm step | 2.9 % | **93.1 %** |
| Improvement made by local search in the loop | 97.0 % | none |
| Improvement made by the final polish | 0.1 % | 6.9 % |
| Learning switched off (6 days, 30 runs) | +13.9 EUR, worse in 18/30 | **+63.5 EUR, worse in 30/30** |
| Median runtime (several runs in parallel) | 159 s | 157 s |

- **Cost:** the memetic method is still cheaper, and the difference is
  statistically significant (Wilcoxon signed-rank, p = 0.0001, n = 105).
- **Who does the work:** in the memetic method local search does almost
  everything. In the discrete swarm the learning matters: without it, with
  mutation and trip 2-opt still running, every single run is worse.
- The swarm-step share includes the 2-opt inside each trip that is part of
  scoring a particle, in both methods. The learning-off row is the cleaner
  evidence.

The discrete swarm is the default because the project is about swarm
intelligence; it pays about 1 % of cost on average for a search that the swarm
really carries.

---

## Tuning on 100 days (29 November 2026)

**Basic PSO** is the discrete swarm before this tuning, **Tuned PSO** the same
algorithm with the best settings found. Only two values changed:

| Value | Basic PSO | Tuned PSO (default) |
|---|---|---|
| What a pull copies (`relink`) | a random block (`segment`) | **1 to 4 whole trips (`trips`)** |
| Swarm size | 40 | **80** |
| Learning strength `c1 = c2` | 2 | 2 |
| Inertia | 0.2 | 0.2 |

17 settings, 2,280 runs, five seeds on every day. The two best settings of the
earlier rounds met Basic PSO on 80 tuning days that had not been used to pick
them (400 runs per setting):

| | Basic PSO | Tuned PSO |
|---|---:|---:|
| Mean cost per day | 1,433.5 EUR | **1,418.3 EUR (-15.2, -1.1 %)** |
| Days won | 9 | **71** of 80 |
| Improvement made in the swarm step | 93.1 % | **96.1 %** |

Wilcoxon signed-rank test over the 80 day means: p = 1.9e-11. The runner-up
(`snap`, swarm 80, inertia 0.4) is 1.7 EUR behind, which is not a clear
difference (p = 0.58). The swarm shares leave out three days on which a start
plan breaks the 16 h day; the costs include them.

**Final test (30 November 2026):** 100 unused days (5001-5100), five seeds:

| | Basic PSO | Tuned PSO |
|---|---:|---:|
| Mean cost per day | 1,436.3 EUR | **1,421.0 EUR (-15.3, -1.1 %)** |
| Days won | 16 | **84** of 100 |
| Improvement made in the swarm step | 93.5 % | **96.0 %** |

p = 8.6e-14. With the learning switched off (first 20 days) Tuned PSO costs
74.5 EUR more per run, worse in 100 of 100 runs. The independent evaluator
agrees with all 1,200 saved plans. Report: `output/testing_result/report.html`.

**Price per trip (experiment, not adopted):** a price of 10 EUR per trip in the
Split step, chosen on days 8001-8008, saves 18.8 EUR per day on days 8009-8020
(9 of 12 days, p = 0.034). It never enters the cost. The start plans are already
23.3 EUR cheaper, so the gain comes from the Split and not from the swarm. 90 s
of local search on Tuned PSO plans (8 days) saves another 135.2 EUR (9.6 %).
Report: `output/trip_price_result/report.html`.

Rules written before the results:
`docs/superpowers/specs/2026-11-29-trip-relinking-design.md`. Everything else:
`output/tuning_result/index.html`.

---

## Notes and limitations

- Road data (`data/osm`, `data/road_ga`) uses static road-class speeds capped
  by OSM `maxspeed`; no live traffic, turn restrictions or truck-specific
  limits. `data/base` uses straight-line distances × 1.3.
- `data/osm` depends on one OSM snapshot (`cache/budapest_osm.json`, not in
  git); a newer download can change a few routes slightly.
- Packing mode is 1 (keep 10% free volume); three-dimensional box placement
  (packing mode 2) is not modelled.
- The fleet is fixed and every vehicle may perform multiple depot-return
  trips.
- The minimum-customer rule is soft by design; the reported benchmark solution
  has 10–34 customers on every trip.
- Results are deterministic for a fixed seed on the same NumPy/BLAS setup, but
  small platform-dependent floating-point differences can change tie-breaks.
