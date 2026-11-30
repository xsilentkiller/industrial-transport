# Furniture Delivery with a Particle Swarm

A **discrete particle swarm (PSO)** that plans the daily furniture deliveries to
250 customers in Budapest: which van drives where, in which order, and when.

**[Live simulator](https://pso-delivery-simulator.vercel.app)** ·
**[Reports](https://pso-delivery-simulator.vercel.app/reports/index.html)** ·
**[Paper (PDF)](output/paper/paper.pdf)** ·
**[All details](docs/DETAILS.md)**

Contributors: Usama Sajjad and Hima Prasanna · Industrial Transport project, ELTE

[![The delivery simulator](docs/images/simulator.png)](https://pso-delivery-simulator.vercel.app)

## The result in 30 seconds

| | |
|---|---|
| Cost of a day | **1,421.0 EUR** (average of 100 unused days, five runs each) |
| Against our swarm before tuning | **15.3 EUR (1.1 %) cheaper**, likely 12.2 to 18.3 EUR, on 84 of 100 days |
| Against the best start plan | 86.7 EUR (5.8 %) cheaper |
| What made it better | copying **whole van trips** instead of random pieces |
| Checked by | a separate evaluator without any solver code: 1,200 of 1,200 plans confirmed |

## The problem

Every day, five vans deliver furniture to 250 customers. The addresses and roads
are real, the orders are generated.

<img src="docs/images/map.jpg" width="620" alt="The 250 customers and the depot on the map of Budapest">

| Rule | Kind | Meaning |
|---|---|---|
| Every customer exactly once | hard | 250 visits a day |
| Weight and volume | hard | payload and cargo space of the van |
| Working day | hard | 08:00 to 24:00 |
| 10 % free volume | soft | 100 EUR per m³ above 90 % |
| 10 to 50 customers per trip | soft | 500 EUR per missing, 100 EUR per extra customer |
| Overtime | allowed | hours after 8 h are paid double |

Soft penalties only steer the search. They are never counted as money.

| Van | Number | Payload | Volume | Fuel | Wage |
|---|---:|---:|---:|---:|---:|
| VW Caddy | 2 | 680 kg | 3.1 m³ | 5.35 L/100 km | 12 EUR/h |
| Mercedes Sprinter | 2 | 1,231 kg | 10.5 m³ | 9.05 L/100 km | 13 EUR/h |
| MAN TGL | 1 | 5,480 kg | 42.7 m³ | 21.00 L/100 km | 16 EUR/h |

**Goal:** minimise fuel + maintenance + wages + overtime premium.

## How it works

Every particle is one order of all 250 customers. The particles change a little at
random and copy good trips from their own best plan and from the best plan of the
swarm. There is no local search on the best plan inside the loop.

<img src="docs/images/flowchart.svg" width="720" alt="Flow chart of the solver">

### From one order to a full plan

Each of the 20,000 plans of a run is scored in four steps:

![Big tour, Split, vans, 2-opt](docs/images/route.svg)

1. **Big tour:** one order of all customers.
2. **Split:** dynamic programming finds the cheapest cuts into trips.
3. **Assign:** each trip gets a van; overtime is counted over the whole day.
4. **2-opt:** a better order inside each trip.

### What 2-opt does

A real trip with 16 stops, along the streets: **101.3 km before, 50.6 km after**.

![The same trip before and after 2-opt](docs/images/two_opt.jpg)

### What the swarm copies

```text
better plan    3 1 | [7 5 2] | 8 4 6     copy the trip 7 5 2
particle       1 2 | 3 4 5 | 6 7 8       the others keep their order
new tour       1 [7 5 2] 3 4 6 8         7 5 2 stay together
```

## Results

Tuned on 104 days (2,280 runs), then tested once on 100 days that nobody had used.

![Difference between Tuned and Basic PSO on every test day](docs/images/days.svg)

| 100 unused days | Basic PSO | Tuned PSO |
|---|---:|---:|
| Average cost of a day | 1,436.3 EUR | **1,421.0 EUR** |
| Cheaper on | 16 days | **84 days** |
| Cost with relinking switched off (20 days) | +59.0 EUR | +74.5 EUR |

Tuned PSO is slower at first and overtakes after about 3,000 scored plans:

![Cost of the best plan during the search](docs/images/curve.svg)

**What helped?** On 20 tuning days, copying whole trips alone saves 10.7 EUR per
day. Using 80 instead of 40 particles adds only 0.5 EUR, which is not a clear
difference.

## How we worked

![Work flow in three phases](docs/images/workflow.svg)

## How the program is built

![Architecture in four layers](docs/images/architecture.svg)

## Where the data comes from

![From the sources to one dataset](docs/images/data.svg)

## Run it

Python 3.10 or newer.

```powershell
pip install -r requirements.txt
python main.py                          # plan one day, writes output/
python run_tests.py                     # all tests
python -m experiments.final_report      # the report pages
```

The live simulator (Node.js):

```powershell
cd live-simulator
npm install
npm run dev
```

## Folders

| Folder | Content |
|---|---|
| `src/` | solver, cost model, decoder |
| `data/` | datasets, generators, road pool, map picture |
| `experiments/` | tuning, tests, reports, paper |
| `tests/` | automatic tests |
| `comparison/` | raw runs and saved plans |
| `output/` | latest plan, reports, paper |
| `live-simulator/` | the web app |
| `docs/` | [all details](docs/DETAILS.md), specifications, images of this page |

## Limits

- All days use the same 250 addresses. Other customer sets were not tested.
- The best possible plan is not known, so we show improvement and not the distance
  to the best plan.
- The test with relinking switched off is weak: most of its steps score an unchanged
  order. It is not a comparison with another search.
- Tuned PSO was not compared with our first solver on the same days.
- Roads are static, without traffic. Wages and maintenance costs are assumptions.

## Read more

- **[docs/DETAILS.md](docs/DETAILS.md):** every formula, option, dataset, test and
  earlier experiment
- **[Reports](https://pso-delivery-simulator.vercel.app/reports/index.html):** problem and
  method, final test, tuning, one day
- **[Paper](output/paper/paper.pdf):** four pages in IEEE style
- **[Simulator notes](live-simulator/README.md):** how the web app works

Map data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors.
