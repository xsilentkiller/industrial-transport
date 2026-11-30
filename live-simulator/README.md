# Live simulator

A React (JavaScript) page that plays the delivery days of the PSO project as a
small simulation game. The pages and the data are separate: the pages never
contain a day, and a new package of days needs no change in the pages.

## Run it

```powershell
cd live-simulator
npm install          # once
npm run dev          # while working: http://localhost:5173
npm test             # tests of the data contract and the playback logic
npm run build        # checks every package, then builds dist/
npm run preview      # the built site
```

## The reports

"Reports" in the menu opens `public/reports/`: the final report of the project
(problem and method, final test, tuning, one day) and the short paper. The files are copies made by
`python -m experiments.final_report` in the project folder; do not edit them here.

## Change the package

1. Put the new folder into `public/packages/<id>/`.
2. `npm run check` reads every package and says what is wrong, if anything.
3. Set `"current": "<id>"` in `public/packages/index.json`.

`npm run build` runs the check first and stops on a broken package, so the
site keeps the last good version. The page checks the package again when it
loads and shows a readable message instead of breaking. To look at a package
without switching to it: `?package=<id>` in the address.

`public/packages/sample` is invented data for building the pages
(`npm run sample` makes it again). The pages show a red "Sample data" badge
while a package has `"sample": true`.

## Build a real package

From the project folder (Python, needs `cache/budapest_osm.json`, about 4 min):

```powershell
python -m experiments.build_live_package     # Tuned PSO -> pso-5days-tuned; --id, --seed, --days, --basic
```

It solves every day with the discrete swarm, draws the routes along the OSM
streets and writes `public/packages/<id>/`. The shown package `pso-5days-tuned`
is seed 42, planned with Tuned PSO; its day 1 is the plan in `output/` (1,457.01
EUR). `pso-5days` is the same five days planned with Basic PSO (`?package=pso-5days`).

## The data contract (schema 1)

The check is `src/lib/schema.js`; the pages read only these fields. Times are
minutes after midnight, money is EUR, points are `[lat, lon]`.

`manifest.json`

| Field | Meaning |
|---|---|
| `schema` | `1` |
| `id` | same as the folder name |
| `title`, `city` | text (`title` is optional) |
| `sample` | `true` shows the "Sample data" badge |
| `depot` | `{lat, lon}` |
| `dayStart`, `dayEnd` | e.g. 480 and 1440 (08:00-24:00) |
| `maxAttempts` | e.g. 3 |
| `assumptions` | optional note on how the data was made (kept in the file, not shown on the pages) |
| `vans` | `[{id, model, maxKg, maxM3, litresPerKm}]`, any number; `litresPerKm` is optional (all vans or none), without it the pages show no litres |
| `days` | `[{day: 1, file: "day1.json"}, ...]`, any number |

`dayN.json`

| Field | Meaning |
|---|---|
| `day` | the day number |
| `orders` | `[{id, place, address, district, lat, lon, items, kg, m3, attempt}]` |
| `stops` | one per order: `{order, van, trip, arrive, leave, result}`; `result` is `delivered`, `not_home` or `refused` |
| `trips` | `[{van, trip, start, end, km, kg, m3, orders: [id], legs}]` |
| `trips[].legs` | `{from, to, start, end, points}`: one per order plus the way back; `0` is the depot; at least two points |
| `cost` | `{total, wages, overtime, fuel, maintenance}` |
| `vanCosts` | the same per van, with `van` |
| `overtimeMin` | overtime of all vans together |
| `curve` | `[[iteration, best cost], ...]` of the swarm |

Rules across the days, also checked: an order that was not home comes back the
next day with `attempt` + 1 until `maxAttempts`; a new order never uses an
address (`place`) that was used before. Cancelled orders, attempt counts,
order stories and all totals are worked out by the pages
(`src/lib/model.js`), so they always agree with each other.

## Put it on Vercel

Import the GitHub repository, set **Root Directory** to `live-simulator`
(Vercel recognises Vite), deploy. Every push to the production branch updates
the site.

Map: OpenStreetMap tiles, satellite photo: Esri. Both need internet; without
it the routes, vans and orders still play on a plain background.
