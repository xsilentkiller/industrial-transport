# Five-day delivery demo

Date: 2026-11-28 · Status: approved (option B, React); screens agreed on the
design canvas 2026-11-29. Changed since this text: the page is a React app in
`live-simulator/` (not `demo/`), and the pages are separate from the data. The
five days are a package that follows the contract in `live-simulator/README.md`.
The pages come first, the package recorder second.

## Why

The presentation needs a demo that looks like a simulation game: press play and
watch five delivery days on a map of Budapest, with the failed deliveries coming
back on later days. The plans come from the project's swarm solver.

## What the user asked for

- 250 customers on day 1, five days in total (reduced from ten).
- New locations every day; an old location appears only as a redelivery.
- Not home: the order returns the next day, tagged with the old delivery:
  attempt 2, then attempt 3. If all three fail, the order is cancelled.
- Refused: cancelled straight away.
- Each day has its own table.
- Start: day 1 begins; one delivery per second is added to the list, with the
  current point on an OSM map.
- A filter for each van and other filters; play, pause, and "done at once".
- "Suggest more things."

## Rules of the simulation

- **Every day has 250 orders in total**: yesterday's not-home orders (tagged)
  plus new ones. This keeps the instructor's 250 customers; the 16 h day, 2x
  overtime and the 5 vans are unchanged too.
- **New customers** are drawn without repeats from the 1,497 usable addresses of
  `data/osm_pool`. Five days need about 1,130 (at most 1,173 in 2,000 trials),
  so no new addresses or routing are needed.
- **Redelivery** keeps the address and the items of the original order.
- **Outcomes** are fixed by a seed. Chance of not home: 10 % on the first
  attempt, 35 % on the second and third (someone missed once is more likely to
  be missed again). Refused: 2 %. These are assumptions, not data; the page says
  so. Expected over five days: about 25-31 redeliveries a day, 8-9 orders
  cancelled after three attempts, 25 refused.
- **End of day 5:** open not-home orders are listed as pending for day 6.
- A failed stop takes the same time as a delivery (as in `src/delivery_sim.py`).

## How it is built

1. **Recorder** `experiments/build_demo.py`: solves the five days in order
   (day n+1 depends on the outcomes of day n) with the discrete swarm at its
   defaults, adds stop times and street geometry, and writes one data file. The
   solver files are not changed. The best plan's route and the cost curve are
   recorded by a subclass of the solver.
2. **Page** in `demo/`: `index.html`, plus `data.js` with the recorded five days
   (a script file, not a fetched JSON, so it also opens by double click). Map
   tiles are OSM-based and need internet; if they cannot load, the van routes
   and points still draw on a plain background.
3. **Hosting:** the user uploads `demo/` to Vercel as a static site (no build
   step, no Python on the server). The page must therefore be self-contained in
   that folder and must not contain local paths or personal data.

The recorded run is labelled on the page ("recorded run, seed 42"). Nothing is
re-solved while playing.

## The page

- **Controls:** play, pause, finish the day, finish all days, restart, speed
  1x (one delivery per second) / 5x / 20x. Space = play/pause, right arrow =
  finish the day.
- **Day tabs** 1-5: each with its own table, and the order of events by clock.
- **Map:** five van colours, vans move along the real streets; a point turns
  green (delivered), amber (not home) or red (refused / cancelled); the current
  stop glows.
- **Filters** on map and table: van, status, new / redelivery, attempt 1 / 2 / 3,
  district, address search.
- **Van panel:** load bar that empties with each delivery.
- **Score card:** cost, km, overtime and success rate per day.
- **Order story:** click an order to see its attempts over the days.
- **Swarm moment:** about 3 seconds at the start of each day; the cost falls
  from the start plan to the final plan.
- **End screen:** totals for the five days.

Colour is never the only signal: statuses also have an icon and a word.

## Approaches considered

- **A. Static page with a recorded run (chosen):** no waiting, no server, and
  it cannot fail during the presentation. Cost: nothing is solved live.
- **B. Python server solving live:** real but about 72 s per day and more to go
  wrong in class.
- **C. Video:** safe anywhere, but no filters or clicks. Can be recorded from A.

## Not included

CSV download per day, camera that follows one van, live re-planning. Possible
later.

## Checks

- Tests: no address repeats except as a redelivery; 250 orders a day; attempts
  and cancellations follow the rules; every plan passes `check_solution`; the
  same seed gives the same file.
- The page is opened and played in a browser at 1x and "all days".
