# Whole-trip relinking for the discrete swarm

Date: 2026-11-29 · Status: approved ("yes start with step 1 ... then run the
tuned version on 100 instances")

## Why

A pull copies a random block of the better tour. The block usually starts and
ends in the middle of a trip, so useful units (one good set of customers for
one van) are cut. Copying whole trips is still pure swarm learning: no local
search is added.

## What

`DiscretePSOConfig.relink`, default `"segment"` (today's B, bit for bit):
`"trip"`, `"trips"`, `"snap"`, `"mixed"` (described in `src/pso_discrete.py`).
Unchanged: `src/pso.py`, `decoder.py`, `cost.py`, `kernels.py`,
`data_loader.py`.

## Decision rule (written before any result)

1. **Round 1:** the four modes with today's coefficients, `road_tuning` 4 days,
   seeds 1-3, 20,000 evaluations, against today's B.
2. **Round 2:** coefficients around the best one or two modes, same runs.
3. **Confirmation** on seeds 6-9 (never used before), same days: the best
   candidate, or the best two, against today's B.
4. **Adopt** the candidate as the new default only if, on the confirmation
   runs alone, it is cheaper on average, wins at least 10 of 16 paired runs,
   its swarm share is at least 85 %, and switching the learning off makes it
   worse. Otherwise today's B stays the tuned version.
5. **Final test** once, whatever the outcome: the tuned version on the 100
   `road_test` days (5001-5100, built from `data/osm`, never used), seed 1,
   against the best start plan of each run (and against the previous B if the
   default changed). Learning switched off on the first 20 of these days.
   The memetic method is left out (user, 2026-11-29, before any result).

Round 2 grid, fixed before round 1 finished: c1 = c2 in {1.5, 3}, inertia in
{0.1, 0.4}, swarm size in {20, 80}, one change at a time on the best mode of
round 1; two changes that each help are tried together once. Every other
setting stays as in today's B.

## Change on 2026-11-29, 02:55 (user: "make the 100 instances and tune to it")

Written while round 1 was running, before its results were evaluated (only a
few single lines of its progress log had been seen).
It replaces rounds 2 and 3, the adoption rule and the final test above.

- Two disjoint sets of 100 days from `data/osm` (`experiments/make_osm_days.py`):
  `tune100` (8001-8100) for tuning, `test100` (5001-5100) used once at the end.
- **Stage 1**, tuning days 1-20, seed 1, 14 candidates: today's B; the best mode
  of round 1 with today's values, c 1.5, c 3, inertia 0.1, inertia 0.4, swarm 20,
  swarm 80; the second best mode with today's values, c 3, swarm 80; today's
  mode (`segment`) with c 3, inertia 0.4, swarm 80.
- **Stage 2**, days 21-50: the best 5 of stage 1 and today's B. If two changes to
  one mode each helped in stage 1, their combination joins.
- **Stage 3**, days 51-100: the best 2 over days 1-50 and today's B.
- **Adopt** the better of the two if, on days 51-100 alone, it is cheaper than
  today's B on average with Wilcoxon p < 0.05 and a swarm share of at least
  85 %. Otherwise today's B stays.
- **Final test**: the tuned version (and today's B, if it changed) on `test100`,
  seed 1, once; learning switched off on its first 20 days, which must be worse.

## Change on 2026-11-29, 03:00 (user: "do on 5 seeds, tuning and testing")

Round 1 was still running; only single lines of its log had been seen. The
stages above keep their logic, but every setting runs seeds 1-5 on every day,
so the days are divided differently to keep the total near 20 hours:

- round 1: seeds 1-5 (the memetic method keeps only seeds 1-3)
- stage 1: tuning days 1-8, 14 settings
- stage 2: days 9-20; the best 5 of stage 1, today's B and the combination;
  ranked on these days only
- stage 3: days 21-100, two finalists and today's B; the test of the adoption
  rule uses the 80 day means (5 seeds each), so seeds do not count as days
- final test: `test100`, seeds 1-5; learning off on its first 20 days
- `experiments/tune_pipeline.py` applies the rules without anyone in between.
