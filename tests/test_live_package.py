"""Five-day package for live-simulator (experiments/build_live_package.py).

Only the planning of the days and the conversion are tested here; the finished
package is checked by ``npm run check`` in live-simulator.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from experiments import build_live_package as blp
from src.data_loader import load_problem


class TestDays(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.days = blp.plan_days(5, seed=42)

    def test_every_day_has_250_orders(self):
        self.assertEqual([len(d) for d in self.days], [250] * 5)

    def test_day_one_is_data_osm(self):
        data = load_problem("data/osm")
        for o in self.days[0]:
            self.assertAlmostEqual(o["kg"], float(data.weight[o["id"]]), places=6)
            self.assertAlmostEqual(o["m3"], float(data.volume[o["id"]]), places=6)

    def test_new_places_are_never_used_twice(self):
        new = [o["place"] for d in self.days for o in d if o["attempt"] == 1]
        self.assertEqual(len(new), len(set(new)))

    def test_missed_orders_come_back_unchanged(self):
        for a, b in zip(self.days, self.days[1:]):
            today, tomorrow = {o["id"]: o for o in a}, {o["id"]: o for o in b}
            back = {i for i, o in today.items() if o["result"] == "not_home" and o["attempt"] < blp.MAX_ATTEMPTS}
            self.assertEqual(back, {i for i, o in tomorrow.items() if o["attempt"] > 1})
            for i in back:
                self.assertEqual(tomorrow[i]["attempt"], today[i]["attempt"] + 1)
                for key in ("place", "kg", "m3", "order"):
                    self.assertEqual(tomorrow[i][key], today[i][key])

    def test_order_ids_are_unique(self):
        new = [o["id"] for d in self.days for o in d if o["attempt"] == 1]
        self.assertEqual(sorted(new), list(range(1, len(new) + 1)))

    def test_same_seed_same_days(self):
        self.assertEqual(self.days, blp.plan_days(5, seed=42))
        self.assertNotEqual(self.days, blp.plan_days(5, seed=43))

    def test_outcome_rates(self):
        draws = [blp.outcome(1, 1, i, 1) for i in range(1, 20001)]
        self.assertAlmostEqual(draws.count("not_home") / 20000, blp.P_FIRST, delta=0.01)
        self.assertAlmostEqual(draws.count("refused") / 20000, blp.P_REFUSED, delta=0.005)
        again = [blp.outcome(1, 2, i, 2) for i in range(1, 20001)]
        self.assertAlmostEqual(again.count("not_home") / 20000, blp.P_AGAIN, delta=0.015)

    def test_dataset_of_a_later_day_can_be_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = blp.write_dataset(Path(tmp) / "d2", self.days[1])
            data = load_problem(folder)
        self.assertEqual(data.n_customers, 250)
        self.assertTrue(data.road_mode)
        for i, o in enumerate(self.days[1], start=1):
            self.assertAlmostEqual(float(data.weight[i]), o["kg"], places=6)
        self.assertEqual(data.params.hard_day_end, "24:00")


class TestSimplify(unittest.TestCase):
    def test_keeps_ends_and_corners_and_drops_the_rest(self):
        line = [[0, 0], [0, 1e-6], [0, 0.001], [0.001, 0.001]]
        self.assertEqual(blp.simplify(line), [[0, 0], [0, 0.001], [0.001, 0.001]])

    def test_never_fewer_than_two_points(self):
        self.assertEqual(len(blp.simplify([[1, 2], [1, 2], [1, 2]])), 2)


if __name__ == "__main__":
    unittest.main()
