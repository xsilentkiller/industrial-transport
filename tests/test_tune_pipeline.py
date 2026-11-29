"""Rules of the tuning pipeline (experiments/tune_pipeline.py), on made-up results."""

from __future__ import annotations

import unittest
from unittest import mock

from experiments import tune_pipeline as tp
from experiments.b_variants import TODAY, VARIANTS, setting, setting_name
from src.pso_discrete import DiscretePSOConfig


def results(**means):
    """Ten days x 2 seeds per method; the mean plus a little day noise."""
    return {m: {(f"d{d}", str(s)): x + 0.01 * d + 0.001 * s for d in range(10) for s in (1, 2)} for m, x in means.items()}


class TestNames(unittest.TestCase):
    def test_basic_and_tuned_presets(self):
        self.assertEqual(VARIANTS["Basic_PSO"], setting(TODAY))
        self.assertEqual(VARIANTS["Tuned_PSO"], setting(setting_name("trips", swarm=80)))

    def test_the_tuned_setting_is_the_default_of_the_solver(self):
        cfg = DiscretePSOConfig()
        for k, v in VARIANTS["Tuned_PSO"].items():
            self.assertEqual(getattr(cfg, k), v, k)

    def test_older_presets_keep_copying_random_pieces(self):
        for m in ("B_original", "B_ring4", "B_rs50", "B_c2m1s40", "B_c3m1s40"):
            self.assertEqual(VARIANTS[m]["relink"], "segment", m)

    def test_every_candidate_is_registered(self):
        for a in tp.MODES:
            for b in tp.MODES:
                for m in tp.stage1_candidates(a, b):
                    self.assertIn(m, VARIANTS)

    def test_combinations_are_registered(self):
        self.assertIn(setting_name("trip", c=3.0, inertia=0.4, swarm=80), VARIANTS)

    def test_fourteen_candidates(self):
        self.assertEqual(len(tp.stage1_candidates("trips", "mixed")), 14)
        self.assertEqual(tp.stage1_candidates("trips", "mixed")[0], TODAY)


class TestRules(unittest.TestCase):
    def test_combination_needs_two_helpful_knobs(self):
        base = {setting_name("trip"): 100.0, **{setting_name("trip", **{k: v}): 101.0 for k, v in tp.CHANGES}}
        base[setting_name("trip", c=3.0)] = 95.0
        self.assertIsNone(tp.combination(results(**base), "trip"))
        base[setting_name("trip", swarm=20)] = 98.0
        base[setting_name("trip", swarm=80)] = 97.0
        self.assertEqual(tp.combination(results(**base), "trip"), setting_name("trip", c=3.0, swarm=80))

    def rows(self, m, share):
        return [{"method": m, "credit_swarm": share, "credit_local_search": 0, "credit_final_polish": 1 - share}]

    def test_adopts_a_clear_winner(self):
        a, b = setting_name("trip"), setting_name("trips")
        r = tp.adopt(results(**{TODAY: 100.0, a: 99.0, b: 98.0}), self.rows(b, 0.9), [a, b])
        self.assertTrue(r["adopted"])
        self.assertEqual((r["tuned"], r["days_won"], r["days"]), (b, 10, 10))

    def test_keeps_today_when_the_winner_is_dearer(self):
        a = setting_name("trip")
        r = tp.adopt(results(**{TODAY: 100.0, a: 101.0}), self.rows(a, 0.9), [a])
        self.assertEqual((r["adopted"], r["tuned"]), (False, TODAY))

    def test_keeps_today_when_the_swarm_does_too_little(self):
        a = setting_name("trip")
        r = tp.adopt(results(**{TODAY: 100.0, a: 98.0}), self.rows(a, 0.8), [a])
        self.assertFalse(r["adopted"])

    def test_keeps_today_when_it_could_be_luck(self):
        a = setting_name("trip")
        t = results(**{TODAY: 100.0, a: 100.0})
        for i, k in enumerate(t[a]):
            t[a][k] += (5 if (i // 2) % 2 else -5.01)
        self.assertFalse(tp.adopt(t, self.rows(a, 0.9), [a])["adopted"])

    def test_failed_or_missing_runs_stop_the_pipeline(self):
        with self.assertRaises(RuntimeError):
            tp.check([{"error": "x", "method": "m", "instance": "d"}], 1)
        with self.assertRaises(RuntimeError):
            tp.check([{"error": ""}], 2)


class TestPause(unittest.TestCase):
    """The test days are only touched when --test is given."""

    def stages(self, argv):
        names = []

        def run(name, instances, methods, ablation=0, plans=False):
            names.append(name)
            return [{"method": m, "instance": f"d{d}", "seed": "1", "objective": str(1400 + 10 * i + d), "credit_swarm": 1,
                     "credit_local_search": 0, "credit_final_polish": 0} for i, m in enumerate(methods) for d in range(8)]

        with (mock.patch.object(tp, "run", run), mock.patch.object(tp, "say"), mock.patch.object(tp, "record"), mock.patch.object(tp, "check"), mock.patch.object(tp, "judge_plans"),
              mock.patch.object(tp, "load", return_value=[]), mock.patch("experiments.tuning_report.main") as report):
            tp.main(argv)
        self.assertEqual(report.call_count, 1)
        return names

    def test_stops_after_stage_3(self):
        self.assertEqual(self.stages([]), ["tune_trip_r1", "tune100_stage1", "tune100_stage2", "tune100_stage3"])

    def test_runs_the_test_when_asked(self):
        self.assertEqual(self.stages(["--test"])[-1], "test100")


if __name__ == "__main__":
    unittest.main()
