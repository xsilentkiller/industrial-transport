"""Independent plan evaluator (experiments/evaluate_plan.py) against the solver."""

from __future__ import annotations

import ast
import copy
import json
import tempfile
import unittest
from pathlib import Path

from experiments import evaluate_plan as ev
from src.data_loader import load_problem
from src.decoder import DecoderConfig, decode_tour

ROOT = Path(__file__).resolve().parents[1]
OSM = ROOT / "data" / "osm"


class TestEvaluator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.day = ev.read_day(OSM)
        data = load_problem(OSM)
        cls.sol = decode_tour(data, list(range(1, data.n_customers + 1)), DecoderConfig())
        cls.trips = [{"vehicle_id": t.vehicle_id, "customers": list(t.customers)} for t in cls.sol.trips]

    def problems(self, trips):
        return " | ".join(ev.evaluate(self.day, trips)["problems"])

    def test_uses_no_solver_code(self):
        tree = ast.parse(Path(ev.__file__).read_text(encoding="utf-8"))
        names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertFalse(names & {"src", "experiments", "numpy", "numba"}, names)

    def test_same_cost_as_the_solver(self):
        r = ev.evaluate(self.day, self.trips)
        self.assertAlmostEqual(r["real_cost"], self.sol.true_cost_eur, places=6)
        self.assertAlmostEqual(r["penalty"], self.sol.penalty, places=6)
        self.assertEqual(r["feasible"], self.sol.feasible)

    def test_ga_reference_plan(self):
        ref = json.loads((ROOT / "tests" / "data" / "ga_road_reference.json").read_text())
        day = ev.read_day(ROOT / "data" / "road_ga")
        ids = list(day["vehicles"])
        trips = [{"vehicle_id": ids[t["vehicle"]], "customers": t["customers"]} for t in ref["transports"]]
        self.assertAlmostEqual(ev.evaluate(day, trips)["real_cost"], ref["ga_cost"]["total_eur"], places=2)

    def test_missing_customer(self):
        t = copy.deepcopy(self.trips)
        gone = t[0]["customers"].pop()
        self.assertIn(f"customer {gone} is not visited", self.problems(t))

    def test_duplicate_and_unknown_customer(self):
        t = copy.deepcopy(self.trips)
        t[0]["customers"] += [t[1]["customers"][0], 999]
        self.assertIn("visited 2 times", self.problems(t))
        self.assertIn("unknown customer 999", self.problems(t))

    def test_overload(self):
        self.assertIn("over the", self.problems([{"vehicle_id": 1, "customers": list(range(1, 251))}]))

    def test_unknown_vehicle(self):
        t = copy.deepcopy(self.trips)
        t[0]["vehicle_id"] = 77
        self.assertIn("unknown vehicle 77", self.problems(t))

    def test_day_too_long(self):
        r = ev.evaluate(self.day, [{"vehicle_id": 5, "customers": [c]} for c in range(1, 251)])
        self.assertTrue(any("after the day end" in p for p in r["problems"]))
        self.assertFalse(r["feasible"])


class TestLockedFiles(unittest.TestCase):
    """A commit or a virus scanner may lock a result file for a moment."""

    def test_waits_until_the_file_is_free(self):
        from experiments.compare_methods import retry
        calls = []

        def write():
            calls.append(1)
            if len(calls) < 3:
                raise PermissionError("locked")
            return "ok"

        self.assertEqual(retry(write, wait=0), "ok")
        self.assertEqual(len(calls), 3)

    def test_gives_up_in_the_end(self):
        from experiments.compare_methods import retry

        def write():
            raise PermissionError("locked")

        with self.assertRaises(PermissionError):
            retry(write, tries=3, wait=0)


class TestPlanFiles(unittest.TestCase):
    def write(self, **reported):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        data = load_problem(OSM)
        sol = decode_tour(data, list(range(1, data.n_customers + 1)), DecoderConfig())
        rep = {"real_cost": sol.true_cost_eur, "penalty": sol.penalty, "feasible": int(sol.feasible), **reported}
        plan = {"instance_path": str(OSM), "reported": rep,
                "trips": [{"vehicle_id": t.vehicle_id, "customers": list(t.customers)} for t in sol.trips]}
        p = Path(tmp.name) / "plan.json"
        p.write_text(json.dumps(plan), encoding="utf-8")
        return p

    def test_honest_numbers_pass(self):
        self.assertEqual(ev.check_file(self.write())["differences"], [])

    def test_wrong_cost_is_found(self):
        self.assertIn("real_cost", " ".join(ev.check_file(self.write(real_cost=1.0))["differences"]))

    def job(self, **extra):
        from experiments.compare_methods import run_job
        row, _ = run_job({"method": "B_discrete", "instance": "osm", "path": str(OSM), "seed": 1, "freeze": False, "budget": 80, **extra})
        self.assertEqual(row["error"], "")
        return row

    def test_run_job_saves_its_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.job(plan_dir=tmp)
            files = list(Path(tmp).glob("*.json"))
            self.assertEqual(len(files), 1)
            r = ev.check_file(files[0])
            self.assertEqual((r["problems"], r["differences"]), ([], []))

    def test_run_job_without_plan_dir_saves_nothing(self):
        self.job()


if __name__ == "__main__":
    unittest.main()
