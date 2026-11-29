"""main.py solver choice: the discrete swarm (default) and the memetic PSO."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import main as main_module
from src.report import _summary_rows


def run_main(*extra):
    """Run main.py in a temp folder; returns (payload, stdout, report text)."""
    with tempfile.TemporaryDirectory() as out:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main_module.main(["--mode", "pso", "--dataset", "data/base", "--swarm", "4",
                                     "--no-geometry", "--no-sim", "--final-ls-budget", "5",
                                     "--output-dir", out, *extra])
        assert code == 0
        payload = json.loads(Path(out, "best_solution.json").read_text(encoding="utf-8"))
        report = Path(out, "report", "report.html").read_text(encoding="utf-8")
    return payload, buf.getvalue(), report


def usage_error(*extra):
    """Exit code and stderr; the temp folder keeps output/ safe if it does run."""
    err = io.StringIO()
    with (tempfile.TemporaryDirectory() as out, contextlib.redirect_stderr(err),
          contextlib.redirect_stdout(io.StringIO())):
        try:
            main_module.main(["--mode", "pso", "--dataset", "data/base", "--no-geometry",
                              "--output-dir", out, *extra])
        except SystemExit as e:
            return e.code, err.getvalue()
    return 0, err.getvalue()


class TestMethodChoice(unittest.TestCase):
    def test_default_is_the_discrete_swarm(self):
        payload, out, report = run_main("--evaluations", "8")
        cfg = payload["config"]
        self.assertEqual(cfg["method"], "swarm")
        self.assertEqual((cfg["swarm_size"], cfg["c1"], cfg["c2"], cfg["mutation_moves"]),
                         (4, 2.0, 2.0, 1))
        self.assertEqual(cfg["relink"], "trips")
        self.assertNotIn("local_search_interval", cfg)
        self.assertEqual(payload["check_errors"], [])
        customers = sorted(c for t in payload["best_solution"]["trips"] for c in t["customers"])
        self.assertEqual(customers, list(range(1, 251)))
        self.assertIn("Split-based discrete PSO", out)
        self.assertIn("none inside the loop", report)

    def test_memetic_still_available(self):
        payload, out, _ = run_main("--method", "memetic", "--iterations", "1", "--patience", "0")
        self.assertEqual(payload["config"]["method"], "memetic")
        self.assertEqual(payload["config"]["iterations"], 1)
        self.assertIn("random-key", out)

    def test_memetic_matches_the_solver_called_directly(self):
        from src.data_loader import load_problem
        from src.pso import MemeticPSO, PSOConfig
        direct = MemeticPSO(load_problem("data/base"), PSOConfig(
            swarm_size=4, iterations=1, patience=0, final_local_search_budget=5,
            verbose=False)).run()
        payload, _, _ = run_main("--method", "memetic", "--iterations", "1", "--patience", "0")
        self.assertEqual(payload["best_feasible_cost"], direct.best_feasible_score)

    def test_swarm_matches_the_solver_called_directly(self):
        from src.data_loader import load_problem
        from src.pso_discrete import DiscretePSO, DiscretePSOConfig
        direct = DiscretePSO(load_problem("data/base"), DiscretePSOConfig(
            swarm_size=4, max_evaluations=8, final_local_search_budget=5)).run()
        payload, _, _ = run_main("--evaluations", "8")
        self.assertEqual(payload["best_feasible_cost"], direct.best_feasible_score)

    def test_options_of_the_other_method_are_refused(self):
        for extra, flag in ((("--iterations", "5"), "--iterations"),
                            (("--ls-budget", "5"), "--ls-budget"),
                            (("--method", "memetic", "--evaluations", "5"), "--evaluations")):
            code, err = usage_error(*extra)
            self.assertEqual(code, 2, extra)
            self.assertIn(flag, err)

    def test_old_result_files_still_make_a_report(self):
        rows = {name: v for _, name, v in _summary_rows(
            {"config": {"local_search_interval": 1, "local_search_budget": 40}}, {})}
        self.assertEqual(rows["Local search"], "every 1 iterations, budget 40")


if __name__ == "__main__":
    unittest.main()
