"""Reports after the test (experiments/benchmark_report.py) on made-up runs."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments import benchmark_report as br
from experiments import tuning_report as tr
from experiments.b_variants import TODAY


def write(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class TestBenchmarkReport(unittest.TestCase):
    def test_compare_uses_common_runs_and_day_means(self):
        a = {("d1", "1"): 90.0, ("d1", "2"): 110.0, ("d2", "1"): 80.0, ("d3", "1"): 1.0}
        b = {("d1", "1"): 100.0, ("d1", "2"): 100.0, ("d2", "1"): 100.0}
        c = br.compare(a, b)
        self.assertEqual((c["d"], c["days"], c["wins"]), ([0.0, -20.0], 2, 1))
        self.assertAlmostEqual(c["pct"], -10.0)

    def run_in(self, tmp: str, name: str):
        with (mock.patch.object(tr, "COMP", Path(tmp)), mock.patch.object(br, "BENCH", Path(tmp) / "bench"), mock.patch.object(br, "PRICE", Path(tmp) / "price")):
            return getattr(br, name)()

    def test_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(self.run_in(tmp, "benchmark"))
            test, bench = [], []
            for d in range(6):
                for s in range(1, 6):
                    for m, x in ((TODAY, 1440), (br.TUNED, 1420)):
                        test.append({"method": m, "instance": f"day_{d}", "seed": s, "freeze": 0, "real_cost": x + d, "objective": x + d, "feasible": 1,
                                     "runtime_s": 170, "start_cost": 1500, "error": ""})
                    bench.append({"instance": f"day_{d}", "seed": s, "real_cost": 1200, "objective": 4200, "feasible": 1, "fixed_real_cost": 1300 + d,
                                  "fixed_objective": 1300 + d, "fixed_penalty": 0, "fixed_feasible": 1, "short_trips": 3, "runtime_s": 190, "error": ""})
            write(Path(tmp) / "test100" / "runs.csv", test)
            write(Path(tmp) / "bench_pyvrp" / "runs.csv", bench)
            (Path(tmp) / "bench_pyvrp" / "rules.txt").write_text("rules", encoding="utf-8")
            out = self.run_in(tmp, "benchmark")
            text = (Path(tmp) / "bench" / "report.html").read_text(encoding="utf-8")
        self.assertAlmostEqual(out["vs_tuned"]["repair"]["diff"], -120.0)
        self.assertAlmostEqual(out["vs_tuned"]["basic"]["diff"], 20.0)
        self.assertEqual(out["missing"], 70)
        self.assertIn("PyVRP + repair is 120.0 € per day", text)
        self.assertIn("70 of 100 runs are missing", text)

    def test_trip_price_not_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(self.run_in(tmp, "trip_price"))

    def test_where_the_gain_comes_from(self):
        row = lambda m, start, cost, swarm: {"method": m, "setting": m, "instance": "day_8009", "seed": "1", "freeze": "0", "error": "", "start_cost": start, "objective": cost, "credit_swarm": swarm}  # noqa: E731
        got = br.sources([row("price_10", "1470", "1390", "78")], [row(br.TUNED, "1490", "1408", "79"), row(TODAY, "1", "1", "1")], "price_10")
        self.assertEqual(got, [["Tuned PSO", 1, 1490.0, 1408.0, 82.0, 79.0], ["price_10", 1, 1470.0, 1390.0, 80.0, 78.0]])

    def test_trip_price_without_a_winner(self):
        c = {"runs": 40, "mean": 1430.0, "tuned": 1420.0, "diff": 10.0, "low": 5.0, "high": 15.0, "wins": 1, "days": 8, "p": 0.02}
        res = {"control_identical": 8, "control_runs": 8, "best": "price_5", "choice": [{**c, "setting": "price_5"}],
               "diagnosis": [{"instance": "day_8001", "before": 1400.0, "after": 1300.0, "km_before": 800.0, "km_after": 700.0, "feasible_after": 1}]}
        row = {"setting": "price_5", "instance": "day_8001", "seed": 1, "trips": 13, "truck_trips": 1, "truck_fill_pct": 60, "distance_km": 800,
               "overtime_h": 0, "runtime_s": 170, "judge_ok": 1, "error": ""}
        with tempfile.TemporaryDirectory() as tmp:
            write(Path(tmp) / "trip_price" / "runs.csv", [row])
            (Path(tmp) / "trip_price" / "rules.txt").write_text("rules", encoding="utf-8")
            (Path(tmp) / "trip_price" / "result.json").write_text(json.dumps(res), encoding="utf-8")
            self.run_in(tmp, "trip_price")
            text = (Path(tmp) / "price" / "report.html").read_text(encoding="utf-8")
        self.assertIn("does not help", text)
        self.assertIn("saves <b>100.0 € (7.1 %)</b>", text)


if __name__ == "__main__":
    unittest.main()
