"""Report of the 100-day tuning (experiments/tuning_report.py) on made-up runs."""

from __future__ import annotations

import csv
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments import tune_pipeline as tp
from experiments import tuning_report as tr
from experiments.b_variants import TODAY, setting_name

BEST = setting_name("trips", c=3.0)


def fake(comp: Path, name: str, methods: dict, n_days: int, frozen_days: int = 0) -> None:
    rnd = random.Random(name)
    rows, curves = [], {}
    for freeze, nd in ((0, n_days), (1, frozen_days)):
        for m, shift in methods.items():
            for d in range(nd):
                for s in tp.SEEDS:
                    x = 1400 + 10 * d + shift + rnd.gauss(0, 6) + (60 if freeze else 0)
                    rows.append({"method": m, "instance": f"day_{d}", "seed": s, "freeze": freeze, "real_cost": x, "penalty": 0, "objective": x,
                                 "feasible": 1, "evaluations": 20000, "iterations": 499, "runtime_s": 150, "start_cost": x + 70,
                                 "credit_swarm": 65, "credit_local_search": 0, "credit_final_polish": 5, "error": ""})
                    curves[f"{m}|day_{d}|{s}|{freeze}"] = [[40, x + 70], [10000, x + 20], [20000, x]]
    (comp / name).mkdir(parents=True)
    with open(comp / name / "runs.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (comp / name / "curves.json").write_text(json.dumps(curves), encoding="utf-8")


class TestReport(unittest.TestCase):
    def build(self, stages, decisions):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for args in stages:
            fake(root / "comparison", *args)
        with (mock.patch.object(tr, "COMP", root / "comparison"), mock.patch.object(tr, "TUNING", root / "tuning_result"),
              mock.patch.object(tr, "TESTING", root / "testing_result")):
            (root / "tuning_result").mkdir()
            (root / "tuning_result" / "decisions.json").write_text(json.dumps(decisions), encoding="utf-8")
            tr.main()
        return root

    def test_everything_finished(self):
        cands = {m: (0 if m == TODAY else -8 if m == BEST else 3) for m in tp.stage1_candidates("trips", "mixed")}
        d = {"candidate": BEST, "mean_difference": -8.0, "days_won": 18, "days": 20, "p": 0.001, "swarm_share": 0.93, "adopted": True, "tuned": BEST}
        root = self.build([("tune_trip_r1", {m: i for i, m in enumerate(tp.ROUND1)}, 4), ("tune100_stage1", cands, 8),
                           ("tune100_stage2", {TODAY: 0, BEST: -8}, 6), ("tune100_stage3", {TODAY: 0, BEST: -8}, 20),
                           ("test100", {TODAY: 0, BEST: -8}, 10, 3)], {"best_mode": "trips", "decision": d})
        text = (root / "tuning_result" / "report.html").read_text(encoding="utf-8")
        for part in ("The new setting is adopted", "Tuned PSO", "Good values", "effect_of_each_value", "stage3_day_by_day", "stage3_convergence"):
            self.assertIn(part, text)
        for f in ("runs.csv", "summary.csv", "decisions.json", "rules.md"):
            self.assertTrue((root / "tuning_result" / f).exists(), f)
        test = (root / "testing_result" / "report.html").read_text(encoding="utf-8")
        for part in ("Against Basic PSO", "Learning off", "learning_on_off", "convergence", "Seeds"):
            self.assertIn(part, test)
        self.assertEqual(len(list((root / "testing_result" / "charts").glob("*.png"))), 6)

    def page(self, root):
        text = (root / "tuning_result" / "index.html").read_text(encoding="utf-8")
        start = text.index("const D = ") + len("const D = ")
        return json.JSONDecoder().raw_decode(text[start:])[0]

    def test_web_page(self):
        d = {"candidate": BEST, "mean_difference": -8.0, "days_won": 80, "days": 80, "p": 0.001, "swarm_share": 0.93, "adopted": True, "tuned": BEST}
        root = self.build([("tune100_stage3", {TODAY: 0, BEST: -8}, 80)], {"decision": d})
        data = self.page(root)
        s3 = data["stages"][3]
        self.assertTrue(s3["complete"])
        self.assertEqual(data["decisions"]["decision"], d)
        self.assertEqual([r["name"] for r in s3["rows"]], [BEST, TODAY])
        self.assertAlmostEqual(s3["rows"][0]["vs"]["mean"], -8, delta=1.5)
        self.assertEqual(len(data["runs"]), 800)

    def test_web_page_shows_no_decision_before_stage_3_is_complete(self):
        root = self.build([("tune100_stage3", {TODAY: 0, BEST: -8}, 20)], {"decision": {"candidate": BEST, "tuned": BEST, "adopted": True, "mean_difference": -8.0,
                           "days_won": 20, "days": 20, "p": 0.001, "swarm_share": 0.93}})
        data = self.page(root)
        self.assertFalse(data["stages"][3]["complete"])
        self.assertNotIn("decision", data["decisions"])

    def test_half_finished(self):
        root = self.build([("tune_trip_r1", {m: i for i, m in enumerate(tp.ROUND1)}, 4)], {})
        text = (root / "tuning_result" / "report.html").read_text(encoding="utf-8")
        self.assertIn("No decision yet", text)
        self.assertIn("Not finished yet", text)
        self.assertFalse((root / "testing_result").exists())

    def test_default_kept(self):
        d = {"candidate": BEST, "mean_difference": 1.0, "days_won": 8, "days": 20, "p": 0.6, "swarm_share": 0.93, "adopted": False, "tuned": TODAY}
        root = self.build([("test100", {TODAY: 0}, 10, 3)], {"decision": d})
        self.assertIn("did not change the default", (root / "testing_result" / "report.html").read_text(encoding="utf-8"))

    def test_heavy_day_does_not_change_the_improvement(self):
        d = {"candidate": BEST, "mean_difference": -8.0, "days_won": 18, "days": 20, "p": 0.001, "swarm_share": 0.93, "adopted": True, "tuned": BEST}
        with tempfile.TemporaryDirectory() as tmp:
            comp = Path(tmp) / "comparison"
            fake(comp, "test100", {TODAY: 0, BEST: -8}, 10, 3)
            p = comp / "test100" / "runs.csv"
            with open(p, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                if r["instance"] == "day_9":
                    r["start_cost"], r["credit_swarm"] = 13000, 11500
            with open(p, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            with (mock.patch.object(tr, "COMP", comp), mock.patch.object(tr, "TUNING", Path(tmp) / "a"), mock.patch.object(tr, "TESTING", Path(tmp) / "b")):
                tr.testing({"decision": d})
            text = (Path(tmp) / "b" / "report.html").read_text(encoding="utf-8")
        self.assertIn("70.0 € cheaper than the best start plan", text)
        self.assertIn("thousands of €): day_9", text)

    def test_labels(self):
        self.assertEqual(tr.label(TODAY), "Basic PSO")
        self.assertEqual(tr.label("B_c2m1s40"), "Basic PSO")
        self.assertEqual(tr.label(setting_name("segment", swarm=80)), "random piece, swarm 80")


if __name__ == "__main__":
    unittest.main()
