"""Final report (experiments/final_report.py): built from the saved results into a temporary folder."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from experiments import final_charts as fc
from experiments import final_how as fh
from experiments import final_problem as fp
from experiments import final_report as fr

SOURCES = ("testing_result/report.html", "tuning_result/index.html", "report/report.html", "best_solution.json")


def digest() -> list[str]:
    return [hashlib.sha256((fr.ROOT / "output" / n).read_bytes()).hexdigest() for n in SOURCES]


class TestFinalReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.before = digest()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = fr.build(Path(cls.tmp.name))
        cls.pages = {f: (cls.out / f).read_text(encoding="utf-8") for f, _ in fr.PAGES}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_originals_are_untouched(self) -> None:
        self.assertEqual(digest(), self.before)

    def test_links_and_menu(self) -> None:
        for name, text in self.pages.items():
            for href in re.findall(r'href="([^"#]+)"', text):
                if href.startswith(("https://", "data:")):
                    continue
                self.assertTrue((self.out / href).exists(), f"{name}: {href}")
            self.assertEqual(text.count("aria-current=page"), 1)
            self.assertIn("In short", text)
            self.assertIsNone(re.search(r"(src=|url\()[\"']?http|<link|<script", text))   # opens without the internet
            for word in ("Usama Sajjad", "Hima Prasanna", fp.GIT):
                self.assertIn(word, text)
        self.assertIn('data-theme="light"', (self.out / "tuning_details.html").read_text(encoding="utf-8"))

    def test_every_graph_has_a_conclusion_and_is_valid(self) -> None:
        for name, text in self.pages.items():
            charts = re.findall(r"<svg.*?</svg>", text, re.S)
            if name == "index.html":
                self.assertEqual(charts, [])         # no graphs on the home page
            else:
                self.assertGreater(len(charts), 2, name)
            self.assertGreaterEqual(text.count("<b>Conclusion:</b>"), len(charts), name)
            for c in charts:
                ET.fromstring(c)
            for bad in ("nan", "None", "PyVRP"):
                self.assertIsNone(re.search(rf"\b{bad}\b", re.sub(r"<style>.*?</style>", "", text, flags=re.S).replace("None of", "")), f"{name}: {bad}")

    def test_shared_graphs_in_both_reports(self) -> None:
        for title in ("Day by day", "How the cost falls", "Before and after", "How much one run saves", "Who makes the improvement", "Does it depend on luck"):
            for f in ("final_test.html", "tuning.html"):
                self.assertIn(title, self.pages[f])

    def test_numbers(self) -> None:
        for s in ("1,421.0 €", "1,436.3 €", "84 of 100", "15.3 €", "12.2 to 18.3 €"):
            self.assertIn(s, self.pages["index.html"])
            self.assertIn(s, self.pages["final_test.html"])
        self.assertIn("71 of 80", self.pages["tuning.html"])

    def test_problem_page(self) -> None:
        text = self.pages["problem.html"]
        for part in ("how", "constraints", "data", "schema", "formulas", "architecture", "workflow", "method", "code", "research"):
            self.assertIn(f'id="{part}"', text)
        for s in ("500 € per missing customer", "orders.py", "item_ids", "10.1016/j.cor.2021.105643", "real cost ="):
            self.assertIn(s, text)

    def test_map_is_openstreetmap(self) -> None:
        text = self.pages["problem.html"]
        self.assertEqual(text.count('id="osm"'), 1)      # one picture, used by both maps
        self.assertIn("© OpenStreetMap contributors", text)
        base = fh.Base()
        x, y = base.xy(47.405, 19.11)                     # the depot lies inside the picture
        self.assertTrue(0 < x < 1 and 0 < y < base.ratio)

    def test_two_opt_example(self) -> None:
        from src.data_loader import load_problem

        ex = fh.example(load_problem(fr.ROOT / "data" / "osm"))
        self.assertEqual(sorted(ex["old"]), sorted(ex["new"]))
        self.assertLess(ex["eur"][1], ex["eur"][0])
        self.assertLessEqual(ex["after"], ex["before"])
        saved = json.loads((fh.MAP / "two_opt_routes.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["orders"], [ex["old"], ex["new"]])        # the saved street lines belong to this example
        self.assertEqual(saved["summary"]["unroutable"], 0)
        self.assertIn("The lines follow the streets.", self.pages["problem.html"])

    def test_day_page_shows_the_litres(self) -> None:
        text = self.pages["day.html"]
        self.assertEqual(text.count(">Litres</th>"), 2)                 # vans and trips
        litres = float(re.search(r"<b>([\d.]+) litres</b>", text)[1])
        trips = [float(x) for x in re.findall(r'<tr><td class="l">T\d+</td><td class="l">[^<]+</td><td>\d+</td><td>[\d.]+</td><td>([\d.]+)</td>', text)]
        self.assertAlmostEqual(sum(trips), litres, delta=0.1)

    def test_pages_for_the_simulator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            site = fr.publish(self.out, Path(tmp) / "reports")
            for p in site.glob("*.html"):
                text = p.read_text(encoding="utf-8")
                if p.name != "route_map.html":
                    self.assertEqual(text.count('href="../index.html">Simulator</a>'), 1, p.name)
                for href in re.findall(r'href="([^"#]+)"', text) if p.name in self.pages else []:
                    if not href.startswith(("https://", "data:", "../")):
                        self.assertTrue((site / href).exists(), f"{p.name}: {href}")
            self.assertTrue((site / "paper.pdf").exists())
        self.assertIn('href="paper.pdf"', self.pages["index.html"])
        self.assertNotIn("../index.html", self.pages["index.html"])      # only in the copy for the simulator

    def test_removed_parts(self) -> None:
        for name, text in self.pages.items():
            self.assertNotIn("python -m experiments.final_report", text, name)
            self.assertNotIn("What we do not claim", text, name)

    def test_pseudocode_matches_the_defaults(self) -> None:
        from src.pso_discrete import DiscretePSOConfig

        c = DiscretePSOConfig()
        self.assertEqual((c.swarm_size, c.max_evaluations, c.inertia, c.c1, c.c2, c.final_local_search_budget, c.relink, c.mutation_moves), (80, 20000, 0.2, 2.0, 2.0, 150, "trips", 1))

    def test_schemas_match_the_files(self) -> None:
        for name, _, columns in fp.SCHEMAS:
            for folder in ("data/osm", "data/base"):
                p = fr.ROOT / folder / name
                if p.exists() and name.endswith(".csv") and isinstance(columns, list):
                    self.assertEqual(p.read_text(encoding="utf-8-sig").splitlines()[0].split(","), columns, name)

    def test_ticks(self) -> None:
        self.assertEqual(fc.ticks(0, 100, 5), [0, 20, 40, 60, 80, 100])
        self.assertEqual(fc.signed(-1.25), "−1.2")


if __name__ == "__main__":
    unittest.main()
