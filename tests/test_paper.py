"""Short paper (experiments/paper.py): numbers, markup and both outputs, from the saved results."""

from __future__ import annotations

import re
import unittest

from experiments import paper


class TestPaper(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        blocks = paper.content(paper.numbers())
        cls.html, cls.tex = paper.render_html(blocks), paper.render_tex(blocks)

    def test_main_numbers(self) -> None:
        text = re.sub("<[^>]+>", "", self.html).replace("&nbsp;", " ")
        for s in ("1,421.0 EUR", "15.3 EUR (1.1 %)", "12.2 to 18.3 EUR", "84 of 100 days", "74.5 EUR", "1,200 plans", "p = 0.58", "8.6 × 10"):
            self.assertIn(s, text)
        self.assertNotIn("PyVRP", self.html + self.tex)
        n = paper.numbers()["v"]                          # the saving of IV.C belongs to the days of its start cost
        start = sum(n["start"].values()) / len(n["start"])
        self.assertEqual(len(n["start"]), 97)
        end = sum(n["mean"]["T_trips_c2_i0.2_s80"][d] for d in n["start"]) / 97
        self.assertAlmostEqual(start - end, sum(n["gain"]) / len(n["gain"]), places=6)
        self.assertIn("over the 97 days without a penalised start plan", text)

    def test_citations_and_references(self) -> None:
        cited = {k for m in re.findall(r"cite\{([^}]+)\}", self.tex) for k in m.split(",")}
        self.assertEqual(cited, set(paper.NUMBER))                       # every source is cited, nothing else is
        for kind in ("fig", "tab"):
            labels = set(re.findall(rf"label\{{({kind}:\w+)\}}", self.tex))
            self.assertEqual(labels, set(re.findall(rf"ref\{{({kind}:\w+)\}}", self.tex)))

    def test_sources_are_recent_and_in_order(self) -> None:
        years = {k: int(re.findall(r"\b(?:19|20)\d\d\b", t)[-1]) for k, t in paper.REFS}
        self.assertEqual([k for k, y in years.items() if y < 2021], ["pso"])      # only the original particle swarm is older
        seen = list(dict.fromkeys(k for m in re.findall(r"cite\{([^}]+)\}", self.tex) for k in m.split(",")))
        self.assertEqual(seen, [k for k, _ in paper.REFS])

    def test_separate_changes_and_soft_rules(self) -> None:
        n = paper.numbers()
        whole, both, block, more = n["separate"]
        self.assertEqual([round(x["mean"], 1) for x in (whole, both, block, more)], [-10.7, -11.2, 4.5, -0.5])
        self.assertEqual([x["n"] for x in (whole, both, block, more)], [20, 20, 8, 20])
        soft = n["soft"][n["tuned"]]
        self.assertEqual((soft["plans"], soft["volume_plans"], soft["trips"], soft["volume_trips"], soft["count"]), (500, 148, 8111, 172, 0))

    def test_tex_is_balanced(self) -> None:
        body = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", self.tex, flags=re.S)
        self.assertEqual(body.count("{") - body.count(r"\{"), body.count("}") - body.count(r"\}"))
        self.assertEqual(sorted(re.findall(r"\\begin\{(\w+)\}", self.tex)), sorted(re.findall(r"\\end\{(\w+)\}", self.tex)))
        self.assertEqual((body.count("$") - body.count(r"\$")) % 2, 0)
        self.assertIsNone(re.search(r"(?<!\\)%", body))
        self.assertNotIn("*", body.replace(r"\section*", ""))          # no mark is left over


if __name__ == "__main__":
    unittest.main()
