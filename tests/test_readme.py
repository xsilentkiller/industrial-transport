"""README: every link and image exists and the main numbers are those of the saved results."""

from __future__ import annotations

import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from experiments import paper, readme_images

ROOT = Path(__file__).resolve().parents[1]


class TestReadme(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = (ROOT / "README.md").read_text(encoding="utf-8")

    def test_links_and_images_exist(self) -> None:
        for target in re.findall(r"\]\(([^)#]+)\)", self.text) + re.findall(r'src="([^"]+)"', self.text):
            if not target.startswith("https://"):
                self.assertTrue((ROOT / target).exists(), target)
        self.assertIn("](docs/DETAILS.md)", self.text)
        self.assertIn("](../README.md)", (ROOT / "docs" / "DETAILS.md").read_text(encoding="utf-8"))

    def test_images_are_valid_svg_files(self) -> None:
        for p in readme_images.OUT.glob("*.svg"):
            self.assertIn("http://www.w3.org/2000/svg", ET.parse(p).getroot().tag, p.name)
        self.assertEqual({p.stem for p in readme_images.OUT.glob("*.svg")}, set(readme_images.charts()))

    def test_numbers(self) -> None:
        n = paper.numbers()
        v, ci = n["v"], n["v"]["ci"]
        off, basic = paper.gap(n, n["tuned"]), paper.gap(n, paper.TODAY)
        for s in (f"{v['tuned']:,.1f} EUR", f"{v['basic']:,.1f} EUR", f"{-ci['mean']:.1f} EUR", f"{-ci['high']:.1f} to {-ci['low']:.1f} EUR", f"{ci['wins']} of {ci['n']} days",
                  f"+{sum(off) / len(off):.1f} EUR", f"+{sum(basic) / len(basic):.1f} EUR", f"{-n['separate'][0]['mean']:.1f} EUR", f"{-n['separate'][3]['mean']:.1f} EUR",
                  f"{n['judged']['plans']:,} of {n['judged']['plans']:,} plans"):
            self.assertIn(s, self.text)

    def test_short(self) -> None:
        self.assertLess(len(self.text.splitlines()), 230)
        self.assertNotIn("PyVRP", self.text)


if __name__ == "__main__":
    unittest.main()
