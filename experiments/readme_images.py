"""Pictures of the README, from the same code as the final report.

    python -m experiments.readme_images      # -> docs/images/

Diagrams and graphs are SVG files.  The two maps are photographed with Edge or
Chrome (JPEG), because they contain the OpenStreetMap picture.  The simulator
screenshot (simulator.png) is taken by hand.
"""

from __future__ import annotations

import csv
import re
import subprocess
import tempfile
from pathlib import Path

from experiments import final_how as fh
from experiments import final_method as fm
from experiments import final_problem as fp
from experiments import final_report as fr
from experiments import paper
from experiments import tuning_page as tp
from experiments.b_variants import TODAY

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
FONT = "'Segoe UI', Helvetica, Arial, sans-serif"


def standalone(svg: str, pad: int = 18) -> str:
    """An inline chart as a file of its own: white background, margin and fonts."""
    x, y, w, h = (float(v) for v in re.search(r'viewBox="([^"]+)"', svg)[1].split())
    box = f"{x - pad:g} {y - pad:g} {w + 2 * pad:g} {h + 2 * pad:g}"
    head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}" width="{w + 2 * pad:g}" height="{h + 2 * pad:g}" font-family="{FONT}"'
    svg = re.sub(r'<svg viewBox="[^"]+"', head, svg, count=1)
    i = svg.index(">") + 1
    return svg[:i] + f'<rect x="{x - pad:g}" y="{y - pad:g}" width="{w + 2 * pad:g}" height="{h + 2 * pad:g}" rx="12" fill="#ffffff"/>' + svg[i:]


def charts() -> dict[str, str]:
    n = paper.numbers()
    v, tuned = n["v"], n["tuned"]
    cur = v["curves"]
    return {"flowchart": fm.flow_chart(), "workflow": fm.work_flow(), "architecture": fm.architecture(), "data": fp.pipeline(), "route": fh.route_steps(),
            "days": fr.chart_days(v, tuned), "curve": fr.fc.curves(tp.CURVE_X, [(*fr.BASIC, cur[TODAY]), (*fr.TUNED, cur[tuned])], "scored plans")}


def maps() -> dict[str, str]:
    from src.data_loader import load_problem

    root = ROOT / "data" / "osm"
    data, base = load_problem(root), fh.Base()
    with open(root / "orders.csv", encoding="utf-8") as f:
        orders = list(csv.DictReader(f))
    with open(root / "locations.csv", encoding="utf-8") as f:
        addresses = [r["full_address"] for r in csv.DictReader(f)]
    ex = fh.example(data)
    symbol = f'<svg width="0" height="0" style="position:absolute"><defs>{base.symbol()}</defs></svg>'
    return {"map": fh.customer_map(base, data, orders, addresses), "two_opt": symbol + fh.two_opt_map(base, data, ex, fh.streets(data, root, [ex["old"], ex["new"]]))}


def photo(inner: str, path: Path) -> bool:
    """JPEG of an SVG with a browser; False without one."""
    from PIL import Image

    exe = paper.browser()
    if exe is None:
        return False
    w, h = (float(x) for x in re.findall(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', inner)[-1])
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page, png = Path(tmp) / "p.html", Path(tmp) / "p.png"
        page.write_text(f'<meta charset="utf-8"><body style="margin:0;background:#fff;font-family:{FONT}"><style>svg[viewBox]{{display:block;width:{w:.0f}px;height:{h:.0f}px}}</style>{inner}', encoding="utf-8")
        subprocess.run([str(exe), "--headless", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={Path(tmp) / 'u'}", f"--window-size={w:.0f},{h:.0f}", f"--screenshot={png}", page.as_uri()],
                       check=True, capture_output=True, timeout=120)
        Image.open(png).convert("RGB").save(path, quality=88, optimize=True)
    return True


def build(out: Path = OUT, pictures: bool = True) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for name, svg in charts().items():
        (out / f"{name}.svg").write_text(standalone(svg), encoding="utf-8")
    if pictures:
        for name, inner in maps().items():
            if not photo(inner, out / f"{name}.jpg"):
                print("no browser found, maps not renewed")
    return out


if __name__ == "__main__":
    print(build())
