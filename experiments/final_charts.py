"""SVG charts of the final report (experiments/final_report.py).

Every function returns one self-contained <svg> text, so the pages need no
image files, no script and no internet.  All charts share one look: 1000 units
wide, the same text sizes, orange = Tuned PSO, grey = Basic PSO.
Pointing at a mark shows its numbers (<title>).
"""

from __future__ import annotations

import html
import math

W = 1000
INK, SOFT, LINE, WASH = "#24343f", "#5a6b76", "#dbe3e6", "#eef3f4"
TUNED, BASIC, POLISH, ALERT = "#d9622b", "#8497a3", "#e9b89a", "#b4456f"
VANS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]
COSTS = {"Wages": "#486581", "Overtime premium": ALERT, "Fuel": "#829ab1", "Maintenance": "#bcccdc"}


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def text_on(color: str) -> str:
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return INK if 0.299 * r + 0.587 * g + 0.114 * b > 140 else "#ffffff"


def svg(height: float, body: list[str], label: str) -> str:
    return f'<svg viewBox="0 0 {W} {height:.0f}" role="img" aria-label="{esc(label)}">{"".join(body)}</svg>'


def text(x: float, y: float, s, anchor: str = "start", size: float = 14, color: str = SOFT, bold: bool = False) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" fill="{color}"'
            f'{" font-weight=" + chr(34) + "600" + chr(34) if bold else ""}>{esc(s)}</text>')


def line(x1: float, y1: float, x2: float, y2: float, color: str = LINE, w: float = 1, dash: str = "") -> str:
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{w}"'
            f'{" stroke-dasharray=" + chr(34) + dash + chr(34) if dash else ""}/>')


def rect(x: float, y: float, w: float, h: float, color: str, tip: str = "", extra: str = "") -> str:
    inner = f"<title>{esc(tip)}</title>" if tip else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" fill="{color}" {extra}>{inner}</rect>'


def dot(x: float, y: float, color: str, tip: str = "", r: float = 6) -> str:
    inner = f"<title>{esc(tip)}</title>" if tip else ""
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="#fff" stroke-width="1.5">{inner}</circle>'


def legend(items: list[tuple[str, str]], x: float, y: float) -> str:
    out = []
    for name, color in items:
        out += [rect(x, y - 10, 12, 12, color, extra='rx="2"'), text(x + 18, y, name)]
        x += 42 + 7.4 * len(name)
    return "".join(out)


def ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = max(hi - lo, 1e-9)
    raw = span / n
    base = 10 ** math.floor(math.log10(raw))
    step = min((m * base for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(span / s - n))
    first = math.ceil(lo / step - 1e-9)
    return [k * step for k in range(first, int(math.floor(hi / step + 1e-9)) + 1)]


def num(v: float) -> str:
    return f"{v:,.0f}" if abs(v - round(v)) < 1e-9 else f"{v:,.1f}"


def signed(v: float, digits: int = 1) -> str:
    return ("+" if v > 0 else "−" if v < 0 else "±") + f"{abs(v):,.{digits}f}"


# ---------------------------------------------------------------------------
# Charts used for every result
# ---------------------------------------------------------------------------
def day_bars(items: list[tuple[str, float, str]]) -> str:
    """One bar per day, sorted: (day, Tuned minus Basic, tooltip)."""
    items = sorted(items, key=lambda i: i[1])
    h, left, top, bottom = 330, 62, 40, 34
    lo, hi = min(0.0, items[0][1]), max(0.0, items[-1][1])
    pad = 0.06 * (hi - lo or 1)
    lo, hi = lo - pad, hi + pad
    y = lambda v: top + (hi - v) / (hi - lo) * (h - top - bottom)  # noqa: E731
    step = (W - left - 10) / len(items)
    wins = sum(v < 0 for _, v, _ in items)
    out = [legend([(f"Tuned PSO cheaper: {wins} days", TUNED), (f"Basic PSO cheaper: {len(items) - wins} days", BASIC)], left, 18)]
    for t in ticks(lo, hi):
        out += [line(left, y(t), W - 10, y(t)), text(left - 8, y(t) + 5, f"{signed(t, 0)} €" if t else "0 €", "end")]
    for i, (_, v, tip) in enumerate(items):
        out.append(rect(left + i * step + 0.12 * step, min(y(v), y(0)), 0.76 * step, abs(y(v) - y(0)), TUNED if v < 0 else BASIC, tip))
    out += [line(left, y(0), W - 10, y(0), INK, 1.4), text(left, h - 10, "biggest saving"), text(W - 10, h - 10, "biggest loss", "end")]
    return svg(h, out, "Difference to Basic PSO per day")


def curves(xs: list[float], series: list[tuple[str, str, list[float]]], xlabel: str) -> str:
    """Cost of the best plan during the search, one line per series."""
    h, left, top, bottom = 360, 74, 40, 50
    every = [v for _, _, ys in series for v in ys]
    lo, hi = min(every), max(every)
    pad = 0.07 * (hi - lo or 1)
    lo, hi = lo - pad, hi + pad
    right = W - 120
    x = lambda v: left + (v - xs[0]) / (xs[-1] - xs[0]) * (right - left)  # noqa: E731
    y = lambda v: top + (hi - v) / (hi - lo) * (h - top - bottom)  # noqa: E731
    out = [legend([(n, c) for n, c, _ in series], left, 18)]
    for t in ticks(lo, hi):
        out += [line(left, y(t), right, y(t)), text(left - 8, y(t) + 5, f"{num(t)} €", "end")]
    for t in ticks(xs[0], xs[-1], 5):
        out.append(text(x(t), h - 28, num(t), "middle"))
    out.append(text((left + right) / 2, h - 6, xlabel, "middle"))
    for name, color, ys in series:
        pts = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in zip(xs, ys))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round"><title>{esc(name)}</title></polyline>')
        out += [dot(x(xs[0]), y(ys[0]), color, f"{name}, start: {ys[0]:,.1f} €", 5), dot(x(xs[-1]), y(ys[-1]), color, f"{name}, end: {ys[-1]:,.1f} €")]
    ends = sorted(((y(ys[-1]), c, f"{ys[-1]:,.1f} €") for _, c, ys in series))
    last = -99.0
    for yy, _, s in ends:
        yy = max(yy, last + 19)
        out.append(text(right + 14, yy + 5, s, size=16, color=INK, bold=True))
        last = yy
    return svg(h, out, "Cost of the best plan during the search")


def stacked(rows: list[tuple[str, list[tuple[str, float, str]], str]], unit: str = "€", scale: float | None = None, left: float = 150) -> str:
    """Horizontal bars cut into parts: (name, [(part, value, colour)], text at the end)."""
    top, step = 34, 54
    h = top + step * len(rows) - 14
    biggest = scale or max(sum(v for _, v, _ in p) for _, p, _ in rows) or 1.0
    tail = max((len(t) for _, _, t in rows), default=0) * 8.2 + 22
    f = (W - left - tail) / biggest
    parts: dict[str, str] = {}
    for _, p, _ in rows:
        for n, _, c in p:
            parts.setdefault(n, c)
    out = [legend(list(parts.items()), left, 16)]
    for i, (name, p, end) in enumerate(rows):
        y, x = top + i * step, left
        out.append(text(left - 12, y + 23, name, "end", 15, INK))
        for n, v, c in p:
            out.append(rect(x, y, v * f - 2, 36, c, f"{name}, {n}: {v:,.1f} {unit}"))
            if v * f > 46:
                out.append(text(x + v * f / 2 - 1, y + 23, num(v) if unit != "€" else f"{v:,.1f}" if biggest < 200 else f"{v:,.0f}", "middle", 14, text_on(c)))
            x += v * f
        out.append(text(x + 10, y + 23, end, size=15, color=INK, bold=True))
    return svg(h, out, ", ".join(f"{n}: {e}" for n, _, e in rows))


def pairs(rows: list[tuple[str, float, float]], a: tuple[str, str], b: tuple[str, str]) -> str:
    """Two dots per row joined by a line: (name, value of a, value of b)."""
    left, right, top, step = 150, W - 90, 46, 26 if len(rows) > 8 else 38
    h = top + step * len(rows) + 34
    lo, hi = min(min(x, y) for _, x, y in rows), max(max(x, y) for _, x, y in rows)
    pad = 0.06 * (hi - lo or 1)
    lo, hi = lo - pad, hi + pad
    x = lambda v: left + (v - lo) / (hi - lo) * (right - left)  # noqa: E731
    out = [legend([a, b], left, 18)]
    for t in ticks(lo, hi, 6):
        out += [line(x(t), top - 12, x(t), h - 30), text(x(t), h - 10, f"{num(t)} €", "middle")]
    for i, (name, va, vb) in enumerate(rows):
        y = top + i * step + 4
        out += [text(left - 12, y + 5, name, "end", 14, INK), line(x(va), y, x(vb), y, "#b7c3c9", 3),
                dot(x(va), y, a[1], f"{name}, {a[0]}: {va:,.1f} €"), dot(x(vb), y, b[1], f"{name}, {b[0]}: {vb:,.1f} €"),
                text(W - 4, y + 5, f"{signed(vb - va)} €", "end", 14, SOFT)]
    return svg(h, out, f"{a[0]} and {b[0]}")


def start_end(items: list[tuple[str, float, float]]) -> str:
    """Best start plan and final plan of every day, sorted by the start."""
    items = sorted(items, key=lambda i: i[1])
    h, left, top, bottom = 360, 74, 40, 34
    lo, hi = min(min(a, b) for _, a, b in items), max(max(a, b) for _, a, b in items)
    pad = 0.05 * (hi - lo or 1)
    lo, hi = lo - pad, hi + pad
    y = lambda v: top + (hi - v) / (hi - lo) * (h - top - bottom)  # noqa: E731
    step = (W - left - 20) / len(items)
    out = [legend([("best start plan", BASIC), ("after the search (Tuned PSO)", TUNED)], left, 18)]
    for t in ticks(lo, hi):
        out += [line(left, y(t), W - 10, y(t)), text(left - 8, y(t) + 5, f"{num(t)} €", "end")]
    r = 4.5 if len(items) > 40 else 6
    for i, (day, a, b) in enumerate(items):
        x = left + (i + 0.5) * step
        tip = f"{day}: start {a:,.1f} €, end {b:,.1f} €, saved {a - b:,.1f} €"
        out += [line(x, y(a), x, y(b), "#c9d3d7", 2), dot(x, y(a), BASIC, tip, r), dot(x, y(b), TUNED, tip, r)]
    out.append(text((left + W) / 2, h - 8, f"{len(items)} days, sorted by the cost of the start plan", "middle"))
    return svg(h, out, "Best start plan and final plan per day")


def histogram(values: list[float], bins: int = 18, unit: str = "€", xlabel: str = "saved against the best start plan of the same run", what: str = "runs") -> str:
    h, left, top, bottom = 300, 62, 30, 50
    lo, hi = min(values), max(values)
    w = (hi - lo) / bins or 1
    counts = [0] * bins
    for v in values:
        counts[min(bins - 1, int((v - lo) / w))] += 1
    peak = max(counts)
    x = lambda v: left + (v - lo) / (hi - lo or 1) * (W - left - 20)  # noqa: E731
    y = lambda c: top + (peak - c) / peak * (h - top - bottom)  # noqa: E731
    out = []
    for t in ticks(0, peak, 4):
        out += [line(left, y(t), W - 20, y(t)), text(left - 8, y(t) + 5, num(t), "end")]
    for i, c in enumerate(counts):
        out.append(rect(x(lo + i * w) + 1, y(c), x(lo + w) - x(lo) - 2, y(0) - y(c), TUNED, f"{lo + i * w:,.4g} to {lo + (i + 1) * w:,.4g} {unit}: {c} {what}"))
    mean = sum(values) / len(values)
    out += [line(x(mean), top - 8, x(mean), y(0), INK, 2), text(x(mean) + 8, top + 4, f"average {mean:,.{1 if mean >= 10 else 2}f} {unit}", size=15, color=INK, bold=True)]
    out += [text(x(t), h - 28, f"{num(t)} {unit}", "middle") for t in ticks(lo, hi, 7)]
    out.append(text((left + W) / 2, h - 6, xlabel, "middle"))
    return svg(h, out, f"Histogram: {xlabel}")


def forest(rows: list[tuple[str, float, float, float, str, str]], left: float = 330) -> str:
    """Difference with its 95 % interval: (name, mean, low, high, colour, text at the end)."""
    top, step, right = 40, 32, W - 150
    h = top + step * len(rows) + 30
    lo, hi = min(0.0, min(r[2] for r in rows)), max(0.0, max(r[3] for r in rows))
    pad = 0.05 * (hi - lo or 1)
    lo, hi = lo - pad, hi + pad
    x = lambda v: left + (v - lo) / (hi - lo) * (right - left)  # noqa: E731
    out = [text(x(0) - 10, 16, "← cheaper", "end"), text(x(0) + 10, 16, "more expensive →")]
    for t in ticks(lo, hi, 6):
        out += [line(x(t), top - 14, x(t), h - 28), text(x(t), h - 8, f"{signed(t, 0)} €" if t else "0 €", "middle")]
    out.append(line(x(0), top - 14, x(0), h - 28, INK, 1.4))
    for i, (name, mean, low, high, color, end) in enumerate(rows):
        y = top + i * step + 6
        out += [text(left - 14, y + 5, name, "end", 14, INK), line(x(low), y, x(high), y, color, 3),
                dot(x(mean), y, color, f"{name}: {signed(mean)} € ({signed(low)} to {signed(high)})", 7), text(W - 4, y + 5, end, "end", 14, INK)]
    return svg(h, out, "Differences with their 95 % intervals")


# ---------------------------------------------------------------------------
# Charts of one day
# ---------------------------------------------------------------------------
def timeline(vans: list[dict], start: float, shift_end: float, day_end: float | None, clock) -> str:
    """vans: {name, color, trips: [(label, hours, tip)], last, overtime}; hours are clock hours."""
    left, right, top, step = 130, W - 190, 46, 54
    h = top + step * len(vans) + 34
    end = max([day_end or 0, shift_end + 0.5] + [start + sum(t[1] for t in v["trips"]) for v in vans])
    x = lambda v: left + (v - start) / (end - start) * (right - left)  # noqa: E731
    out = ['<defs><pattern id="ot" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="2.4" height="7" fill="#fff" fill-opacity=".55"/></pattern></defs>']
    for t in range(int(start), int(end) + 1, 2):
        out += [line(x(t), top - 8, x(t), h - 30), text(x(t), h - 8, f"{t:02d}:00", "middle")]
    for i, v in enumerate(vans):
        y, at = top + i * step, start
        out.append(text(left - 12, y + 24, v["name"], "end", 15, INK))
        for label, hours, tip in v["trips"]:
            a, b = x(at), x(at + hours)
            out.append(rect(a, y, b - a - 2, 36, v["color"], tip))
            if at + hours > shift_end:
                a2 = max(a, x(shift_end))
                out.append(rect(a2, y, b - a2 - 2, 36, "url(#ot)", tip))
            if b - a > 34:
                out.append(f'<text x="{(a + b) / 2 - 1:.1f}" y="{y + 23}" text-anchor="middle" font-size="13" font-weight="600" fill="{text_on(v["color"])}" '
                           f'stroke="{v["color"]}" stroke-width="5" paint-order="stroke">{esc(label if b - a > 92 else label.split(" ")[0])}</text>')
            at += hours
        if v["trips"]:
            if v["last"] is not None:
                lx = x(v["last"])
                out.append(f'<path d="M{lx - 6:.1f},{y - 9} h12 l-6,9 z" fill="{INK}"><title>last delivery {clock(v["last"])}</title></path>')
            out += [text(right + 12, y + 17, f"back {clock(at)}", size=14, color=INK, bold=True),
                    text(right + 12, y + 35, f"{v['overtime']:.1f} h overtime" if v["overtime"] > 0.005 else "no overtime", size=13)]
        else:
            out.append(text(left + 8, y + 24, "not used"))
    out += [line(x(shift_end), top - 14, x(shift_end), h - 30, INK, 1.5, "5 4"), text(x(shift_end), top - 22, f"shift ends {clock(shift_end)}", "middle", 13, INK)]
    if day_end:
        out += [line(x(day_end), top - 14, x(day_end), h - 30, ALERT, 2), text(x(day_end), top - 22, f"back by {clock(day_end)}", "middle", 13, INK)]
    return svg(h, out, "Working day of every van")


def capacity(trips: list[dict], reserve: float) -> str:
    """trips: {name, color, volume %, weight %, customers}."""
    left, right, top, step = 130, W - 60, 46, 28
    h = top + step * len(trips) + 34
    x = lambda v: left + v / 105 * (right - left)  # noqa: E731
    out = [legend([("bar = cargo volume, colour = van", "#9aa9b2")], left, 18), dot(left + 292, 13, "#ffffff", r=6).replace('stroke="#fff"', f'stroke="{INK}"'),
           text(left + 306, 18, "dot = weight"), rect(x(reserve), top - 8, x(100) - x(reserve), h - top - 22, "#f6e3ea"),
           text(x(reserve) - 6, top - 14, f"reserve from {reserve:.0f} %", "end", 13)]
    for t in range(0, 101, 20):
        out += [line(x(t), top - 8, x(t), h - 30, INK if t == 100 else LINE, 1.5 if t == 100 else 1), text(x(t), h - 8, f"{t} %", "middle")]
    for i, t in enumerate(trips):
        y = top + i * step
        tip = f"{t['name']}: {t['volume']:.0f} % volume, {t['weight']:.0f} % weight, {t['customers']} customers"
        out += [text(left - 12, y + 15, t["name"], "end", 13, INK), rect(x(0), y, x(t["volume"]) - x(0), 20, t["color"], tip),
                dot(x(t["weight"]), y + 10, "#ffffff", tip, 5).replace('stroke="#fff"', f'stroke="{INK}"'),
                text(x(t["volume"]) - 6, y + 15, f"{t['volume']:.0f} %", "end", 13, text_on(t["color"])),
                text(W - 4, y + 15, f"{t['customers']} cust.", "end", 13, INK)]
    return svg(h, out, "Cargo space used per trip")


def maps(panels: list[dict], depot: tuple[float, float], others: list[tuple[float, float]]) -> str:
    """Small maps in one frame. panels: {title, lines: [(colour, dash, [(x, y)])], stops: [(colour, x, y)], marks: [(label, x, y)]}."""
    pts = others + [depot] + [p for q in panels for ln in q["lines"] for p in ln[2]]
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    gap, cols = 16, 3
    w = (W - gap * (cols - 1)) / cols
    f = (w - 16) / (x1 - x0 or 1)
    mh = (y1 - y0) * f + 16
    rows = -(-len(panels) // cols)
    out = []
    for i, q in enumerate(panels):
        ox, oy = (i % cols) * (w + gap), (i // cols) * (mh + 44) + 28
        px = lambda v: ox + 8 + (v - x0) * f  # noqa: E731
        py = lambda v: oy + 8 + (y1 - v) * f  # noqa: E731
        out += [text(ox, oy - 9, q["title"], size=15, color=INK, bold=True), rect(ox, oy, w, mh, "#ffffff", extra=f'stroke="{LINE}"')]
        out += [f'<circle cx="{px(a):.1f}" cy="{py(b):.1f}" r="1.6" fill="#cdd6da"/>' for a, b in others]
        for color, dash, points in q["lines"]:
            d = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in points)
            out.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{1.1 if i == 0 else 1.9}"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>')
        out += [f'<circle cx="{px(a):.1f}" cy="{py(b):.1f}" r="{2.2 if i == 0 else 3.4}" fill="{c}" stroke="#fff" stroke-width=".6"/>' for c, a, b in q["stops"]]
        out += [f'<text x="{px(a) + 6:.1f}" y="{py(b) - 5:.1f}" font-size="13" font-weight="600" fill="{INK}" stroke="#fff" stroke-width="4" paint-order="stroke">{esc(s)}</text>' for s, a, b in q["marks"]]
        dx, dy = px(depot[0]), py(depot[1])
        out.append(f'<path d="M{dx - 7:.1f},{dy + 6:.1f} v-8 l7,-6 l7,6 v8 z" fill="{INK}" stroke="#fff"><title>depot</title></path>')
    return svg(rows * (mh + 44), out, "Routes of all vans and of every van")


# ---------------------------------------------------------------------------
# Diagrams of the problem page
# ---------------------------------------------------------------------------
ACCENT = {"#fdf1ea": TUNED, "#e6eef0": "#4f7d96", "#eef3ea": "#7a9a5e", "#fcfdfd": "#a9b7bf"}


def elbow(points: list[tuple[float, float]], color: str = SOFT, w: float = 2, r: float = 9) -> str:
    """An arrow along the points, with round corners."""
    d = f"M{points[0][0]:.1f},{points[0][1]:.1f}"
    for a, b, c in zip(points, points[1:], points[2:]):
        la, lc = math.dist(a, b), math.dist(b, c)
        k, m = min(r, la / 2) / (la or 1), min(r, lc / 2) / (lc or 1)
        d += f" L{b[0] + (a[0] - b[0]) * k:.1f},{b[1] + (a[1] - b[1]) * k:.1f} Q{b[0]:.1f},{b[1]:.1f} {b[0] + (c[0] - b[0]) * m:.1f},{b[1] + (c[1] - b[1]) * m:.1f}"
    return f'<path d="{d} L{points[-1][0]:.1f},{points[-1][1]:.1f}" fill="none" stroke="{color}" stroke-width="{w}" marker-end="url(#ar)"/>'


def boxes(items: list[tuple[float, float, float, float, str, list[str], str]], arrows: list, height: float, label: str) -> str:
    """Cards (x, y, width, height, title, lines, colour) with arrows (x1, y1, x2, y2) or lists of points.  A title like "3 Tune" gets a number badge."""
    out = [f'<defs><marker id="ar" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0.5 L9.5,5 L0,9.5 z" fill="{SOFT}"/></marker></defs>']
    out += [elbow(list(a) if isinstance(a, list) else [(a[0], a[1]), (a[2], a[3])]) for a in arrows]
    for x, y, w, h, title, lines, color in items:
        bar = ACCENT.get(color)
        out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="10" fill="{bar or color}" stroke="{LINE}" stroke-width="1.4"/>')
        if bar:                                     # white card on the coloured one, so a coloured edge stays at the left
            out += [f'<path d="M{x + 6:.1f},{y:.1f} H{x + w - 10:.1f} a10,10 0 0 1 10,10 V{y + h - 10:.1f} a10,10 0 0 1 -10,10 H{x + 6:.1f} z" fill="#ffffff"/>',
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="10" fill="none" stroke="{LINE}" stroke-width="1.4"/>']
        number, _, rest = title.partition(" ")
        tx = x + 18
        if bar and number.isdigit():
            out += [f'<circle cx="{x + 30:.1f}" cy="{y + 25:.1f}" r="13" fill="{bar}"/>', text(x + 30, y + 30, number, "middle", 13, "#ffffff", True)]
            title, tx = rest, x + 52
        out.append(text(tx, y + 30, title, size=16, color=INK, bold=True))
        out += [text(x + 18, y + 53 + 19 * i, s, size=13.5) for i, s in enumerate(lines)]
    return svg(height, out, label)
