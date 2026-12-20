"""
Tiny dependency-free SVG chart writer (bar and line charts).

Produces small, crisp SVG files that render directly on GitHub.
"""
from html import escape

PALETTE = ["#2563eb", "#f97316", "#16a34a", "#9333ea", "#dc2626", "#0891b2"]
FONT = "font-family='Segoe UI,Helvetica,Arial,sans-serif'"


def _nice_max(v: float) -> float:
    if v <= 1:
        return 1.0
    if v < 100:  # keep 4 whole-number gridlines for small counts
        return float(-(-int(v * 1.08 + 0.999) // 4) * 4)
    mag = 10 ** (len(str(int(v))) - 1)
    for step in (1, 2, 2.5, 5, 10):
        if step * mag >= v:
            return step * mag
    return 10 * mag


def _frame(w, h, title, ymax, left, top, pw, ph, ylabel):
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' "
           f"width='{w}' height='{h}' {FONT}>",
           f"<rect width='{w}' height='{h}' fill='#ffffff'/>",
           f"<text x='{w/2}' y='24' text-anchor='middle' font-size='16' "
           f"font-weight='600' fill='#111827'>{escape(title)}</text>"]
    for i in range(5):
        val = ymax * i / 4
        y = top + ph - ph * i / 4
        out.append(f"<line x1='{left}' y1='{y:.1f}' x2='{left+pw}' y2='{y:.1f}' "
                   f"stroke='#e5e7eb'/>")
        lab = f"{val:,.0f}" if ymax >= 10 else f"{val:.2f}"
        out.append(f"<text x='{left-6}' y='{y+4:.1f}' text-anchor='end' "
                   f"font-size='11' fill='#6b7280'>{lab}</text>")
    if ylabel:
        out.append(f"<text transform='translate(14 {top+ph/2}) rotate(-90)' "
                   f"text-anchor='middle' font-size='11' fill='#374151'>"
                   f"{escape(ylabel)}</text>")
    return out


def bar_chart(path, labels, values, title, ylabel="", w=640, h=360,
              color=PALETTE[0], value_fmt="{:,.0f}"):
    left, top, right, bottom = 64, 44, 16, 64
    pw, ph = w - left - right, h - top - bottom
    ymax = _nice_max(max(values))
    out = _frame(w, h, title, ymax, left, top, pw, ph, ylabel)
    slot = pw / len(values)
    bw = slot * 0.62
    for i, (lab, v) in enumerate(zip(labels, values)):
        x = left + i * slot + (slot - bw) / 2
        bh = ph * v / ymax
        y = top + ph - bh
        out.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{bw:.1f}' "
                   f"height='{bh:.1f}' rx='3' fill='{color}'/>")
        out.append(f"<text x='{x+bw/2:.1f}' y='{y-5:.1f}' text-anchor='middle' "
                   f"font-size='11' fill='#111827'>{value_fmt.format(v)}</text>")
        out.append(f"<text x='{x+bw/2:.1f}' y='{top+ph+18}' text-anchor='middle' "
                   f"font-size='11' fill='#374151'>{escape(str(lab))}</text>")
    out.append("</svg>")
    with open(path, "w") as f:
        f.write("\n".join(out))


def line_chart(path, xlabels, series, title, ylabel="", w=640, h=360,
               xlabel="", markers=None):
    """series: dict name -> list of values. markers: list of (x_index, text)."""
    left, top, right, bottom = 64, 44, 16, 78
    pw, ph = w - left - right, h - top - bottom
    ymax = _nice_max(max(max(v) for v in series.values()))
    out = _frame(w, h, title, ymax, left, top, pw, ph, ylabel)
    n = len(xlabels)
    xs = [left + pw * i / (n - 1) for i in range(n)]
    step = max(1, n // 12)
    for i in range(0, n, step):
        out.append(f"<text x='{xs[i]:.1f}' y='{top+ph+18}' text-anchor='middle' "
                   f"font-size='11' fill='#374151'>{escape(str(xlabels[i]))}</text>")
    lx = left + 10
    for k, (name, vals) in enumerate(series.items()):
        c = PALETTE[k % len(PALETTE)]
        pts = " ".join(f"{x:.1f},{top+ph-ph*v/ymax:.1f}" for x, v in zip(xs, vals))
        out.append(f"<polyline points='{pts}' fill='none' stroke='{c}' "
                   f"stroke-width='2.5'/>")
        if n <= 24:
            for x, v in zip(xs, vals):
                out.append(f"<circle cx='{x:.1f}' cy='{top+ph-ph*v/ymax:.1f}' "
                           f"r='3' fill='{c}'/>")
        out.append(f"<rect x='{lx}' y='{h-22}' width='12' height='12' fill='{c}'/>")
        out.append(f"<text x='{lx+18}' y='{h-12}' font-size='12' fill='#111827'>"
                   f"{escape(name)}</text>")
        lx += 18 + 7 * len(name) + 28
    for xi, text in markers or []:
        x = xs[xi]
        out.append(f"<line x1='{x:.1f}' y1='{top}' x2='{x:.1f}' y2='{top+ph}' "
                   f"stroke='#dc2626' stroke-dasharray='4 3'/>")
        out.append(f"<text x='{x+4:.1f}' y='{top+12}' font-size='11' "
                   f"fill='#dc2626'>{escape(text)}</text>")
    if xlabel:
        out.append(f"<text x='{left+pw/2}' y='{top+ph+36}' text-anchor='middle' "
                   f"font-size='11' fill='#374151'>{escape(xlabel)}</text>")
    out.append("</svg>")
    with open(path, "w") as f:
        f.write("\n".join(out))
