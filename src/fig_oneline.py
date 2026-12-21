"""Figure 1: campus one-line with measurement points and control boundaries.

Plain engineering style: black ink, gray annotations, one accent for measurement points,
dashed boxes for control boundaries. Ratings mirror model/campus.dss (study assumptions).
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

INK = "#0b0b0b"
GRAY = "#52514e"
LIGHT = "#9a9994"
ACCENT = "#2a78d6"
SURFACE = "#ffffff"
LW = 1.6
BUS_LW = 5

OUT = Path(__file__).resolve().parents[1] / "figures" / "fig1_oneline.png"


def line(ax, xs, ys, lw=LW, color=INK, **kw):
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt", zorder=2, **kw)


def text(ax, x, y, s, size=9, color=INK, weight="normal", zorder=5, **kw):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, zorder=zorder, **kw)


def breaker(ax, x, y, s=1.6):
    ax.add_patch(Rectangle((x - s / 2, y - s / 2), s, s, fc=SURFACE, ec=INK, lw=LW, zorder=3))


def transformer(ax, x, y, r=2.6):
    ax.add_patch(Circle((x, y + r * 0.7), r, fc="none", ec=INK, lw=LW, zorder=3))
    ax.add_patch(Circle((x, y - r * 0.7), r, fc="none", ec=INK, lw=LW, zorder=3))


def source(ax, x, y, r=2.8):
    import numpy as np

    ax.add_patch(Circle((x, y), r, fc=SURFACE, ec=INK, lw=LW, zorder=3))
    t = np.linspace(-1, 1, 60)
    ax.plot(x + t * r * 0.6, y + 0.35 * r * np.sin(np.pi * t), color=INK, lw=1.2, zorder=4)


def impedance(ax, x, y_top, y_bot, w=1.4):
    h = y_top - y_bot
    ax.add_patch(Rectangle((x - w / 2, y_bot), w, h, fc=SURFACE, ec=INK, lw=LW, zorder=3))


def load_arrow(ax, x, y, w=1.6, h=2.2):
    ax.add_patch(Polygon([(x - w, y), (x + w, y), (x, y - h)], closed=True,
                         fc=SURFACE, ec=INK, lw=LW, zorder=3))


def converter(ax, x, y, label_top, label_bot, s=5.0):
    ax.add_patch(Rectangle((x - s / 2, y - s / 2), s, s, fc=SURFACE, ec=INK, lw=LW, zorder=3))
    ax.plot([x - s / 2, x + s / 2], [y - s / 2, y + s / 2], color=INK, lw=0.9, zorder=4)
    text(ax, x - s / 2 + 0.4, y + s / 2 - 0.5, label_top, size=7, va="top")
    text(ax, x + s / 2 - 0.4, y - s / 2 + 0.4, label_bot, size=7, ha="right", va="bottom")


def battery(ax, x, y):
    for dy, half in ((0.9, 2.2), (-0.1, 1.2), (-1.1, 2.2), (-2.1, 1.2)):
        line(ax, [x - half, x + half], [y + dy, y + dy], lw=LW + (0.6 if half < 2 else 0))


def meas(ax, x, y, n):
    ax.add_patch(Circle((x, y), 1.25, fc=ACCENT, ec=SURFACE, lw=1.5, zorder=6))
    text(ax, x, y - 0.05, str(n), size=8, color="white", weight="bold",
         ha="center", va="center", zorder=7)


def boundary(ax, x0, y0, x1, y1, label, label_side="top"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=1.0",
                                fc="none", ec=LIGHT, lw=1.1, ls=(0, (4, 3)), zorder=1))
    ly = y1 - 1.2 if label_side == "top" else y0 + 1.0
    text(ax, x0 + 1.2, ly, label, size=7.5, color=GRAY, va="top" if label_side == "top" else "bottom")


def capacitor(ax, x, y_bus, s=1.6):
    """Shunt capacitor hanging from a bus: breaker, plates, grounded."""
    line(ax, [x, x], [y_bus, 24.4])
    breaker(ax, x, 27.0)
    line(ax, [x - s, x + s], [24.4, 24.4], lw=LW + 0.4)
    line(ax, [x - s, x + s], [23.5, 23.5], lw=LW + 0.4)
    line(ax, [x, x], [23.5, 21.6])
    for dy, half in ((0, 1.2), (-0.55, 0.75), (-1.1, 0.3)):
        line(ax, [x - half, x + half], [21.6 + dy, 21.6 + dy], lw=1.2)


def draw(out: Path = OUT, cap_label: str = "35–53 MVAr") -> Path:
    fig, ax = plt.subplots(figsize=(11, 8.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 82)
    ax.set_aspect("equal")
    ax.axis("off")

    # Header and legend
    text(ax, 2, 80, "Figure 1. Campus one-line: measurement points and control boundaries",
         size=12, weight="bold", va="top")
    text(ax, 2, 77, "Balanced positive-sequence model solved as successive DSS-Python snapshots. "
         "All ratings and settings are study assumptions.", size=8.5, color=GRAY, va="top")
    meas(ax, 3.2, 73.2, "#")
    text(ax, 5.2, 73.2, "Recorded quantity (table at right)", size=8, color=GRAY, va="center")
    boundary(ax, 31, 72.0, 36, 74.4, "")
    text(ax, 37, 73.2, "Control boundary (mitigation under test)", size=8, color=GRAY, va="center")

    xm = 30  # main vertical

    # Utility source and Thevenin impedance
    source(ax, xm, 66)
    text(ax, xm + 4.2, 67.2, "Utility · 60 Hz Thévenin source", size=9, weight="bold")
    text(ax, xm + 4.2, 64.6, "1.0 pu open circuit · X/R = 10", size=8, color=GRAY)
    line(ax, [xm, xm], [63.2, 60.5])
    impedance(ax, xm, 60.5, 56.5)
    text(ax, xm + 2.2, 59.2, "Z_th = 115² / MVA_sc", size=8)
    text(ax, xm + 2.2, 56.9, "300 · 500 · 1,000 · 2,000 · 5,000 MVA", size=8, color=GRAY)
    line(ax, [xm, xm], [56.5, 52])

    # POI bus
    line(ax, [xm - 12, xm + 12], [52, 52], lw=BUS_LW)
    text(ax, xm - 12.5, 52, "POI · 115 kV", size=9, weight="bold", ha="right", va="center")
    meas(ax, xm + 13.8, 52, 1)

    # Transformer HV terminal: import measurement and sign arrow
    line(ax, [xm, xm], [52, 41.5])
    breaker(ax, xm, 48.6)
    meas(ax, xm - 2.6, 45.4, 2)
    ax.annotate("", xy=(xm + 1.6, 43.6), xytext=(xm + 1.6, 47.2),
                arrowprops={"arrowstyle": "-|>", "color": ACCENT, "lw": 1.2}, zorder=5)
    text(ax, xm + 2.6, 45.4, "+ import", size=7.5, color=ACCENT, va="center")
    transformer(ax, xm, 38.2)
    text(ax, xm + 4.2, 39.6, "T1 · 150 MVA · 115/34.5 kV", size=9, weight="bold")
    text(ax, xm + 4.2, 37.1, "Z = 10 %, R = 0.5 % · fixed tap", size=8, color=GRAY)
    line(ax, [xm, xm], [34.9, 30])

    # 34.5 kV campus bus
    xb0, xb1 = 12, 92
    line(ax, [xb0, xb1], [30, 30], lw=BUS_LW)
    text(ax, xb0 - 0.5, 30, "Campus\n34.5 kV", size=9, weight="bold", ha="right", va="center")
    meas(ax, xb1 + 1.8, 30, 3)

    # Feeder 1: UPS -> IT halls. Elements on the feeder, text to the right.
    xu = 20
    line(ax, [xu, xu], [30, 12])
    breaker(ax, xu, 27.0)
    meas(ax, xu - 2.6, 24.0, 4)
    converter(ax, xu, 19.0, "AC", "AC")
    text(ax, xu + 3.6, 20.2, "UPS", size=9, weight="bold", va="center")
    text(ax, xu + 3.6, 17.9, "input 0.99 PF lag\nconst. P & Q in 0.90–1.10 pu", size=7.5,
         color=GRAY, va="center")
    load_arrow(ax, xu, 12)
    text(ax, xu + 3.6, 11.6, "IT halls · 10 × 10 MW\nmeasured GPU traces, scaled", size=8,
         va="center")
    boundary(ax, xu - 4.5, 6.6, xu + 26.0, 14.6, "")
    text(ax, xu - 3.6, 7.3, "Job scheduling: synchronized share / stagger", size=7.2,
         color=GRAY, va="bottom")
    boundary(ax, xu - 6.5, 1.6, xu + 28.0, 23.0, "")
    text(ax, xu - 5.6, 2.3, "UPS input smoothing · τ = 0.5–5 s (hypothetical)", size=7.2,
         color=GRAY, va="bottom")

    # Feeder 2: facility overhead
    xa = 56
    line(ax, [xa, xa], [30, 18])
    breaker(ax, xa, 27.0)
    load_arrow(ax, xa, 18)
    text(ax, xa, 14.4, "Facility overhead\n20 MW · 0.98 PF lag", size=8, ha="center", va="top")
    text(ax, xa, 9.6, "cooling, aux,\nconv. losses", size=7.5, color=GRAY,
         ha="center", va="top")

    # Fixed shunt capacitor, sized per fault level (POI = 1.0 pu at mean load)
    capacitor(ax, 63, 30)
    text(ax, 63, 19.6, f"fixed cap\n{cap_label}", size=7, color=GRAY, ha="center", va="top")

    # Feeder 3: BESS
    xs = 74
    line(ax, [xs, xs], [30, 10])
    breaker(ax, xs, 27.0)
    meas(ax, xs - 2.6, 24.0, 5)
    converter(ax, xs, 19.0, "AC", "DC")
    text(ax, xs + 3.6, 19.0, "PCS · 5–40 MW", size=9, weight="bold", va="center")
    battery(ax, xs, 10.6)
    text(ax, xs + 3.6, 12.6, "BESS · 0.1–10 MWh", size=9, weight="bold", va="center")
    text(ax, xs + 3.6, 10.4, "unity PF · + = discharge\nSOC start 50 %, limits 10–90 %\n90 % round trip",
         size=7.5, color=GRAY, va="top")
    boundary(ax, xs - 6.0, 1.6, 103.0, 23.0, "")
    text(ax, xs - 5.1, 2.3, "BESS ramp limiter · import target 5 MW/s", size=7.2,
         color=GRAY, va="bottom")
    # Controller senses import at (2): dashed signal path right, then down into the BESS box.
    xsig = 101.0
    line(ax, [xm + 1.8, xsig], [43.2, 43.2], lw=1.0, color=LIGHT, ls=(0, (2, 2)))
    ax.annotate("", xy=(xsig, 23.0), xytext=(xsig, 43.2),
                arrowprops={"arrowstyle": "-|>", "color": LIGHT, "lw": 1.0, "ls": (0, (2, 2))}, zorder=1)
    text(ax, xsig - 0.8, 41.9, "import signal from ②", size=7, color=GRAY, ha="right", va="top")

    # Recorded quantities table
    tx, ty = 66, 70
    text(ax, tx, ty, "Recorded each snapshot", size=9, weight="bold", va="top")
    rows = [
        (1, "POI voltage, pu (1-s ΔV, p99, min)"),
        (2, "Utility import P, Q at T1 HV terminal;\nT1 MVA; 1-s import ramp"),
        (3, "Campus bus voltage, pu; const-PQ flag"),
        (4, "UPS input P, Q (IT demand trace)"),
        (5, "BESS P and stored energy / SOC"),
    ]
    y = ty - 3.4
    for n, s in rows:
        meas(ax, tx + 1.2, y - 0.6, n)
        text(ax, tx + 3.2, y, s, size=8, va="top")
        y -= 4.4 if "\n" in s else 3.0
    text(ax, tx, y - 0.3, "Also: convergence and transformer losses.", size=7.5, color=GRAY, va="top")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.15, facecolor=SURFACE)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(draw())
