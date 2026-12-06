"""
Figure: one burn scar, two storms (AGU talk, slide 3, the motivation).

Values are taken from Thomas et al. (2023), "The Rainfall Intensity-Duration
Control of Debris Flows After Wildfire", Geophysical Research Letters 50,
e2023GL103645, doi:10.1029/2023GL103645. Two tipping-bucket gauges in the North
Fork Feather River Canyon, Dixie Fire, measured both storms:

  23-25 Oct 2021 atmospheric river, 52 h: totals 222.2 mm (Chambers) and
    258.6 mm (Chips); peak 15-min intensity 14.4 and 16.8 mm/h. Outcome: a
    streamflow deposit at Murphy Creek, no debris flow.
  12 Jun 2022 thunderstorm: totals 12.8 mm (Chambers) and 33.4 mm (Chips);
    peak 15-min intensity 12.0 and 39.2 mm/h, >=30 mm/h for about 15 min.
    Outcome: debris flows in Murphy and Opapee creeks.

Outcomes are reported per storm, not per gauge, as the paper reports them.
Not computed from this project's data; nothing here should be re-derived.

  /opt/anaconda3/envs/pfdf_seasonality_env/bin/python scripts/plots/plot_literature_dixie.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from pfdf_seasonality import style
from pfdf_seasonality.paths import FIGURES

style.apply()

STORMS = [  # (label, outcome, colour, [(gauge, total_mm, peak_i15_mmh), ...])
    ("Atmospheric river, 23–25 Oct 2021 (52 h)", "streamflow, no debris flow", "#56B4E9",
     [("Chambers", 222.2, 14.4), ("Chips", 258.6, 16.8)]),
    ("Thunderstorm, 12 Jun 2022", "debris flows", "#E69F00",
     [("Chambers", 12.8, 12.0), ("Chips", 33.4, 39.2)]),
]


def main():
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    for label, outcome, col, pts in STORMS:
        xs, ys = [p[1] for p in pts], [p[2] for p in pts]
        ax.plot(xs, ys, color=col, lw=2.5, alpha=0.6, zorder=2)
        ax.scatter(xs, ys, s=110, color=col, edgecolor="0.15", lw=0.8, zorder=3)
        for name, x, y in pts:
            ax.annotate(name, (x, y), xytext=(8, -12), textcoords="offset points",
                        fontsize=8.5, color="0.35")
        top = max(pts, key=lambda p: p[2])
        ax.annotate(f"{label}\n→ {outcome}", (top[1], top[2]), xytext=(0, 16),
                    textcoords="offset points", ha="center", fontsize=9.5,
                    fontweight="bold", color="0.15")
    ax.set_xscale("log")
    ax.set_xlim(7, 600); ax.set_ylim(0, 52)
    ax.set_xlabel("storm total rainfall (mm, log scale)")
    ax.set_ylabel("peak 15-min rainfall intensity (mm/h)")
    ax.set_title("One burn scar, two storms: the Dixie Fire", loc="left",
                 fontweight="bold", fontsize=11)
    ax.text(0.99, 0.02, "data: Thomas et al. (2023), GRL", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color="0.45")
    fig.savefig(FIGURES / "literature_dixie_storms.png", dpi=200, bbox_inches="tight")
    print(f"wrote {FIGURES / 'literature_dixie_storms.png'}")


if __name__ == "__main__":
    main()
