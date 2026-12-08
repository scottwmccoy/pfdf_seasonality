"""
Figure: the binning-free test in each rainfall regime (AGU 2026 talk).

  a  Interior West, where the wettest and most intense seasons differ: for each
     event, the probability each climatology gave the month the flow occurred.
     Above the diagonal, intensity anticipated it.
  b  Coastal winter regime, where the two seasons peak together: the share of
     flows in each part of the year against what each climatology expects.
     Observed shares carry fire-cluster 95% intervals.

Numbers match `review_followups_report.txt`, sections B5, B9 and B10.

  python scripts/plots/plot_talk_regimes.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pfdf_seasonality import style
from pfdf_seasonality.cluster import fire_bootstrap, fire_ids
from pfdf_seasonality.paths import FIGURES, PROCESSED

style.apply()
C_INT, C_AMT, C_SUM, C_WIN = "#009E73", "#CC79A7", "#E69F00", "#56B4E9"


def main():
    g = pd.read_csv(PROCESSED / "seasonality" / "pfdf_events_gauge_seasonality.csv",
                    low_memory=False, parse_dates=["event_date"])
    g = g[g.int60m_ok.fillna(False).astype(bool) & g.wet_ok.fillna(False).astype(bool)].copy()
    g["fire"] = fire_ids(g.event_id, g.fire_key)
    P = g[[f"int60m_p{m:02d}" for m in range(1, 13)]].to_numpy(float)
    P /= P.sum(axis=1, keepdims=True)
    W = g[[f"wet_p{m:02d}" for m in range(1, 13)]].to_numpy(float)
    W /= W.sum(axis=1, keepdims=True)
    mi = g.event_date.dt.month.to_numpy() - 1
    r = np.arange(len(g))
    g["pi"], g["pw"] = P[r, mi], W[r, mi]
    dec = (g.int60m_season != g.wet_season).to_numpy()

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 5.0),
                               gridspec_kw=dict(width_ratios=[1, 1.08], wspace=0.30))

    # --- (a) decisive subset, scatter
    lim = (0.004, 0.75)
    a.fill_between(lim, lim, [lim[1]] * 2, color="0.94", zorder=0)
    a.plot(lim, lim, color="0.35", lw=1, zorder=1)
    agree = g[(g.int60m_season == "JJA") & ~dec]
    d = g[dec]
    a.scatter(agree.pw, agree.pi, s=32, facecolor="none", edgecolor=C_SUM, lw=1.2, zorder=3,
              label=f"summer sites, seasons agree (n={len(agree)})")
    a.scatter(d.pw, d.pi, s=36, color=C_SUM, edgecolor="0.25", lw=0.4, zorder=4,
              label=f"wettest ≠ most intense (n={len(d)})")
    k = int((d.pi > d.pw).sum())
    win = (d.pi > d.pw).to_numpy()
    ci = fire_bootstrap(d.fire.to_numpy(), lambda j: win[j].mean())
    # Lower right sits below the diagonal, which no decisive event reaches much.
    a.text(0.97, 0.22, f"{k} of {len(d)} decisive events above the line\n"
           f"{100*k/len(d):.0f}% (fire-cluster 95% CI {100*np.percentile(ci, 2.5):.0f}–"
           f"{100*np.percentile(ci, 97.5):.0f}%, {d.fire.nunique()} fires)",
           transform=a.transAxes, va="bottom", ha="right", fontsize=9.5)
    a.text(0.05, 0.62, "above the line:\nintensity gave the\nobserved month more\nprobability",
           transform=a.transAxes, va="top", fontsize=8.5, color="0.45")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel("amount climatology: probability\nof the month the flow occurred")
    a.set_ylabel("intensity climatology: probability\nof the month the flow occurred")
    a.set_title("a  Interior West: the seasons differ, flows follow intensity",
                loc="left", fontweight="bold", fontsize=10)
    a.legend(loc="lower right", fontsize=8.3, frameon=False)

    # --- (b) winter regime, the year in three windows
    w = g.int60m_season.eq("DJF").to_numpy()
    gw, Pw, Ww = g[w], P[w], W[w]
    mo = gw.event_date.dt.month.to_numpy()
    fw = gw.fire.to_numpy()
    wins = [("Oct–Nov\nbefore the wet season", [10, 11]),
            ("Dec–Apr\nthe wet season", [12, 1, 2, 3, 4]),
            ("May–Sep\nthe dry season", [5, 6, 7, 8, 9])]
    x = np.arange(len(wins))
    for i, (lab, months) in enumerate(wins):
        obs = np.isin(mo, months)
        cols = [m - 1 for m in months]
        bs = 100 * fire_bootstrap(fw, lambda j, v=obs: v[j].mean())
        o = 100 * obs.mean()
        b.errorbar(i, o, yerr=[[o - np.percentile(bs, 2.5)], [np.percentile(bs, 97.5) - o]],
                   fmt="o", color="0.1", ms=9, capsize=5, lw=1.6, zorder=5,
                   label="observed (fire-cluster 95% CI)" if i == 0 else None)
        b.plot(i - 0.22, 100 * Ww[:, cols].sum(axis=1).mean(), "s", color=C_AMT, ms=10,
               label="expected if timed by rainfall amount" if i == 0 else None)
        b.plot(i + 0.22, 100 * Pw[:, cols].sum(axis=1).mean(), "D", color=C_INT, ms=9,
               label="expected if timed by intense rainfall" if i == 0 else None)
        b.text(i, -9, f"n = {obs.sum()}", ha="center", fontsize=8, color="0.4")
    out = 100 * (1 - np.isin(mo, [12, 1, 2, 3, 4]).mean())
    b.text(0.03, 0.97, f"{out:.0f}% of winter-regime flows fall outside the wet season;\n"
           f"rainfall amount predicts {100*(1 - Ww[:, [11, 0, 1, 2, 3]].sum(1).mean()):.0f}%, "
           f"intense rainfall {100*(1 - Pw[:, [11, 0, 1, 2, 3]].sum(1).mean()):.0f}%",
           transform=b.transAxes, va="top", fontsize=9.5)
    b.set_xticks(x); b.set_xticklabels([l for l, _ in wins])
    b.set_xlim(-0.6, len(wins) - 0.4); b.set_ylim(-12, 100)
    b.axhline(0, color="0.8", lw=0.8)
    b.set_ylabel(f"% of winter-regime flows (n = {len(gw)}, {gw.fire.nunique()} fires)")
    # The observed share outside the wet season exceeds both expectations; it is
    # closer to intensity than to amount, which is all the title may claim.
    b.set_title(f"b  Coast: the seasons coincide, yet {out:.0f}% of flows fall\n"
                "    outside the wet season", loc="left", fontweight="bold", fontsize=10)
    # Right of the Dec-Apr error bar, below its markers, above the May-Sep bar.
    b.legend(loc="center left", fontsize=8.3, frameon=False, bbox_to_anchor=(0.6, 0.52))

    fig.savefig(FIGURES / "talk_regime_tests.png", dpi=200, bbox_inches="tight")
    print(f"wrote {FIGURES / 'talk_regime_tests.png'}")
    # Each panel alone as well: the talk shows them on separate slides.
    rend = fig.canvas.get_renderer()
    for ax, other, tag in [(a, b, "a"), (b, a, "b")]:
        other.set_visible(False)  # else its title and labels bleed into the crop
        box = ax.get_tightbbox(rend).transformed(fig.dpi_scale_trans.inverted())
        path = FIGURES / f"talk_regime_tests_{tag}.png"
        fig.savefig(path, dpi=200, bbox_inches=box.expanded(1.03, 1.04))
        other.set_visible(True)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
