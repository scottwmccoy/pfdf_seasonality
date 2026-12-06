"""
Figure: two candidate clocks at one site, and the debris flows (AGU talk,
slide 4).

Picks the interior-West station where the wettest season and the season of
annual-maximum 60-min rainfall differ and the most decisive events lie close
by, then draws three monthly shares on one scale: precipitation amount,
annual-maximum 60-min rainfall, and debris flows at fires within RADIUS_KM.

  /opt/anaconda3/envs/pfdf_seasonality_env/bin/python scripts/plots/plot_two_clocks.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pfdf_seasonality import style
from pfdf_seasonality.paths import FIGURES, PROCESSED
from pfdf_seasonality.seasons import to_xy

style.apply()
RADIUS_KM = 60.0
MIN_YEARS = 30
MON = list("JFMAMJJASOND")


def main():
    st = pd.read_csv(PROCESSED / "seasonality" / "atlas14_station_seasonality.csv",
                     low_memory=False)
    st = st[(st.duration == "60m") & st.western_us & st.has_normals & ~st.short_record
            & (st.n_years >= MIN_YEARS) & (st.dominant_season == "JJA")
            & (st.wettest_season != "JJA")].copy()
    g = pd.read_csv(PROCESSED / "seasonality" / "pfdf_events_gauge_seasonality.csv",
                    low_memory=False, parse_dates=["event_date"])
    # to_xy projects about a fixed reference latitude, so the two sets share a plane
    sx, sy = to_xy(st.lat.to_numpy(), st.lon.to_numpy()).T
    ex, ey = to_xy(g.latitude.to_numpy(), g.longitude.to_numpy()).T
    dec = (g.int60m_season != g.wet_season) & g.int60m_ok.fillna(False).astype(bool)
    dist = np.hypot(sx[:, None] - ex[None, :], sy[:, None] - ey[None, :])
    # Rank by distinct fires, not events: one intensively mapped fire should not
    # make a site look representative (Aspen won on events with a single fire).
    fk = g.fire_key.to_numpy()
    st["n_fires"] = [len(set(fk[(dist[k] <= RADIUS_KM) & dec.to_numpy()])) for k in range(len(st))]
    st["n_dec"] = ((dist <= RADIUS_KM) & dec.to_numpy()[None, :]).sum(axis=1)
    pick = st.sort_values(["n_fires", "n_dec", "n_years"], ascending=False).iloc[0]
    i = st.index.get_loc(pick.name)
    near = g[dist[i] <= RADIUS_KM]

    amt = pick[[f"prcp_norm_{m:02d}" for m in range(1, 13)]].to_numpy(float)
    amt = 100 * amt / amt.sum()
    inten = 100 * pick[[f"month_frac_{m:02d}" for m in range(1, 13)]].to_numpy(float)
    flows = 100 * np.bincount(near.event_date.dt.month - 1, minlength=12) / len(near)

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x = np.arange(12)
    ax.bar(x, flows, 0.66, color="0.75", edgecolor="0.35", lw=0.5,
           label=f"debris flows within {RADIUS_KM:.0f} km ({len(near)} events, "
                 f"{near.fire_key.nunique()} fire{'s' if near.fire_key.nunique() != 1 else ''})")
    ax.plot(x, amt, "s--", color="#CC79A7", lw=2, ms=6,
            label=f"precipitation amount (wettest season {pick.wettest_season})")
    ax.plot(x, inten, "o-", color="#009E73", lw=2.2, ms=6,
            label=f"annual-maximum 60-min rainfall (most intense {pick.dominant_season})")
    ax.set_xticks(x); ax.set_xticklabels(MON)
    ax.set_ylabel("% of the year's total, by month")
    ax.set_ylim(0, max(flows.max(), inten.max(), amt.max()) * 1.35)
    ax.set_title(f"Two clocks at one site: {str(pick['name']).title()}, {pick.state} "
                 f"({int(pick.first_year)}–{int(pick.last_year)})",
                 loc="left", fontweight="bold", fontsize=10.5)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    fig.savefig(FIGURES / "two_clocks_example.png", dpi=200, bbox_inches="tight")
    print(f"picked {pick['name']}, {pick.state} ({pick.station_id}): {int(pick.n_fires)} fires, "
          f"{int(pick.n_dec)} decisive events within {RADIUS_KM:.0f} km; {len(near)} events in all")
    print(f"wrote {FIGURES / 'two_clocks_example.png'}")


if __name__ == "__main__":
    main()
