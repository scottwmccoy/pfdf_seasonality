"""
Figure: the analyzed events on a hillshade, colored by rainfall regime (AGU
talk, slide 5).

Regime is the season of annual-maximum 60-min rainfall at the event, from the
Atlas 14 station climatology. Grey events have no regime: Oregon and Washington
lie outside Atlas 14, the eight events with year-only placeholder dates are not
scored, and one site is autumn-intense.

  /opt/anaconda3/envs/pfdf_seasonality_env/bin/python scripts/plots/plot_database_map.py
"""
from __future__ import annotations

import importlib
import sys

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd

from pfdf_seasonality.paths import REPO  # noqa: E402

# Reuse the comparability map's hillshade rather than a second copy of it.
sys.path.insert(0, str(REPO / "scripts" / "checks"))
_rc = importlib.import_module("record_comparability_map")

from pfdf_seasonality import style  # noqa: E402
from pfdf_seasonality.cluster import fire_ids  # noqa: E402
from pfdf_seasonality.events import load_events  # noqa: E402
from pfdf_seasonality.paths import FIGURES, PROCESSED, STATES_ZIP  # noqa: E402

style.apply()
COLOR = {"DJF": "#56B4E9", "JJA": "#E69F00"}
LABEL = {"DJF": "winter-intense regime", "JJA": "summer-intense regime"}


def main():
    ev = load_events(verbose=False)
    gz = pd.read_csv(PROCESSED / "seasonality" / "pfdf_events_gauge_seasonality.csv",
                     low_memory=False, usecols=["event_id", "int60m_ok", "int60m_season"])
    ev = ev.merge(gz, on="event_id", how="left")
    ev["fire"] = fire_ids(ev.event_id, ev.fire_key)
    ok = ev.int60m_ok.astype("boolean").fillna(False).astype(bool)
    ev["regime"] = ev.int60m_season.where(ok & ev.int60m_season.isin(["DJF", "JJA"]))
    pts = gpd.GeoDataFrame(ev, geometry=gpd.points_from_xy(ev.longitude, ev.latitude),
                           crs=4326).to_crs(_rc.ALBERS)
    states = gpd.read_file(STATES_ZIP).to_crs(_rc.ALBERS)
    west = states[states.STUSPS.isin(_rc.WEST_STATES)]

    fig, ax = plt.subplots(figsize=(7.6, 8.2))
    hs, extent = _rc.hillshade_albers(None)
    ax.imshow(hs, cmap="Greys_r", extent=extent, origin="upper", vmin=0.05, vmax=1.05,
              interpolation="bilinear", zorder=0, alpha=0.85)
    west.boundary.plot(ax=ax, linewidth=0.6, color="0.25", zorder=2)
    other = pts[pts.regime.isna()]
    ax.scatter(other.geometry.x, other.geometry.y, s=30, color="0.55", edgecolor="0.15",
               lw=0.5, zorder=3, label=f"no regime: outside Atlas 14, or date uncertain ({len(other)})")
    for reg in ("DJF", "JJA"):
        s = pts[pts.regime == reg]
        ax.scatter(s.geometry.x, s.geometry.y, s=34, color=COLOR[reg], edgecolor="0.15",
                   lw=0.5, zorder=4, label=f"{LABEL[reg]} ({len(s)})")
    b = west.total_bounds
    ax.set_xlim(b[0] - 5e4, b[2] + 5e4); ax.set_ylim(b[1] - 5e4, b[3] + 5e4)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    ax.set_title(f"{len(pts)} runoff-generated postfire debris-flow events, "
                 f"{pts.fire.nunique()} fires", loc="left", fontweight="bold", fontsize=11)
    ax.legend(loc="lower left", fontsize=9, frameon=True, framealpha=0.92,
              title="events, by 60-min rainfall regime", title_fontsize=9)
    fig.savefig(FIGURES / "database_by_regime.png", dpi=200, bbox_inches="tight")
    print(f"wrote {FIGURES / 'database_by_regime.png'}")


if __name__ == "__main__":
    main()
