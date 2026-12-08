"""
Figure: the analyzed events on shaded relief, colored by rainfall regime (AGU
2026 talk).

Regime is the season of annual-maximum 60-min rainfall at the event, from the
Atlas 14 station climatology. Grey events have no regime: Oregon and Washington
lie outside Atlas 14, the eight events with year-only placeholder dates are not
scored, and one site is autumn-intense.

Drawn in longitude and latitude on the extent, relief and degree ticks of the
rainfall maps (``pfdf_seasonality.relief``, ``style.map_ticks``), so every map in
the talk shares one frame. It was previously drawn in Albers equal-area. Also
writes the map without its title for the talk slide (talk_database_by_regime.png).

  python scripts/plots/plot_database_map.py
"""
from __future__ import annotations

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd

from pfdf_seasonality import relief, style
from pfdf_seasonality.cluster import fire_ids
from pfdf_seasonality.events import load_events
from pfdf_seasonality.paths import FIGURES, PROCESSED, STATES_ZIP
from pfdf_seasonality.style import WEST_EXTENT as EXTENT

style.apply()
COLOR = {"DJF": "#56B4E9", "JJA": "#E69F00"}
LABEL = {"DJF": "winter-intense", "JJA": "summer-intense"}


def main():
    ev = load_events(verbose=False)
    gz = pd.read_csv(PROCESSED / "seasonality" / "pfdf_events_gauge_seasonality.csv",
                     low_memory=False, usecols=["event_id", "int60m_ok", "int60m_season"])
    ev = ev.merge(gz, on="event_id", how="left")
    ev["fire"] = fire_ids(ev.event_id, ev.fire_key)
    ok = ev.int60m_ok.astype("boolean").fillna(False).astype(bool)
    ev["regime"] = ev.int60m_season.where(ok & ev.int60m_season.isin(["DJF", "JJA"]))
    states = gpd.read_file(STATES_ZIP).to_crs(4326)

    # Sized like the rainfall-map panels, so text and ticks match them on a slide.
    fig, ax = plt.subplots(figsize=(4.6, 5.1))
    relief.base(ax)
    states.boundary.plot(ax=ax, linewidth=0.45, color="0.25", zorder=2)
    other = ev[ev.regime.isna()]
    ax.scatter(other.longitude, other.latitude, s=14, color="0.55", edgecolor="0.15",
               lw=0.4, zorder=3, label=f"no regime ({len(other)})")
    for reg in ("DJF", "JJA"):
        s = ev[ev.regime == reg]
        ax.scatter(s.longitude, s.latitude, s=16, color=COLOR[reg], edgecolor="0.15",
                   lw=0.4, zorder=4, label=f"{LABEL[reg]} ({len(s)})")
    ax.set_xlim(*EXTENT[:2]); ax.set_ylim(*EXTENT[2:]); ax.set_aspect(1 / 0.75)
    style.map_ticks(ax)
    ax.set_title(f"{len(ev)} runoff-generated postfire debris-flow events, "
                 f"{ev.fire.nunique()} fires", loc="left", fontweight="bold", fontsize=8)
    # Below the map in one row, as on the station map: inside, it covers events.
    h, lab = ax.get_legend_handles_labels()
    order = [1, 2, 0]                                    # winter, summer, no regime
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc="upper center",
              bbox_to_anchor=(0.5, -0.045), ncol=3, frameon=False, fontsize=7,
              title="60-min rainfall regime", title_fontsize=7,
              handletextpad=0.1, columnspacing=1.0)
    out = FIGURES / "database_by_regime.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"wrote {out}")

    ax.set_title("", loc="left")
    out = FIGURES / "talk_database_by_regime.png"
    style.save_panel(fig, ax, out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
