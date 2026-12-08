"""Why an event is one storm at one burn area: the spatial grain of an event.

An event is every record from the same fire on the same storm date, however
many segments, basins or points it occupies. That grain is set by the burn
perimeter and has no free parameter. This check asks what a finer grain would
do: split each event into single-linkage clusters of its records at distance
d, and count.

It matters because one inventory differs in kind. The Dolan Fire release
(Cavagnaro et al., 2025, doi:10.5066/P13ZGR6F) records debris-flow activity on
each modeled stream segment of the USGS emergency hazard assessment for that
fire, located at the segment's upstream end: 1,758 segments from one storm. At
a fine grain those segments become hundreds of "events", and because mapping
density differs between inventories, the grain moves not only the count but
the seasonal distribution.

Records are mapped to their event by fire key and storm date, allowing the
same +/-2 day tolerance the compilation uses to reconcile storm dates.
Event-level-only events (no point records) count once at every grain.

The same segment-versus-location difference makes the record count a poor
count of debris flows, so the report closes by counting debris flows: every
other source records a debris flow as a location (an outlet, a deposit, an
observation point), and literature records may report several flows at one
location (``n_flows``). The Dolan segments are linked into connected
debris-flow channel networks by single linkage at the largest distance from
any mapped segment to its nearest mapped neighbor, the shortest distance that
leaves no segment isolated. The segment spacing sets it, not a choice.

  python scripts/checks/event_grain.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree

from pfdf_seasonality.paths import EVENTS, PROCESSED
from pfdf_seasonality.report import tee

GRAINS_KM = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10]
STORM_DAY_TOL = 2
DOLAN_KEY = "dolan"
SEGMENT_SOURCE = "dolan2020"
LINK_SENSITIVITY_M = [200, 250, 300, 400, 500]


def map_records(r: pd.DataFrame, e: pd.DataFrame) -> pd.Series:
    """Event id for each record: same fire key and date, else nearest within the tolerance."""
    key = {(k, d): i for i, k, d in zip(e.event_id, e.fire_key, e.event_date)}
    out = pd.Series([key.get((k, d)) for k, d in zip(r.group_key, r.event_date)], index=r.index)
    for i in out.index[out.isna()]:
        c = e[(e.fire_key == r.group_key[i])
              & ((e.event_date - r.event_date[i]).abs().dt.days <= STORM_DAY_TOL)]
        if len(c):
            out[i] = c.loc[(c.event_date - r.event_date[i]).abs().idxmin(), "event_id"]
    return out


def xy_km(g: pd.DataFrame) -> np.ndarray:
    """Local equirectangular projection, km."""
    lat0 = np.deg2rad(g.latitude.mean())
    return np.column_stack([6371 * np.deg2rad(g.longitude.to_numpy()) * np.cos(lat0),
                            6371 * np.deg2rad(g.latitude.to_numpy())])


def n_clusters(g: pd.DataFrame, d_km: float) -> int:
    if len(g) == 1:
        return 1
    return int(fcluster(linkage(xy_km(g), "single"), d_km, "distance").max())


def count_debris_flows(r: pd.DataFrame) -> None:
    """Debris flows rather than records: Dolan segments as connected channel networks."""
    seg = r[r.source_key.eq(SEGMENT_SOURCE)]
    xy = xy_km(seg)
    gap_m = 1000 * cKDTree(xy).query(xy, k=2)[0][:, 1].max()
    link = linkage(xy, "single")
    nets = lambda d_m: int(fcluster(link, d_m / 1000, "distance").max())
    n_net = nets(gap_m)
    other = r[~r.source_key.eq(SEGMENT_SOURCE)]
    flows = other.n_flows.fillna(1)
    by_init = flows.groupby(other.initiation_class.fillna("unknown")).sum()
    total = int(flows.sum()) + n_net
    landslide = int(by_init.get("landslide", 0))

    print("\n" + "-" * 76)
    print("COUNTING DEBRIS FLOWS RATHER THAN RECORDS")
    print("-" * 76)
    print(f"  {SEGMENT_SOURCE}: {len(seg):,} mapped segments. Largest distance from a segment to its")
    print(f"  nearest mapped neighbor: {gap_m:.0f} m. Linked at that distance they form")
    print(f"  {n_net} connected debris-flow channel networks")
    print("  (sensitivity: " + ", ".join(f"{d} m {nets(d)}" for d in LINK_SENSITIVITY_M) + ").")
    print("  Neighboring headwaters can link across a divide and merge two basins, so the")
    print("  count leans low as a count of basins with a debris flow.")
    print(f"\n  other sources: {len(other):,} records reporting {int(flows.sum()):,} debris flows "
          f"(literature records may report several)")
    print(f"  debris flows in the compilation: {total:,}  (= {int(flows.sum()):,} + {n_net} Dolan networks)")
    print(f"    landslide-initiated                    : {landslide:,}")
    print(f"    runoff-generated, mixed or unknown     : {total - landslide:,}")
    print(f"  records, counting Dolan by network       : {len(other) + n_net:,}")
    lit = other[other.source_key.eq("literature")]
    key = lambda d: d.group_key + "|" + d.event_date.dt.strftime("%Y-%m-%d")
    shared = lit[key(lit).isin(set(key(other[~other.source_key.eq("literature")])))]
    print(f"  literature records on a fire and date another source also maps: {len(shared)} "
          f"({int(shared.n_flows.fillna(1).sum())} flows), the most that could be counted twice")


def main() -> None:
    r = pd.read_csv(PROCESSED / "inventory" / "pfdf_occurrence_records_compiled.csv",
                    low_memory=False, parse_dates=["event_date"])
    e = pd.read_csv(EVENTS, low_memory=False, parse_dates=["event_date"])
    r["event_id"] = map_records(r, e)

    print("=" * 76)
    print("EVENT GRAIN — what if one storm at one burn area were several events?")
    print("=" * 76)
    print(f"  records mapped to an event : {int(r.event_id.notna().sum())} of {len(r)}")
    r = r.dropna(subset=["event_id"])
    no_rec = sorted(set(e.event_id) - set(r.event_id))
    print(f"  events with no point record: {len(no_rec)} (event-level only; count once at every grain)")

    dolan_ev = r.loc[r.group_key.eq(DOLAN_KEY) & r.source_key.eq("dolan2020"), "event_id"].unique()
    assert len(dolan_ev) == 1, f"expected the Dolan segments in one event, found {list(dolan_ev)}"
    dolan_ev = dolan_ev[0]
    comp = r[r.event_id == dolan_ev].source_key.value_counts()
    print(f"\n  The Dolan storm, {dolan_ev} "
          f"({e.set_index('event_id').event_date[dolan_ev]:%d %b %Y}): {comp.sum():,} records, "
          + ", ".join(f"{k} {v:,}" for k, v in comp.items()))
    seg = r[r.source_key.eq("dolan2020")]
    print(f"  dolan2020 is the only channel-segment source: {int((r.location_type == 'channel_segment').sum()):,} "
          f"segment records, all from it; {100 * len(seg) / len(r):.0f}% of all records")

    month = e.set_index("event_id").event_date.dt.month
    groups = dict(tuple(r.groupby("event_id")))
    print(f"\n  {'grain':<12}{'events':>8}{'Dolan':>8}{'Dolan %':>9}{'Dec-Feb %':>11}{'largest other':>15}")
    for d in GRAINS_KM + [np.inf]:
        n = pd.Series({ev: (1 if np.isinf(d) else n_clusters(g, d)) for ev, g in groups.items()})
        n = pd.concat([n, pd.Series(1, index=no_rec)])
        djf = n[month.reindex(n.index).isin([12, 1, 2]).to_numpy()].sum()
        label = "burn area" if np.isinf(d) else f"{d:g} km"
        print(f"  {label:<12}{int(n.sum()):>8}{int(n[dolan_ev]):>8}{100 * n[dolan_ev] / n.sum():>8.1f}%"
              f"{100 * djf / n.sum():>10.1f}%{int(n.drop(dolan_ev).max()):>15}")
        if d == 10:
            split10 = int((n > 1).sum())
    print(f"\n  events whose records lie more than 10 km apart (would split at 10 km): {split10}")

    print("\n  Reading it: the burn-area grain is the only one without a free parameter;")
    print("  the fire perimeter sets it. At any finer grain both the count and the")
    print("  season shares depend on the distance chosen and on how densely each fire")
    print("  was mapped, and the Dolan segments, one winter storm, dominate below a few")
    print("  hundred meters. The burn-area grain does decide one thing: distant parts")
    print("  of a large fire on one storm date count once.")

    count_debris_flows(r)


if __name__ == "__main__":
    with tee("event_grain_report.txt"):
        main()
