"""
Figure: fires ignite in summer, burn for weeks, and the first debris flow comes later.

Two panels, sized for a 16:9 slide, from the analyzed events (one row per fire):
  a  per-fire timeline on a calendar axis (January of the ignition year through
     December of the next): bar from ignition to containment, open marker where
     containment is unknown, dot at the fire's first debris flow; sorted by
     ignition day of year, colored by rainfall regime
  b  ignition month by regime, and the distribution of burn duration

Ignition: the MTBS ignition date, else the inventory's own start date.

Containment (MTBS holds none): NIFC's official ContainmentDateTime, joined by the
fire's IRWIN ID (fetched by `scripts/07_fetch_nifc_containment.py`; 2014 onward),
else the most common DateFireContained among the fire's literature records, ties
to the earliest. On the 14 fires both cover, 10 agree within a day. NIFC dates
are UTC, so a date can sit one day off local time; that is invisible at this scale.

An official containment is administrative and can lag the active burn. Where
containment, control and fire-out share one date more than CLOSURE_DAYS after
ignition (Whittier 2017, Cranston 2018), the date marks the incident record being
closed; such bars are dashed, as upper bounds, and never labeled.

  /opt/anaconda3/envs/pfdf_seasonality_env/bin/python scripts/plots/plot_fire_timing.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pfdf_seasonality.paths import FIGURES, INVENTORIES, PROCESSED, RAW
from pfdf_seasonality import style
from pfdf_seasonality.cluster import fire_ids
from pfdf_seasonality.events import load_events

style.apply()

C = {"DJF": "#56B4E9", "JJA": "#E69F00", "other": "0.55"}
NAME = {"DJF": "winter-intense rain", "JJA": "summer-intense rain", "other": "no clear regime"}
MONTHS = list("JFMAMJJASOND")
MAX_BURN_DAYS = 365
AXIS_END = 730  # days from 1 Jan of the ignition year (through the next December)
CLOSURE_DAYS = 60
NIFC_CSV = RAW / "nifc" / "wfigs_incidents_analysis_fires.csv"


def nifc_containment() -> pd.DataFrame:
    """Official containment per MTBS fire, and whether it is a record-closure date."""
    d = pd.read_csv(NIFC_CSV)
    for c in ("ContainmentDateTime", "ControlDateTime", "FireOutDateTime"):
        d[c] = pd.to_datetime(d[c], utc=True).dt.tz_convert(None).dt.normalize()
    d["ig"] = pd.to_datetime(d.ig_date)
    d["closure"] = ((d.ContainmentDateTime == d.ControlDateTime)
                    & (d.ContainmentDateTime == d.FireOutDateTime)
                    & ((d.ContainmentDateTime - d.ig).dt.days > CLOSURE_DAYS))
    d = d.dropna(subset=["ContainmentDateTime"]).drop_duplicates("mtbs_event_id")
    return d.set_index("mtbs_event_id")[["ContainmentDateTime", "closure"]]


def build_fires() -> pd.DataFrame:
    ev = load_events()
    ev["fire_id"] = fire_ids(ev.event_id, ev.fire_key)
    mt = pd.read_csv(PROCESSED / "inventory" / "pfdf_events_mtbs.csv", low_memory=False)
    ev = ev.merge(mt[["event_id", "mtbs_ig_date"]], on="event_id", how="left")
    g = pd.read_csv(PROCESSED / "seasonality" / "pfdf_events_gauge_seasonality.csv")
    ev = ev.merge(g[["event_id", "int60m_season"]], on="event_id", how="left")
    ev["event_date"] = pd.to_datetime(ev.event_date)
    ev["ign"] = pd.to_datetime(ev.ignition_date)
    ev["mtbs_ig"] = pd.to_datetime(ev.mtbs_ig_date)
    ev = ev.sort_values("event_date")

    # Containment: the MOST COMMON date among the fire's literature records, ties
    # to the earliest. Sources can disagree: Thomas (2017) is 12 Jan 2018 in 14
    # rows and 22 Mar 2018 in 2, and taking the latest reported a 108-day burn
    # where the containment most sources record gives 39.
    lit = pd.read_csv(INVENTORIES / "sciencebase_literature" / "PFDF_database_sortedbyReference.txt",
                      sep=None, engine="python", na_values=["-9999", -9999])
    lit["cont"] = pd.to_datetime(lit.DateFireContained.astype(str), format="%d-%b-%Y", errors="coerce")
    rec = pd.read_csv(PROCESSED / "inventory" / "pfdf_occurrence_records_compiled.csv", low_memory=False)
    rec = rec[rec.source_key == "literature"][["source_record_id", "group_key"]]
    rec = rec.merge(lit[["SiteID", "cont"]], left_on="source_record_id", right_on="SiteID")
    key2fire = ev.drop_duplicates("fire_key").set_index("fire_key").fire_id
    rec["fire_id"] = rec.group_key.map(key2fire)
    cont = (rec.dropna(subset=["fire_id", "cont"]).groupby("fire_id").cont
              .agg(lambda d: d.value_counts().sort_index(kind="stable")
                   .sort_values(ascending=False, kind="stable").index[0]))

    first = ev.groupby("fire_id").first()  # earliest event per fire
    fires = pd.DataFrame({
        # display only: the inventory spells it "Hemits Peak"
        "name": first.fire_name.fillna("unnamed").str.replace("Hemits", "Hermits", regex=False),
        "ign": ev.groupby("fire_id").ign.min(),
        "has_mtbs": ev.groupby("fire_id").mtbs_ig.min().notna(),
        "first_flow": first.event_date,
        "regime": first.int60m_season.where(first.int60m_season.isin(["DJF", "JJA"]), "other"),
    })
    nifc = nifc_containment().reindex(fires.index)
    lit_cont = cont.reindex(fires.index)
    both = nifc.ContainmentDateTime.notna() & lit_cont.notna()
    agree = ((nifc.ContainmentDateTime - lit_cont).dt.days.abs() <= 1)[both]
    print(f"containment in both NIFC and literature: {int(both.sum())}; "
          f"agree within 1 d: {int(agree.sum())}")
    fires["cont"] = nifc.ContainmentDateTime.fillna(lit_cont)
    fires["cont_src"] = np.where(nifc.ContainmentDateTime.notna(), "NIFC",
                                 np.where(lit_cont.notna(), "literature", ""))
    fires["closure"] = nifc.closure.eq(True)
    fires = fires.dropna(subset=["ign"])
    # A containment before ignition, or more than a year after it, is a date
    # mismatch between sources (e.g. a 1944 ignition matched to a later record), not a burn.
    bad = (fires.cont < fires.ign) | ((fires.cont - fires.ign).dt.days > MAX_BURN_DAYS)
    print(f"containment dates rejected as implausible (<0 or >{MAX_BURN_DAYS} d): {int(bad.sum())}")
    fires.loc[bad, "cont"] = pd.NaT
    fires.loc[bad, "cont_src"] = ""
    fires["duration"] = (fires.cont - fires.ign).dt.days
    fires["ign_doy"] = fires.ign.dt.dayofyear
    jan1 = pd.to_datetime(fires.ign.dt.year.astype(str) + "-01-01")
    fires["t_ign"] = (fires.ign - jan1).dt.days
    fires["t_cont"] = (fires.cont - jan1).dt.days
    fires["t_flow"] = (fires.first_flow - jan1).dt.days
    return fires.sort_values("ign_doy").reset_index()


def summarize(f: pd.DataFrame) -> None:
    k = f.dropna(subset=["duration"])
    q = k.duration.quantile([.25, .5, .75])
    print(f"fires: {len(f)}; with MTBS ignition date: {int(f.has_mtbs.sum())}; "
          f"with containment date: {len(k)} "
          f"({(k.cont_src == 'NIFC').sum()} NIFC, {(k.cont_src == 'literature').sum()} literature)")
    print("record-closure containment (dashed, upper bound):",
          ", ".join(f"{r['name']} {r.duration:.0f} d" for _, r in k[k.closure].iterrows()) or "none")
    print(f"burn duration (d): median {q[.5]:.0f}, IQR {q[.25]:.0f}-{q[.75]:.0f}")
    print("ten longest burns:")
    for _, r in k.nlargest(10, "duration").iterrows():
        print(f"  {r['name']} ({r.ign:%Y-%m-%d}): {r.duration:.0f} d [{r.cont_src}"
              f"{', record closure' if r.closure else ''}]")
    print("ignition month by regime:")
    print(pd.crosstab(f.ign.dt.month, f.regime).to_string())
    print(f"median gap, ignition -> first flow: {(f.first_flow - f.ign).dt.days.median():.0f} d (all fires)")
    gap = (k.first_flow - k.cont).dt.days
    print(f"median gap, containment -> first flow: {gap.median():.0f} d "
          f"({(gap < 0).sum()} of {len(k)} fires had a flow before containment)")
    print(f"median gap, ignition -> first flow, contained subset: "
          f"{(k.first_flow - k.ign).dt.days.median():.0f} d")
    nc = f[f.cont.isna()]
    print("no containment date, largest ignition-year recency:")
    print(nc.sort_values("ign").tail(12)[["name", "ign"]].to_string(index=False))
    print(f"no containment, ignited 2018 or later: {(nc.ign.dt.year >= 2018).sum()} "
          f"of {(f.ign.dt.year >= 2018).sum()} fires")


def main():
    f = build_fires()
    summarize(f)
    k = f.dropna(subset=["duration"])
    med = k.duration.median()

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.3, 1], height_ratios=[1, 1],
                          left=0.06, right=0.98, top=0.86, bottom=0.09, wspace=0.16, hspace=0.42)
    ax = fig.add_subplot(gs[:, 0])
    axm = fig.add_subplot(gs[0, 1])
    axd = fig.add_subplot(gs[1, 1])
    fig.suptitle("Fires burn for weeks to months; the first debris flow usually comes later",
                 fontsize=26, fontweight="bold", x=0.06, ha="left", y=0.965)

    y = np.arange(len(f))
    for i, r in f.iterrows():
        c = C[r.regime]
        if pd.notna(r.t_cont):
            ax.plot([r.t_ign, r.t_cont], [i, i], color=c, lw=2.2, alpha=0.9, solid_capstyle="butt",
                    ls=(0, (2, 1.5)) if r.closure else "-")
        else:
            ax.plot(r.t_ign, i, "o", ms=3.5, mfc="none", mec=c, mew=0.8)
    inx = f.t_flow <= AXIS_END
    ax.scatter(f.t_flow[inx], y[inx], s=14, c=[C[r] for r in f.regime[inx]],
               edgecolors="k", linewidths=0.4, zorder=3)
    ax.scatter(np.full((~inx).sum(), AXIS_END - 3), y[~inx], s=22, marker=">",
               c=[C[r] for r in f.regime[~inx]], edgecolors="k", linewidths=0.4, zorder=3)
    named = k[(k["name"] != "unnamed") & ~k.closure]
    lab = named.nlargest(5, "duration")
    lab = pd.concat([lab, named[named["name"].str.upper() == "DIXIE"]]).drop_duplicates()
    last = -99
    for i, r in lab.sort_index().iterrows():
        # labels on rows this close would overlap; lift the upper one
        dy = 9 if i - last < 5 else 0
        last = i
        ax.annotate(f"{r['name'].split('/')[0]} ({r.duration:.0f} d)", (r.t_cont, i),
                    xytext=(6, dy), textcoords="offset points", fontsize=14, va="center",
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    starts = pd.to_datetime(["2001-01-01", "2001-02-01", "2001-03-01", "2001-04-01", "2001-05-01",
                             "2001-06-01", "2001-07-01", "2001-08-01", "2001-09-01", "2001-10-01",
                             "2001-11-01", "2001-12-01"])
    mt = list((starts - pd.Timestamp("2001-01-01")).days)
    ticks = mt + [365 + d for d in mt]
    ax.set_xticks(ticks)
    ax.set_xticklabels([m for m in MONTHS] * 2, fontsize=13)
    ax.set_xlim(0, AXIS_END)
    ax.axvline(365, color="0.5", lw=1, ls="--")
    ax.text(182, len(f) + 3, "year of fire", ha="center", fontsize=15)
    ax.text(547, len(f) + 3, "following year", ha="center", fontsize=15)
    ax.set_ylim(-3, len(f) + 9)
    ax.set_yticks([])
    ax.set_ylabel(f"{len(f)} fires, sorted by ignition day", fontsize=16)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("a  Burn (bar) and first debris flow (dot)", loc="left", fontsize=17)
    h = [plt.Line2D([], [], color=C[s], lw=4, label=NAME[s]) for s in ("JJA", "DJF", "other")]
    h.append(plt.Line2D([], [], ls="", marker="o", mfc="none", mec="0.3", label=f"containment unknown ({len(f) - len(k)})"))
    if k.closure.any():
        h.append(plt.Line2D([], [], color="0.3", lw=2.2, ls=(0, (2, 1.5)),
                            label=f"record closure, upper bound ({int(k.closure.sum())})"))
    ax.legend(handles=h, loc="lower right", fontsize=14, frameon=True, framealpha=0.95)

    # (b) ignition month by regime
    cnt = pd.crosstab(f.ign.dt.month, f.regime).reindex(range(1, 13), fill_value=0)
    bot = np.zeros(12)
    for s in ("JJA", "DJF", "other"):
        v = cnt[s].values if s in cnt else np.zeros(12)
        axm.bar(range(12), v, bottom=bot, color=C[s], edgecolor="0.3", lw=0.4)
        bot += v
    axm.set_xticks(range(12))
    axm.set_xticklabels(MONTHS, fontsize=13)
    axm.set_ylabel("fires", fontsize=15)
    axm.tick_params(labelsize=13)
    axm.set_title("b  Ignition month", loc="left", fontsize=17)

    # (c) burn duration
    bins = np.array([0, 7, 14, 30, 60, 90, 180, 365, 1000])
    labs = ["<1w", "1-2w", "2w-1m", "1-2m", "2-3m", "3-6m", "6-12m"]
    idx = np.clip(np.digitize(k.duration, bins) - 1, 0, 6)
    bot = np.zeros(7)
    for s in ("JJA", "DJF", "other"):
        v = np.bincount(idx[(k.regime == s).values], minlength=7)[:7]
        axd.bar(range(7), v, bottom=bot, color=C[s], edgecolor="0.3", lw=0.4)
        bot += v
    axd.set_xticks(range(7))
    axd.set_xticklabels(labs, fontsize=11, rotation=30, ha="right")
    axd.set_ylabel("fires", fontsize=15)
    axd.tick_params(axis="y", labelsize=13)
    axd.set_title(f"c  Burn duration (n = {len(k)})", loc="left", fontsize=17)
    axd.text(0.97, 0.9, f"median {med:.0f} days", transform=axd.transAxes, ha="right",
             fontsize=17, fontweight="bold")
    for a in (axm, axd):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)

    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "fire_timing.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
