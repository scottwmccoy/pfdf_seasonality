"""The numbers the 2026-09-20 independent review said the paper must disclose.

Each was first measured during an independent review on the sample as it stood
BEFORE the compilation fixes and the removal of the post-fire window. Those
fixes moved every denominator, so the review's figures cannot be quoted. This
recomputes each one on the current sample, so the paper cites a generated
report rather than a stale review.

Items keep the review's numbering (B1-B10).

  python scripts/checks/review_followups.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pfdf_seasonality.cluster import fire_bootstrap, fire_ids  # noqa: E402
from pfdf_seasonality.events import load_events  # noqa: E402
from pfdf_seasonality.paths import PROCESSED  # noqa: E402
from pfdf_seasonality.report import tee  # noqa: E402
from pfdf_seasonality.seasons import MONTH_TO_SEASON, circular  # noqa: E402

GAUGE = PROCESSED / "seasonality" / "pfdf_events_gauge_seasonality.csv"
MID_DOY = {"DJF": 15, "MAM": 105, "JJA": 196, "SON": 288}


def decisive(g: pd.DataFrame) -> pd.DataFrame:
    use = g[g.int60m_ok.fillna(False).astype(bool) & g.wet_ok.fillna(False).astype(bool)]
    return use[use.int60m_season != use.wet_season]


def main() -> None:
    g = pd.read_csv(GAUGE, low_memory=False, parse_dates=["event_date", "fire_start_date"])
    g["df_season"] = g.event_date.dt.month.map(MONTH_TO_SEASON)
    dis = decisive(g)
    hit = (dis.df_season == dis.int60m_season)
    wet = (dis.df_season == dis.wet_season)

    print("=" * 76)
    print("REVIEW FOLLOW-UPS — recomputed on the current sample")
    print("=" * 76)
    print(f"  decisive subset: n = {len(dis)}   "
          f"intense {100*hit.mean():.1f}%   wettest {100*wet.mean():.1f}%   "
          f"ratio {hit.mean()/wet.mean():.1f}:1")

    # ---------------------------------------------------------------- B1
    print("\n" + "-" * 76)
    print('B1. "Strengthens when the wet season arrives first" — is it significant?')
    print("-" * 76)
    d = dis.dropna(subset=["fire_start_date"]).copy()
    fdoy = d.fire_start_date.dt.dayofyear.to_numpy()

    def days_until(season):
        return (np.array([MID_DOY[s] for s in season]) - fdoy) % 365

    # not `first`: that name collides with DataFrame.first, and attribute
    # access then silently returns the method instead of the column
    d["arrives_first"] = np.where(
        days_until(d.int60m_season) < days_until(d.wet_season), "intense", "wettest")
    tab = []
    for grp in ("wettest", "intense"):
        sub = d[d.arrives_first == grp]
        k = int((sub.df_season == sub.int60m_season).sum())
        tab.append((grp, k, len(sub)))
        print(f"  {grp + ' season arrives first':30s} {k}/{len(sub)} "
              f"= {100*k/len(sub):.1f}% in the intense season")
    (_, kw, nw), (_, ki, ni) = tab
    odds, p = stats.fisher_exact([[kw, nw - kw], [ki, ni - ki]])
    print(f"\n  difference {100*kw/nw - 100*ki/ni:+.1f} points, "
          f"Fisher exact p = {p:.2f}, odds ratio {odds:.2f}")
    print("  => NOT significant. The defensible claim is 'does not weaken',")
    print("     which still refutes decaying susceptibility; 'strengthens' does not")
    print("     survive. Susceptibility decay predicts the preference should WEAKEN")
    print("     when the wet season comes first, and it does not.")

    # ---------------------------------------------------------------- B2
    print("\n" + "-" * 76)
    print("B2. Which regime does the decisive test actually speak to?")
    print("-" * 76)
    vc = dis.int60m_season.value_counts()
    print(f"  intense-season regime of the {len(dis)} decisive events: {vc.to_dict()}")
    print(f"  JJA-intense share: {100*vc.get('JJA', 0)/len(dis):.0f}%")
    print("\n  This is mechanical, not a sampling accident: in coastal and southern")
    print("  California the wettest and most-intense seasons are BOTH winter, so a")
    print("  winter event can never be decisive. The decisive test is evidence about")
    print("  the summer/monsoon regime alone. The winter regime rests on the model")
    print("  comparison and the regime statistics instead. Say so.")

    # ---------------------------------------------------------------- B4
    print("\n" + "-" * 76)
    print("B4. Events are not independent — report fire-weighted numbers too")
    print("-" * 76)
    mt = pd.read_csv(PROCESSED / "inventory" / "pfdf_events_mtbs.csv", low_memory=False)
    fid = dict(zip(mt.event_id, mt.mtbs_event_id.fillna(mt.fire_key)))
    dis = dis.assign(fire=dis.event_id.map(fid).fillna(dis.fire_key))
    allf = g.assign(fire=g.event_id.map(fid).fillna(g.fire_key))
    same_day = allf.groupby("event_date").fire.nunique()
    n_shared = int(allf.event_date.map(same_day).gt(1).sum())
    print(f"  {len(allf)} events from {allf.fire.nunique()} fires")
    print(f"  {n_shared} ({100*n_shared/len(allf):.0f}%) fall on a date when another "
          "fire also produced flows")
    print(f"  decisive subset: {len(dis)} events from {dis.fire.nunique()} fires")
    per_fire = dis.groupby("fire").apply(
        lambda s: pd.Series({"int": (s.df_season == s.int60m_season).mean(),
                             "wet": (s.df_season == s.wet_season).mean()}),
        include_groups=False)
    print(f"\n  event-weighted : {100*hit.mean():.1f}% intense vs {100*wet.mean():.1f}% wettest")
    print(f"  fire-weighted  : {100*per_fire['int'].mean():.1f}% intense vs "
          f"{100*per_fire['wet'].mean():.1f}% wettest")
    print("\n  Directions are unchanged; the PRECISION is what dependence costs.")
    print("  Report both, and say the effective sample is nearer the fire count.")

    # ---------------------------------------------------------------- B5
    print("\n" + "-" * 76)
    print("B5. The ratio depends on calendar bins; the binning-free score does not")
    print("-" * 76)
    P = dis[[f"int60m_p{m:02d}" for m in range(1, 13)]].to_numpy(float)
    P = P / P.sum(axis=1, keepdims=True)
    W = dis[[f"wet_p{m:02d}" for m in range(1, 13)]].to_numpy(float)
    W = W / W.sum(axis=1, keepdims=True)
    mi = dis.event_date.dt.month.to_numpy() - 1
    r = np.arange(len(dis))
    closer = P[r, mi] > W[r, mi]
    print(f"  decisive events whose observed month the intensity climatology assigns")
    print(f"  more probability than the amount climatology: {closer.sum()}/{len(dis)} "
          f"= {100*closer.mean():.1f}%  (binomial p = "
          f"{stats.binomtest(int(closer.sum()), len(dis), 0.5).pvalue:.1e})")
    print("\n  No seasons, no bin edges, no ratio -- just which model put more")
    print("  probability on the month the flow actually happened. Lead with this.")

    # ---------------------------------------------------------------- B6
    print("\n" + "-" * 76)
    print("B6. Is the decisive subset carried by one storm chain?")
    print("-" * 76)
    top = dis.groupby("fire").size().sort_values(ascending=False).head(5)
    print("  largest contributing fires:")
    for f, n in top.items():
        sub = dis[dis.fire == f]
        print(f"    {str(f):<28} {n:>3} events, "
              f"{100*(sub.df_season == sub.int60m_season).mean():.0f}% in the intense season")
    share = 100 * top.iloc[0] / len(dis)
    print(f"\n  largest single fire is {share:.0f}% of the subset")
    yr = dis.event_date.dt.year.value_counts().sort_index()
    print(f"  by year: {yr.to_dict()}")

    # ---------------------------------------------------------------- B7
    print("\n" + "-" * 76)
    print("B7. The suspect-date filter is load-bearing — disclose it")
    print("-" * 76)
    ev_all = load_events(verbose=False)
    susp = ev_all[ev_all.date_precision.astype(str).str.startswith("suspect")]
    print(f"  {len(susp)} events dropped, all coded 1 January: "
          f"{susp.state.value_counts().to_dict()}")
    # What the headline becomes if the filter is switched off. The suspect
    # events carry no gauge climatology (10_ drops them before the IDW), so
    # reuse that script's own interpolation rather than a second copy of it.
    import importlib
    _an = importlib.import_module("10_analyze_seasonality")
    st = pd.read_csv(_an.STATIONS)
    st = st[st.western_us & ~st.short_record]
    from pfdf_seasonality.seasons import normalize, season_of
    keep = ["event_id", "event_date", "latitude", "longitude"]
    P, _, ok_i = _an.idw(susp[keep], st[st.duration == "60m"],
                         [f"month_frac_{m:02d}" for m in range(1, 13)])
    Q, _, ok_w = _an.idw(susp[keep], st[(st.duration == "60m") & st.has_normals],
                         [f"prcp_norm_{m:02d}" for m in range(1, 13)])
    add = susp.assign(int60m_season=np.where(ok_i, season_of(normalize(P))[0], None),
                      wet_season=np.where(ok_w, season_of(normalize(Q))[0], None),
                      df_season=susp.event_date.dt.month.map(MONTH_TO_SEASON))
    add = add[add.int60m_season.notna() & add.wet_season.notna()]
    add_dis = add[add.int60m_season != add.wet_season]
    if len(add_dis):
        n2 = len(dis) + len(add_dis)
        h2 = (hit.sum() + (add_dis.df_season == add_dis.int60m_season).sum()) / n2
        w2 = (wet.sum() + (add_dis.df_season == add_dis.wet_season).sum()) / n2
        print(f"\n  with the filter OFF, {len(add_dis)} of them enter the decisive subset:")
        print(f"    {len(dis)} -> {n2} events, {100*hit.mean():.1f}% -> {100*h2:.1f}% intense, "
              f"{100*wet.mean():.1f}% -> {100*w2:.1f}% wettest")
        print(f"    ratio {hit.mean()/wet.mean():.1f}:1 -> {h2/w2:.1f}:1")
    print("  Idaho is a summer-intense regime, so a 1 January placeholder forces the")
    print("  event onto the WETTEST side and fabricates winter debris flows in a")
    print("  paper about seasonality. The filter is necessary, not merely defensible.")
    print("  What the paper owes the reader is that the headline is sensitive to it.")

    # ---------------------------------------------------------------- B8
    print("\n" + "-" * 76)
    print("B8. How decisively is the amount model beaten?")
    print("-" * 76)
    wet_season_share = W.max(axis=1)
    margin = np.sort(W, axis=1)[:, -1] - np.sort(W, axis=1)[:, -2]
    print(f"  amount model's probability on its own favoured month: "
          f"median {np.median(wet_season_share):.3f}")
    print(f"  its margin over the runner-up month: median {np.median(margin):.3f}")
    print(f"  the amount model's own hit rate on the decisive subset: "
          f"{100*wet.mean():.1f}%")
    print("\n  The amount model barely commits, so beating it is a weaker statement")
    print("  than the ratio makes it sound. Report the binning-free score (B5) as")
    print("  the primary evidence and the ratio as a descriptive summary.")

    # ------------------------------------------------------- regime circulars
    print("\n" + "-" * 76)
    print("Regime summary, for the writing")
    print("-" * 76)
    for reg in ("DJF", "JJA"):
        sub = g[g.int60m_season == reg]
        mean_doy, R, p = circular(sub.event_date.dt.dayofyear.to_numpy())
        print(f"  {reg}: n = {len(sub)}, R = {R:.2f}, Rayleigh p = {p:.1e}")

    regime_tests(g)


def regime_tests(g: pd.DataFrame) -> None:
    """B9 and B10: the binning-free test split by regime, and the winter onset.

    Added 2026-12-06 while planning the AGU talk. The pooled score hides that
    the decisive subset is all summer-regime events (B2), so the test is run
    inside each regime, with intervals that resample fires rather than events.
    """
    g = g[g.int60m_ok.fillna(False).astype(bool) & g.wet_ok.fillna(False).astype(bool)].copy()
    g["fire"] = fire_ids(g.event_id, g.fire_key)
    P = g[[f"int60m_p{m:02d}" for m in range(1, 13)]].to_numpy(float)
    P = P / P.sum(axis=1, keepdims=True)
    W = g[[f"wet_p{m:02d}" for m in range(1, 13)]].to_numpy(float)
    W = W / W.sum(axis=1, keepdims=True)
    mi = g.event_date.dt.month.to_numpy() - 1
    r = np.arange(len(g))
    pi, pw = P[r, mi], W[r, mi]
    win = pi > pw
    llr = np.log(pi) - np.log(pw)          # per-event log-likelihood gain, M2 - M1

    # ---------------------------------------------------------------- B9
    print("\n" + "-" * 76)
    print("B9. The binning-free test inside each regime, fire-cluster intervals")
    print("-" * 76)
    print("  Score: share of events whose observed month the intensity climatology")
    print("  gave more probability than the amount climatology. 50% = coin flip.\n")
    fires = g.fire.to_numpy()
    groups = [("summer regime", g.int60m_season.eq("JJA").to_numpy()),
              ("  where wettest = most intense", (g.int60m_season.eq("JJA") & g.int60m_season.eq(g.wet_season)).to_numpy()),
              ("winter regime", g.int60m_season.eq("DJF").to_numpy()),
              ("decisive subset", g.int60m_season.ne(g.wet_season).to_numpy()),
              ("every scored event", np.ones(len(g), bool))]
    print(f"  {'group':<32}{'n':>5}{'fires':>7}{'score':>8}{'95% CI':>10}{'binom p':>10}{'M2-M1':>9}{'95% CI':>15}")
    for lab, m in groups:
        ix = np.flatnonzero(m)
        k, n = int(win[ix].sum()), len(ix)
        sb = fire_bootstrap(fires[ix], lambda j, v=win[ix]: v[j].mean())
        lb = fire_bootstrap(fires[ix], lambda j, v=llr[ix]: v[j].sum())
        print(f"  {lab:<32}{n:>5}{len(np.unique(fires[ix])):>7}{100*k/n:>7.1f}%"
              f"{100*np.percentile(sb, 2.5):>5.0f}-{100*np.percentile(sb, 97.5):<4.0f}"
              f"{stats.binomtest(k, n, 0.5).pvalue:>10.1e}{llr[ix].sum():>+9.1f}"
              f"{np.percentile(lb, 2.5):>+8.1f} to {np.percentile(lb, 97.5):<+6.1f}")
    print("\n  The vote (score) and the log-likelihood answer different questions. The")
    print("  vote counts events; the likelihood weighs how badly each model missed. They")
    print("  agree in summer. In winter the vote is a coin flip while the likelihood")
    print("  still favors intensity, with an interval clear of zero: B10 shows why.")

    # ---------------------------------------------------------------- B10
    print("\n" + "-" * 76)
    print("B10. Winter regime: the vote is a coin flip, so where is the likelihood gain?")
    print("-" * 76)
    print("  The year is cut into three windows that together cover every month, so")
    print("  nothing here is a window chosen after looking. Each row compares the share")
    print("  of winter-regime flows observed in that window with the share each")
    print("  climatology expects, and gives that window's part of the log-likelihood.\n")
    w = np.flatnonzero(g.int60m_season.eq("DJF").to_numpy())
    gw, fw = g.iloc[w], fires[w]
    mo_w = gw.event_date.dt.month.to_numpy()
    print(f"  {len(gw)} winter-regime events from {len(np.unique(fw))} fires\n")
    print(f"  {'window':<30}{'flows':>6}{'observed':>10}{'[fire CI]':>11}{'amount':>9}"
          f"{'intensity':>11}{'M2-M1':>9}{'fires':>7}")
    for lab, months in [("Oct-Nov, before the wet season", [10, 11]),
                        ("Dec-Apr, the wet-season core", [12, 1, 2, 3, 4]),
                        ("May-Sep, the dry season", [5, 6, 7, 8, 9])]:
        obs = np.isin(mo_w, months)
        cols = [m - 1 for m in months]
        eA, eI = W[w][:, cols].sum(axis=1), P[w][:, cols].sum(axis=1)
        bs = fire_bootstrap(fw, lambda j, v=obs: v[j].mean())
        print(f"  {lab:<30}{obs.sum():>6}{100*obs.mean():>9.1f}%"
              f"{'':>2}{100*np.percentile(bs, 2.5):>3.0f}-{100*np.percentile(bs, 97.5):<4.0f}"
              f"{100*eA.mean():>8.1f}%{100*eI.mean():>10.1f}%{llr[w][obs].sum():>+9.1f}"
              f"{len(np.unique(fw[obs])):>7}")
    print(f"  {'whole year':<30}{len(gw):>6}{'':>32}{llr[w].sum():>+9.1f}")

    print("\n  Sensitivity. Some dates fall on the 15th, which can mark a month-level")
    print("  date; the test uses months only, but the gain is recomputed without them.")
    prec = gw.date_precision.astype(str).to_numpy()
    exact = np.flatnonzero((prec == "day") & (gw.event_date.dt.day.to_numpy() != 15))
    lb = fire_bootstrap(fw[exact], lambda j, v=llr[w][exact]: v[j].sum())
    print(f"  day-precision dates, none on the 15th (n={len(exact)}): M2-M1 = "
          f"{llr[w][exact].sum():+.1f}, fire-cluster 95% CI {np.percentile(lb, 2.5):+.1f} "
          f"to {np.percentile(lb, 97.5):+.1f}")
    on = np.isin(mo_w[exact], [10, 11])
    print(f"  Oct-Nov share on those dates: {100*on.mean():.1f}% observed against "
          f"{100*W[w][exact][:, [9, 10]].sum(axis=1).mean():.1f}% (amount) and "
          f"{100*P[w][exact][:, [9, 10]].sum(axis=1).mean():.1f}% (intensity)")

    # Fresh burns? Oct-Nov is the first rain a summer burn sees, when it is most
    # susceptible, so an Oct-Nov excess could be the burn rather than the
    # rainfall. Burns more than a year old have passed that window.
    lag_w = (gw.event_date - gw.fire_start_date).dt.days.to_numpy()
    old = np.flatnonzero(lag_w > 365)
    on = np.isin(mo_w[old], [10, 11])
    print(f"\n  Fresh burns? Events more than a year after ignition (n={len(old)}, "
          f"{len(np.unique(fw[old]))} fires): Oct-Nov share")
    print(f"  {100*on.mean():.1f}% observed against "
          f"{100*W[w][old][:, [9, 10]].sum(axis=1).mean():.1f}% (amount) and "
          f"{100*P[w][old][:, [9, 10]].sum(axis=1).mean():.1f}% (intensity). Small n; a")
    print("  consistency check, not a test.")

    srcs = gw.sources.astype(str)
    dry = np.isin(mo_w, [5, 6, 7, 8, 9])
    print(f"\n  Without Oakley. Of the {dry.sum()} dry-season (May-Sep) flows, "
          f"{int((dry & srcs.eq('oakley2025').to_numpy()).sum())} come only from Oakley et al.")
    print(f"  (2025) and {int((dry & srcs.str.contains('oakley2025').to_numpy()).sum())} have "
          "some Oakley input. Oakley is dated by observation and licensed")
    print("  CC BY-NC-ND, so the paper may have to stand without it (NOTICE.md).")
    core_m = [12, 1, 2, 3, 4]
    for lab, keep in [("all sources", np.ones(len(gw), bool)),
                      ("without Oakley-only events", ~srcs.eq("oakley2025").to_numpy()),
                      ("without any Oakley contribution", ~srcs.str.contains("oakley2025").to_numpy())]:
        k = np.flatnonzero(keep)
        lb = fire_bootstrap(fw[k], lambda j, v=llr[w][k]: v[j].sum())
        out_obs = 100 * (1 - np.isin(mo_w[k], core_m).mean())
        out_a = 100 * (1 - W[w][k][:, [m - 1 for m in core_m]].sum(axis=1).mean())
        out_i = 100 * (1 - P[w][k][:, [m - 1 for m in core_m]].sum(axis=1).mean())
        print(f"  {lab:<32} n={len(k):>3}, {len(np.unique(fw[k])):>2} fires: outside wet season "
              f"{out_obs:4.1f}% (amount {out_a:4.1f}%, intensity {out_i:4.1f}%); M2-M1 "
              f"{llr[w][k].sum():+.1f}, CI {np.percentile(lb, 2.5):+.1f} to {np.percentile(lb, 97.5):+.1f}")
    print("\n  Reading it: on the coast the two climatologies peak in the same months,")
    print("  so the core of winter cannot tell them apart and the per-event vote in B9")
    print("  is a coin flip. The difference is in the flows that fall OUTSIDE the wet")
    print("  season, before it or in the dry summer, which the amount climatology says")
    print("  should almost never happen and the intensity climatology expects. Compare")
    print("  the observed column with the two expectations row by row. The window")
    print("  split explains the regime's log-likelihood; it is not a separate test.")

if __name__ == "__main__":
    with tee("review_followups_report.txt"):
        main()
