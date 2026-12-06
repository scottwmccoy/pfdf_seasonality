"""Fetch NIFC containment dates for the analyzed fires that carry an IRWIN ID.

MTBS records ignition but not containment, and the literature database records
containment for 41 fires, almost none after 2017. The megafires of 2018-2022
(Dixie, Cedar Creek, Hermits Peak/Calf Canyon, McKinney) burned for months, so
a burn-duration figure without them understates the longest burns.

IRWIN, the federal incident registry, gives each fire since 2014 one ID. MTBS
carries it as ``irwinid`` (bare uppercase GUID); NIFC's WFIGS incident layer
carries it as ``IrwinID`` (the same GUID, in braces). One POSTed query for every
ID fetches the incident records, which hold FireDiscoveryDateTime,
ContainmentDateTime, ControlDateTime and FireOutDateTime.

Writes, under ``data/raw/nifc/``:
  wfigs_incidents_analysis_fires.csv   one row per IRWIN ID found
  wfigs_incidents_analysis_fires.json  the raw response, with the query and date

Raw inputs are never rewritten by analysis code; rerun this script to refresh.

  /opt/anaconda3/envs/pfdf_seasonality_env/bin/python scripts/07_fetch_nifc_containment.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd
import pyogrio
import requests

from pfdf_seasonality.cluster import fire_ids
from pfdf_seasonality.events import load_events
from pfdf_seasonality.paths import MTBS, RAW

SERVICE = ("https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
           "WFIGS_Incident_Locations/FeatureServer/0")
FIELDS = ["IrwinID", "IncidentName", "POOState", "IncidentSize", "FireDiscoveryDateTime",
          "ContainmentDateTime", "ControlDateTime", "FireOutDateTime"]
DATE_FIELDS = FIELDS[4:]
OUT = RAW / "nifc"


def analysis_irwin_ids() -> pd.DataFrame:
    """MTBS fires in the analysis set that carry an IRWIN ID."""
    ev = load_events(verbose=False)
    fires = set(fire_ids(ev.event_id, ev.fire_key))
    mt = pyogrio.read_dataframe(f"zip://{MTBS / 'mtbs_perimeter_data.zip'}", read_geometry=False,
                                columns=["event_id", "irwinid", "incid_name", "ig_date"])
    mt = mt[mt.event_id.isin(fires)]
    mt = mt[mt.irwinid.fillna("").str.strip() != ""].copy()
    mt["irwin_key"] = mt.irwinid.str.strip().str.strip("{}").str.upper()
    return mt.rename(columns={"event_id": "mtbs_event_id"})


def fetch(keys: list[str]) -> dict:
    where = "IrwinID IN (" + ",".join(f"'{{{k}}}'" for k in keys) + ")"
    params = {"where": where, "outFields": ",".join(FIELDS), "returnGeometry": "false",
              "f": "json", "resultRecordCount": 2000}
    r = requests.post(f"{SERVICE}/query", data=params, timeout=120)
    r.raise_for_status()
    j = r.json()
    if "error" in j:
        raise RuntimeError(f"WFIGS query failed: {j['error']}")
    if j.get("exceededTransferLimit"):
        raise RuntimeError("WFIGS returned a partial result; split the query")
    return {"service": SERVICE, "where": where, "out_fields": FIELDS,
            "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "response": j}


def main() -> None:
    mt = analysis_irwin_ids()
    keys = sorted(mt.irwin_key.unique())
    print(f"analysis fires with an IRWIN ID: {len(keys)}")
    raw = fetch(keys)
    rows = [f["attributes"] for f in raw["response"].get("features", [])]
    df = pd.DataFrame(rows, columns=FIELDS)
    for c in DATE_FIELDS:  # epoch milliseconds, UTC
        df[c] = pd.to_datetime(df[c], unit="ms", utc=True)
    df["irwin_key"] = df.IrwinID.str.strip("{}").str.upper()
    df = df.merge(mt[["irwin_key", "mtbs_event_id", "incid_name", "ig_date"]], on="irwin_key",
                  how="left")
    print(f"records returned: {len(df)} for {df.irwin_key.nunique()} IDs; "
          f"missing: {sorted(set(keys) - set(df.irwin_key))}")
    for c in DATE_FIELDS[1:]:
        print(f"  {c}: {df[c].notna().sum()} of {len(df)}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "wfigs_incidents_analysis_fires.json").write_text(json.dumps(raw, indent=1))
    df.to_csv(OUT / "wfigs_incidents_analysis_fires.csv", index=False)
    print("wrote", OUT / "wfigs_incidents_analysis_fires.csv")


if __name__ == "__main__":
    main()
