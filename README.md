# pfdf_seasonality

What sets the time of year that postfire debris flows occur across the western
United States, and how far ahead it can be predicted.

The result: debris-flow seasonality follows the climatology of **intense
short-duration rainfall**, not rainfall amount. Where those two diverge, the
intensity climatology assigns more probability to the month the flow actually
occurred in 90% of cases (69 of 77, binomial p = 3×10⁻¹³). That makes the
expected time of year predictable from prefire climatology and the ignition
date alone, to a 41-day median error — better than a constant-lag model fit to
the observations (54 days).

Built from 320 fire-by-date events across 3,204 published debris-flow records.

Supports the AGU Fall Meeting 2026 abstract and a manuscript in preparation.
**Numbers here are current as of the last run, not final** — the abstract was
submitted before several corrections to the compilation. Anything quoted from
this repository should be checked against the generated reports rather than
against the abstract.

## Two trees

This repository is code only. Everything it reads and everything it writes —
bulk data, generated figures, generated reports, and the manuscripts — lives in
Box:

```
~/git/code/pfdf_seasonality/          this repository
    src/pfdf_seasonality/             importable package
    scripts/                          ordered pipeline
    tests/

$PFDF_SEASONALITY_DATA/               the Box tree
    data/raw/                         immutable inputs
    data/processed/                   analysis-ready tables
    results/figures/                  generated .png
    results/reports/                  generated .txt
    manuscripts/                      abstract and paper draft
```

`src/pfdf_seasonality/paths.py` resolves every path. No script computes one
from its own location, so either tree can move without breaking the other.

## Setup

```bash
conda env create -f environment.yml
conda activate pfdf_seasonality_env
```

The environment is named for the repository with an `_env` suffix, so it is
obvious which is the checkout and which is the interpreter. It is the minimum
needed to run the analysis; `xarray`, `zarr`, `fsspec` and `s3fs` are left out
because they are only required to re-extract CONUS404 from the cloud (see
`environment.yml`).

`environment.yml` installs the package in editable mode. If the Box tree is not
in the default location:

```bash
export PFDF_SEASONALITY_DATA="/path/to/Seasonality"
python -m pfdf_seasonality.paths      # prints every resolved root
```

## Running the pipeline

Scripts are numbered in dependency order and each runs alone. Most read the
processed tables already in Box, so a normal session starts at `10_`.

| Stage | Scripts | Notes |
|---|---|---|
| Build the inventory | `00`, `01` | Compiles published inventories; matches MTBS ignition dates |
| Build the climatology | `02`–`06` | Atlas 14 station AMS, NCEI normals, joins. `02`/`06` hit the NOAA API |
| Core analysis | `10`–`12` | Model comparison, ignition lags, first-flow forecast |
| Reanalysis comparison | `20`–`25` | `20`/`21` re-extract CONUS404: ~770 GB of cloud reads, hours. Do not run casually |
| Figures | `scripts/plots/` | Write to `$PFDF_SEASONALITY_DATA/results/figures/` |
| Checks | `scripts/checks/` | Standalone audits: record comparability, date basis, post-fire lags, independent-review follow-ups |

```bash
python scripts/10_analyze_seasonality.py
python scripts/11_analyze_ignition_lags.py
python scripts/12_predict_first_flow.py
python scripts/plots/plot_seasonality_story.py
```

## What each file is

### `src/pfdf_seasonality/`

| Module | What it is |
|---|---|
| `paths.py` | Every path in the project. Resolves `$PFDF_SEASONALITY_DATA`; `python -m pfdf_seasonality.paths` prints and checks them all |
| `seasons.py` | `SEASONS`, `MONTH_TO_SEASON` and the shared numerics: `normalize`, `season_of`, `circular`, `circular_mean_doy`, `to_xy`, `doy_to_date`, `circ_diff_days` |
| `events.py` | `load_events`: the compiled events scoped to the analyzed population (runoff-generated, dated after their fire) |
| `cluster.py` | One identity per fire, and the fire-cluster bootstrap every interval uses |
| `style.py` | Okabe-Ito palette, season colors, matplotlib defaults (`style.apply()`), western-US map framing |
| `report.py` | `tee`: capture a script's console output to its report file |
| `atlas14.py` | NOAA Atlas 14 client: the PFDS seasonality endpoint, and parsers for the station annual-maximum series (four file layouts across volumes) |

### `scripts/`, in pipeline order

| Script | Produces |
|---|---|
| `00_compile_inventory.py` | The compiled database: 320 fire-by-date events from 3,204 debris-flow records in 10 published sources |
| `01_match_mtbs.py` | MTBS fire identity and ignition dates for each event (284 of the 302 events from 1984 on) |
| `02_fetch_atlas14_grid.py` | A 0.5-degree probe of the Atlas 14 seasonality endpoint |
| `03_build_station_seasonality.py` | Per-station seasonality of the 15-, 30- and 60-min annual maxima |
| `04_add_precip_normals.py` | NCEI 1991-2020 monthly normals attached to stations |
| `05_join_rainfall_seasonality.py` | Rainfall climatology at each event (IDW, k = 5, within 150 km) |
| `06_fetch_event_durations.py` | Retained as a negative result: the endpoint serves no 24-hour or 10-day seasonality. Refuses to run |
| `07_fetch_nifc_containment.py` | NIFC official containment dates, by IRWIN ID, for the fire-timing figure |
| `10_analyze_seasonality.py` | **Core result**: uniform, amount and intensity models compared; regimes; the decisive subset |
| `11_analyze_ignition_lags.py` | Fire-to-first-flow intervals and the seasonal clock |
| `12_predict_first_flow.py` | First-flow forecast skill against a fitted constant-lag baseline |
| `20_extract_conus404.py` | CONUS404 instantaneous rate. Hours of cloud reads |
| `21_extract_conus404_hourly.py` | CONUS404 1-hour accumulation. About 770 GB of cloud reads |
| `22_analyze_conus404.py` | The seasonality analysis repeated on CONUS404 |
| `23_validate_duration_sensitivity.py` | One-tile test of rate against 1-hour accumulation |
| `24_compare_conus404_durations.py` | Full-domain duration bracket (method superseded by `25_`) |
| `25_evaluate_products.py` | Eight rainfall products compared: gauges, reanalysis and native 15-min |

### `scripts/checks/`, standalone audits

| Script | Asks |
|---|---|
| `record_comparability_map.py` | Are records from different inventories comparable? |
| `date_basis_audit.py` | Which sources date a flow by its storm, and which by a later survey? |
| `postfire_lag_cutoff.py` | Should the analysis stop some years after the fire? (No cutoff is applied) |
| `review_followups.py` | The disclosures an independent review asked for, recomputed on the current sample, including the within-regime tests |
| `damaging_event_seasonality.py` | Do damaging postfire events, an independent dataset, peak in the same seasons? |
| `thomas2026_overlap.py` | What the Thomas et al. (2026) damage register adds, and why it is not merged |
| `event_grain.py` | Why an event is one storm at one burn area: what a finer spatial grain would do to the event count and the season shares; and the count of debris flows rather than records, with the Dolan segments linked into connected channel networks |

### `scripts/plots/`

One script per figure, each writing to `results/figures/`: the main result
(`plot_seasonality_story`), the climatology maps (`plot_station_seasonality`,
`plot_atlas14_grid`), ignition lags (`plot_ignition_lags`), gauges against
CONUS404 (`plot_gauge_vs_conus404`), and the figures made for the AGU 2026 talk
(`plot_database_map`, `plot_two_clocks`, `plot_literature_dixie`,
`plot_talk_regimes`, `plot_fire_timing`). `12_`, `24_`, `25_` and three of the
checks draw their own.

### `tests/`

| File | Guards |
|---|---|
| `test_seasons.py` | The shared constants and helpers, including the 365.0-day pin on `circular_mean_doy` |
| `test_paths.py` | The layout: fails if a script computes a path from its own location or redefines a shared constant |
| `test_headline_numbers.py` | Every number quoted in the abstract and the manuscript, parsed from the reports: 43 pins, plus tests that would catch a semantic inversion even if a pin were updated |

The 19 code-level tests run anywhere. The headline-number tests skip, rather
than fail, when the data tree is unavailable.

## Data sources

NOAA Atlas 14 station annual-maximum series (15/30/60-min) and the PFDS
seasonality endpoint; NOAA NCEI 1991-2020 monthly normals; MTBS burn
perimeters and ignition dates; CONUS404 via the HyTEST OSN pod; published
debris-flow inventories (see `NOTICE.md`). Attribution and terms are in
`NOTICE.md`.

## License

MIT, see `LICENSE`.
