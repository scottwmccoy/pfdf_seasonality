# pfdf_seasonality — development notes

Conventions for anyone, or any coding assistant, changing this code.
Machine-specific setup belongs in a gitignored `CLAUDE.local.md`, which Claude
Code reads alongside this file.

## Environment

Build once with `conda env create -f environment.yml` (conda-forge, strict
priority). The environment is `pfdf_seasonality_env`: repo name plus `_env`, so
the checkout and the interpreter are never confused. Never install into `base`.

It is the **minimum** to run the analysis. `xarray`, `zarr`, `fsspec` and
`s3fs` are deliberately absent because only `20_`, `21_` and `23_` need them,
and those re-extract CONUS404 from the cloud. Add them only if you are actually
re-extracting:

    conda install -n pfdf_seasonality_env -c conda-forge xarray zarr fsspec s3fs

## Data layout

Every path comes from `pfdf_seasonality.paths`. Never write
`Path(__file__).parent` in a script: that idiom is what the 2026-09-20
reorganization removed from 18 files, re-introducing it re-breaks the ability
to move either tree, and `tests/test_paths.py` fails on it.

    from pfdf_seasonality.paths import CONUS404, PROCESSED, REPORTS, FIGURES

`python -m pfdf_seasonality.paths` prints every resolved root and flags any
that is missing — the first thing to run when a path looks wrong.

**This repository is code only.** Nothing generated is committed; every output
goes to the data tree at `$PFDF_SEASONALITY_DATA`:

| Kind | Goes to |
|---|---|
| Text reports | `REPORTS` — `results/reports/` |
| Figures | `FIGURES` — `results/figures/` |
| Analysis-ready tables | `PROCESSED` — `data/processed/` |
| Raw inputs | `RAW` — `data/raw/`, never written by *analysis* code |

`data/raw/` holds externally sourced data, and acquisition code does write
there: `02_`/`06_`/`atlas14.py` keep their NOAA endpoint caches in
`data/raw/atlas14/`, `07_` writes NIFC incident records to `data/raw/nifc/`,
and `20_`/`21_` write the extracted CONUS404 `.npz` into `data/raw/conus404/`.
What never writes there is anything that derives a result — those go to
`data/processed/` and `results/`. The 1.6 GB of CONUS404 "raw" inputs are code
outputs in that sense, and the declared environment cannot regenerate them
without `xarray`/`fsspec`/`s3fs`/`zarr`.

Figures and reports are siblings under `results/` on purpose, and there is
exactly one of each directory. A second copy of a figure or report beside a
manuscript goes stale the first time a script is re-run.

**Working notes stay out of this repository.** Decision logs, reviews, triage
lists, talk plans and correspondence live with the data, not here. Code
comments and docstrings should carry what a user needs to run and trust the
code, without pointing at files a reader of this repository cannot see.

## Gotchas

**1. The two extract scripts are not re-runnable casually.** `20_` and `21_`
read roughly 770 GB from the HyTEST cloud store and take hours. The analysis
runs from the extracted `.npz` files. If you change them, verify against the
existing outputs rather than regenerating.

**2. `circular_mean_doy` uses 365.0, `circular` uses 365.25.** This
inconsistency predates the package and is preserved on purpose: every
seasonal-clock number (clock_doy, pred_days, residual_d, the 41-day forecast
error) was produced with 365.0. See the note in `seasons.py`.

**3. Two scripts need a differently shaped `SEASONS`.** `03_` wants lowercase
keys for its column names, `11_` wants a plain list. Both derive it from the
shared dict rather than redefining it. Keep it that way.

## Conventions

- **Never change a number silently.** `tests/test_headline_numbers.py` pins
  every value quoted in the abstract and the manuscript, parsed from the
  reports, so run the test suite after any refactor that touches analysis code:

      python -m pytest tests/ -q

  For a larger refactor, also re-run the affected scripts and diff their
  outputs against copies taken beforehand; that is what caught a real
  quarter-day shift during the reorganization, and the only legitimate
  differences are the absolute paths in "wrote ..." lines.

  A pin failing is **not** a license to edit the expected value. Either it is a
  bug, or it is a deliberate result change — in which case update the pin *and*
  every place the number is quoted, and say in the commit which number moved
  and why.
- **American English** everywhere, including figure labels and comments.
- **Figures**: Okabe-Ito via `style.apply()`; season colors from
  `style.SEASON_COLOR`. Do not paste a palette into a script.
- **Numbers in the manuscript** must trace to a file in `results/reports/`.
  If a number is not in a report, it is not ready to quote.
- **Source papers are referenced, not stored in git.** Cite the published
  inventories by DOI (see `NOTICE.md`).
