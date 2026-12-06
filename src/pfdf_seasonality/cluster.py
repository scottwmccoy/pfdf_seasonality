"""Fire identity and fire-cluster resampling.

Events at one fire share a burn scar, and often a storm, so they are not
independent draws. Any interval on an event-level statistic should resample
whole fires; resampling events understates it. See `docs/reviews/independence.md`
in the Box tree for how much: the effective sample is nearer the fire count
than the event count.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .paths import PROCESSED

__all__ = ["fire_ids", "fire_bootstrap"]


def fire_ids(event_ids: pd.Series, fallback: pd.Series) -> pd.Series:
    """One identifier per fire: the MTBS event id, else the compiled fire key.

    `fire_key` alone is not enough: before 2026-09-20 the literature source
    split single fires across several keys, and an MTBS id is the one identity
    that every source agrees on.
    """
    mt = pd.read_csv(PROCESSED / "inventory" / "pfdf_events_mtbs.csv", low_memory=False)
    fid = dict(zip(mt.event_id, mt.mtbs_event_id.fillna(mt.fire_key)))
    return event_ids.map(fid).fillna(fallback)


def fire_bootstrap(fires: np.ndarray, stat: Callable[[np.ndarray], object],
                   n: int = 10000, seed: int = 42) -> np.ndarray:
    """Resample whole fires with replacement; return `stat(indices)` per draw.

    `stat` receives the positions of the resampled events, so it can compute
    any statistic over arrays aligned with `fires`. The seed is fixed so a
    report regenerates to the same interval.
    """
    rng = np.random.default_rng(seed)
    fires = np.asarray(fires)
    uniq = np.unique(fires)
    idx = {f: np.flatnonzero(fires == f) for f in uniq}
    return np.asarray([stat(np.concatenate([idx[f] for f in rng.choice(uniq, len(uniq))]))
                       for _ in range(n)])
