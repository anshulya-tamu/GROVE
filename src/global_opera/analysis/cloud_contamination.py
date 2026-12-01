"""Cloud contamination of DSWx-HLS scenes.

The scene table's ``cloud_raw_pct`` is the Cloud Contamination Fraction (CCF, in percent): the
unresolved pixels (cloud, cloud shadow, missing coverage) as a share of unresolved plus
water-classified pixels, inside the domain with historical water occurrence (main text Eq. 1).

The Cloud-Affected Scene Fraction CASF_q is the share of a reservoir's ice-free scenes whose
CCF exceeds q (main text Eq. 2).
"""

from __future__ import annotations

import pandas as pd

from .validation import frozen


def casf(scenes: pd.DataFrame, q_pct: float = 20.0) -> float:
    """CASF_q of one reservoir's DSWx-HLS scene table (frozen scenes excluded); NaN without ice-free scenes."""
    ccf = pd.to_numeric(scenes.loc[~frozen(scenes), "cloud_raw_pct"], errors="coerce").dropna()
    return float((ccf > q_pct).mean()) if len(ccf) else float("nan")


def casf_table(scenes: pd.DataFrame, thresholds=(10, 20, 50, 75)) -> pd.DataFrame:
    """CASF at several CCF thresholds, with the number of ice-free scenes."""
    n = int((~frozen(scenes)).sum())
    return pd.DataFrame([{"ccf_threshold_pct": q, "casf": casf(scenes, q), "ice_free_scenes": n} for q in thresholds])


def median_ccf_by_month(scenes: pd.DataFrame) -> pd.Series:
    """Median CCF (%) of ice-free scenes by calendar month."""
    s = scenes[~frozen(scenes)]
    return pd.to_numeric(s["cloud_raw_pct"], errors="coerce").groupby(pd.to_datetime(s["date"]).dt.month).median().reindex(range(1, 13))
