"""Temporal observability: how often a reservoir has a usable area observation.

For each reservoir: number of usable dates, mean interval and maximum gap between consecutive
usable dates, for the direct record (Q0) and the enhanced record (Q0 + Q1). Several scenes on
the same day count as one date.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def interval_stats(dates: pd.Series) -> dict:
    d = pd.Series(pd.to_datetime(dates).dt.normalize().unique()).sort_values()
    if len(d) < 2:
        return {"n_dates": int(len(d)), "mean_interval_days": np.nan, "max_gap_days": np.nan}
    gaps = d.diff().dt.days.dropna()
    return {"n_dates": int(len(d)), "mean_interval_days": float(gaps.mean()), "max_gap_days": float(gaps.max())}


def reservoir_observability(scenes: pd.DataFrame, classes: pd.Series) -> dict:
    q0 = interval_stats(scenes.loc[classes.eq("Q0"), "date"])
    enhanced = interval_stats(scenes.loc[classes.isin(["Q0", "Q1"]), "date"])
    acquisitions = interval_stats(scenes["date"])
    out = {f"q0_{k}": v for k, v in q0.items()}
    out.update({f"q01_{k}": v for k, v in enhanced.items()})
    out.update({f"all_{k}": v for k, v in acquisitions.items()})
    return out
