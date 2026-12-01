"""Temporal gap filling from neighbouring scenes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np
import pandas as pd

from ..constants import LAND_VALUE, OPEN_WATER_VALUE
from .masks import decode_masks

if TYPE_CHECKING:
    from ..shoreline_timeseries import AlgorithmSettings


def temporal_fill_unknowns(
    cls_center: np.ndarray,
    center_date: pd.Timestamp,
    center_filepath: str,
    df_window: pd.DataFrame,
    match_mask: np.ndarray,
    settings: AlgorithmSettings,
    read_neighbor: Callable[[pd.Series], np.ndarray],
    rescue_allowed: np.ndarray | None = None,
):
    """Fill unknown (and optionally land-rescue) pixels from neighbouring scenes.

    ``read_neighbor(row)`` returns the neighbour's class array, already prepared
    (JRC-zero forced to land, optional S1 IoU filter). ``rescue_allowed`` limits which
    target-scene land pixels may be re-assigned to water (None: any land pixel).
    """
    out = cls_center.copy()
    _, _, _, _, center_land, center_unknown, _ = decode_masks(out, match_mask)
    target_unknown = center_unknown & match_mask

    if settings.allow_land_rescue:
        rescue_zone = center_land & match_mask
        if rescue_allowed is not None:
            rescue_zone &= rescue_allowed
    else:
        rescue_zone = np.zeros_like(match_mask, dtype=bool)

    target_fill = target_unknown | rescue_zone
    if int(target_fill.sum()) == 0:
        return out, [center_date.strftime("%Y-%m-%d")], {
            "temporal_fill_pixels": 0,
            "temporal_fill_water_pixels": 0,
            "temporal_fill_land_pixels": 0,
            "temporal_land_rescue_pixels": 0,
        }

    half = pd.Timedelta(days=settings.window_days / 2)
    t0 = center_date - half
    t1 = center_date + half
    sub = df_window[(df_window["date"] >= t0) & (df_window["date"] <= t1)].copy()
    sub = sub[sub["filepath"] != center_filepath].copy()
    if not settings.use_s1_in_hls_temporal_fill:
        sub = sub[sub["product"] == "dswx-hls"].copy()

    used_dates = [center_date.strftime("%Y-%m-%d")] + sub["date"].dt.strftime("%Y-%m-%d").tolist()
    if len(sub) == 0:
        return out, used_dates, {
            "temporal_fill_pixels": 0,
            "temporal_fill_water_pixels": 0,
            "temporal_fill_land_pixels": 0,
            "temporal_land_rescue_pixels": 0,
        }

    height, width = out.shape
    sum_w = np.zeros((height, width), dtype=np.float32)
    sum_water = np.zeros((height, width), dtype=np.float32)
    n_clear = np.zeros((height, width), dtype=np.uint16)
    n_water = np.zeros((height, width), dtype=np.uint16)
    denom = int(match_mask.sum())

    for _, neighbor in sub.iterrows():
        arr_use = read_neighbor(neighbor)
        _, _, water_any, _, land, _, _ = decode_masks(arr_use, match_mask)
        clear_sup = (water_any | land) & match_mask
        clear_frac = (int(clear_sup.sum()) / denom) if denom > 0 else 0.0
        img_w = max(clear_frac, settings.img_weight_floor)
        clear_weight = clear_sup.astype(np.float32) * img_w
        sum_w += clear_weight
        sum_water += water_any.astype(np.float32) * clear_weight
        n_clear += clear_sup.astype(np.uint16)
        n_water += (water_any & clear_sup).astype(np.uint16)

    ok = sum_w > 0
    ratio = np.zeros_like(sum_w, dtype=np.float32)
    ratio[ok] = sum_water[ok] / sum_w[ok]

    if settings.temporal_fill_mode == "ratio":
        fill_water = target_fill & ok & (n_clear >= settings.min_clear_obs) & (ratio >= settings.water_frac_thr)
        fill_land = target_unknown & ok & (n_clear >= settings.min_clear_obs) & (ratio < settings.water_frac_thr)
    elif settings.temporal_fill_mode == "maxwater":
        fill_water = target_fill & (n_clear >= settings.min_clear_obs) & (n_water >= settings.maxwater_min_water_obs)
        fill_land = target_unknown & (n_clear >= settings.min_clear_obs) & (n_water == 0)
    else:
        raise ValueError("temporal_fill_mode must be 'ratio' or 'maxwater'")

    out[fill_water] = OPEN_WATER_VALUE
    out[fill_land] = LAND_VALUE

    stats = {
        "temporal_fill_pixels": int((target_unknown & (fill_water | fill_land)).sum()),
        "temporal_fill_water_pixels": int((target_unknown & fill_water).sum()),
        "temporal_fill_land_pixels": int(fill_land.sum()),
        "temporal_land_rescue_pixels": int((rescue_zone & fill_water).sum()),
    }
    return out, used_dates, stats
