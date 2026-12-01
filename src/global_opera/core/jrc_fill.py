"""Fill unknown pixels from JRC occurrence, and the JRC IoU filter for S1."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..constants import CLOUD_SHADOW_VALUE, LAND_VALUE, NODATA_VALUE, OPEN_WATER_VALUE, WATER_CODES
from .masks import jrc_valid_mask
from .morphology import binary_dilate

if TYPE_CHECKING:
    from ..shoreline_timeseries import AlgorithmSettings


def fill_unknown_with_jrc(cls_arr: np.ndarray, occ: np.ndarray, theta: int, match_mask: np.ndarray) -> np.ndarray:
    out = cls_arr.copy()
    unknown = np.isin(out, [CLOUD_SHADOW_VALUE, NODATA_VALUE]) & match_mask
    valid_occ = jrc_valid_mask(occ)
    out[unknown & valid_occ & (occ >= float(theta))] = OPEN_WATER_VALUE
    out[unknown & ((~valid_occ) | (occ < float(theta - 10)))] = LAND_VALUE
    return out


def iou_score(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = int((mask_a & mask_b).sum())
    union = int((mask_a | mask_b).sum())
    return float("nan") if union == 0 else inter / union


def best_jrc_threshold_iou(obs_water: np.ndarray, occ: np.ndarray, match_mask: np.ndarray, settings: AlgorithmSettings):
    support = match_mask & jrc_valid_mask(occ) & (occ >= settings.min_occ_support)
    obs = obs_water & support
    if int(obs.sum()) == 0 or int(support.sum()) == 0:
        return None, None, float("nan"), "no_observed_water"

    coarse_scores = []
    coarse_grid = settings.thr_coarse or list(range(5, 96, 5))
    for th in coarse_grid:
        coarse_scores.append(iou_score(obs, jrc_valid_mask(occ) & (occ >= int(th)) & support))

    theta_coarse = int(coarse_grid[int(np.nanargmax(coarse_scores))])
    fine_grid = list(range(max(1, theta_coarse - settings.fine_half), min(99, theta_coarse + settings.fine_half) + 1, settings.fine_step))

    fine_scores = []
    for th in fine_grid:
        fine_scores.append(iou_score(obs, jrc_valid_mask(occ) & (occ >= int(th)) & support))

    best_idx = int(np.nanargmax(fine_scores))
    theta = int(fine_grid[best_idx])
    best_iou = float(fine_scores[best_idx])
    return theta, theta_coarse, best_iou, "ok"


def filter_s1_with_jrc_iou(cls_arr: np.ndarray, occ: np.ndarray, match_mask: np.ndarray, settings: AlgorithmSettings):
    out = cls_arr.copy()
    s1_water = np.isin(out, WATER_CODES) & match_mask

    theta, theta_coarse, best_iou, note = best_jrc_threshold_iou(s1_water, occ, match_mask, settings)
    if theta is None:
        return out, theta, theta_coarse, best_iou, note

    support = match_mask & jrc_valid_mask(occ) & (occ >= settings.min_occ_support)
    jrc_extent = jrc_valid_mask(occ) & (occ >= theta) & support
    keep_mask = binary_dilate(jrc_extent, radius_px=settings.s1_keep_dilate_px) & match_mask
    removed = s1_water & (~keep_mask)
    out[removed] = LAND_VALUE
    return out, theta, theta_coarse, best_iou, "ok"
