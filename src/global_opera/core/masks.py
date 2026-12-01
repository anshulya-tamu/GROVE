"""Class-code masks, JRC occurrence masks, and per-scene area/cloud metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..constants import CLOUD_SHADOW_VALUE, ICE_CODES, LAND_CODES, LAND_VALUE, NODATA_VALUE, OPEN_WATER_VALUE, PARTIAL_WATER_VALUE, UNKNOWN_CODES, WATER_CODES

if TYPE_CHECKING:
    from ..shoreline_timeseries import AlgorithmSettings


def jrc_valid_mask(occ: np.ndarray) -> np.ndarray:
    occ = np.asarray(occ)
    return np.isfinite(occ) & (occ >= 0) & (occ <= 100)


def jrc_water_mask(occ: np.ndarray) -> np.ndarray:
    return jrc_valid_mask(occ) & (np.asarray(occ) > 0)


def decode_masks(cls_arr: np.ndarray, work_mask: np.ndarray):
    open_water = (cls_arr == OPEN_WATER_VALUE) & work_mask
    partial_water = (cls_arr == PARTIAL_WATER_VALUE) & work_mask
    water_any = np.isin(cls_arr, WATER_CODES) & work_mask
    ice = np.isin(cls_arr, ICE_CODES) & work_mask
    unknown = np.isin(cls_arr, UNKNOWN_CODES) & work_mask
    land = np.isin(cls_arr, LAND_CODES) & work_mask
    clear = (water_any | land) & work_mask
    return open_water, partial_water, water_any, ice, land, unknown, clear


def cloud_pct(cls_arr: np.ndarray, area_mask: np.ndarray, settings: AlgorithmSettings | None = None) -> float:
    _, _, water_any, _, _, unknown, _ = decode_masks(cls_arr, area_mask)
    mode = str(settings.cloud_pct_mode if settings is not None else "support").strip().lower()
    if mode in {"water_cloud", "cloud_water", "notebook"}:
        denom = int((unknown | water_any).sum())
    elif mode in {"support", "area", "mask"}:
        denom = int(area_mask.sum())
    else:
        raise ValueError(f"Unknown cloud_pct_mode: {mode}")
    return 100.0 * unknown.sum() / denom if denom > 0 else float("nan")


def ice_area_km2(cls_arr: np.ndarray, area_mask: np.ndarray, px_area_m2: float) -> float:
    ice_area = int((np.isin(cls_arr, ICE_CODES) & area_mask).sum())
    return px_area_m2 * ice_area / 1e6


def ice_to_unknown(cls_arr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    out = cls_arr.copy()
    ice = np.isin(out, ICE_CODES)
    if mask is not None:
        ice &= mask
    out[ice] = CLOUD_SHADOW_VALUE
    return out


_PROTECT_CACHE: dict[tuple, np.ndarray] = {}


def jrc_zero_protected(occ: np.ndarray, buffer_px: int) -> np.ndarray:
    """Pixels within buffer_px of historical water (JRC > 0); cached per occurrence array."""
    key = (id(occ), occ.shape, int(buffer_px))
    if key not in _PROTECT_CACHE:
        if len(_PROTECT_CACHE) > 64:
            _PROTECT_CACHE.clear()
        from .morphology import binary_dilate

        _PROTECT_CACHE[key] = binary_dilate(jrc_water_mask(occ), int(buffer_px))
    return _PROTECT_CACHE[key]


def apply_occ_zero_as_land(
    cls_arr: np.ndarray,
    occ: np.ndarray,
    work_mask: np.ndarray,
    settings: AlgorithmSettings,
) -> np.ndarray:
    out = cls_arr.copy()
    if settings.force_jrc_zero_land:
        force = (occ <= 0) & work_mask
        buffer_px = int(getattr(settings, "jrc_zero_land_buffer_px", 0) or 0)
        if buffer_px > 0:
            force &= ~jrc_zero_protected(occ, buffer_px)
        out[force] = LAND_VALUE
    return out


def cloud_stats_mask(area_mask: np.ndarray, occ: np.ndarray, settings: AlgorithmSettings) -> np.ndarray:
    mode = str(settings.cloud_pct_mode).strip().lower()
    if mode in {"water_cloud", "cloud_water", "notebook"}:
        return area_mask & jrc_valid_mask(occ)
    if settings.cloud_occ_support_only:
        return area_mask & jrc_water_mask(occ)
    return area_mask


def valid_raster_support_mask(cls_arr: np.ndarray) -> np.ndarray:
    return cls_arr != NODATA_VALUE


def area_km2(cls_arr: np.ndarray, area_mask: np.ndarray, px_area_m2: float, partial_weight: float) -> float:
    open_area = int(((cls_arr == OPEN_WATER_VALUE) & area_mask).sum())
    partial_area = int(((cls_arr == PARTIAL_WATER_VALUE) & area_mask).sum())
    return px_area_m2 * (open_area + partial_weight * partial_area) / 1e6
