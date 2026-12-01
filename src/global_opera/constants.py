"""Shared constants for OPERA DSWx processing."""

from __future__ import annotations

DEFAULT_PIXEL_AREA_M2 = 900.0

# OPERA DSWx class values (B01_WTR and derived clip/pad/agg/corrected rasters).
LAND_VALUE = 0
OPEN_WATER_VALUE = 1
PARTIAL_WATER_VALUE = 2
SNOW_ICE_VALUE = 252
CLOUD_SHADOW_VALUE = 253
OCEAN_MASK_VALUE = 254
NODATA_VALUE = 255

# Class values as sets (kept for modules that combine them with set operations).
OPEN_WATER_CODES = {OPEN_WATER_VALUE}
PARTIAL_WATER_CODES = {PARTIAL_WATER_VALUE}
SNOW_ICE_CODES = {SNOW_ICE_VALUE}
CLOUD_CODES = {CLOUD_SHADOW_VALUE}
OCEAN_MASKED_CODES = {OCEAN_MASK_VALUE}
NODATA_CODES = {NODATA_VALUE}

# Category groups as sorted lists, ready for np.isin.
WATER_CODES = sorted(OPEN_WATER_CODES | PARTIAL_WATER_CODES)  # [1, 2]
ICE_CODES = sorted(SNOW_ICE_CODES)  # [252]
UNKNOWN_CODES = sorted(CLOUD_CODES | NODATA_CODES)  # [253, 255]
LAND_CODES = sorted({LAND_VALUE} | OCEAN_MASKED_CODES)  # [0, 254]
