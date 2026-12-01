"""Land-rescue modes and the JRC = 0 buffer on tiny synthetic scenes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from global_opera.constants import CLOUD_SHADOW_VALUE, LAND_VALUE, OPEN_WATER_VALUE
from global_opera.core.masks import apply_occ_zero_as_land
from global_opera.scene_steps import land_rescue_allowed
from global_opera.shoreline_timeseries import AlgorithmSettings

L, W, C = LAND_VALUE, OPEN_WATER_VALUE, CLOUD_SHADOW_VALUE


def test_land_rescue_modes() -> None:
    cls = np.array([[W, L, L, L, L], [W, L, L, L, C]], dtype=np.uint8)
    occ = np.array([[90, 50, 5, 50, 50], [90, 50, 50, 50, 50]], dtype=np.uint8)
    mask = np.ones(cls.shape, dtype=bool)
    base = AlgorithmSettings(land_rescue_dilate_px=1, land_rescue_min_occ=20)
    assert land_rescue_allowed(cls, occ, mask, replace(base, land_rescue_mode="all")) is None
    assert not land_rescue_allowed(cls, occ, mask, replace(base, land_rescue_mode="off")).any()
    allowed = land_rescue_allowed(cls, occ, mask, replace(base, land_rescue_mode="constrained"))
    # land next to water (col 1) or cloud (col 3-4) with occurrence >= 20; col 2 is far from both or occ 5
    assert allowed.tolist() == [[True, True, False, True, True], [True, True, False, True, True]]


def test_jrc_zero_buffer_keeps_water_next_to_historical_water() -> None:
    occ = np.array([[50, 0, 0, 0, 0]], dtype=np.uint8)
    cls = np.array([[W, W, W, W, W]], dtype=np.uint8)
    mask = np.ones(cls.shape, dtype=bool)
    forced_all = apply_occ_zero_as_land(cls, occ, mask, AlgorithmSettings(jrc_zero_land_buffer_px=0))
    buffered = apply_occ_zero_as_land(cls, occ, mask, AlgorithmSettings(jrc_zero_land_buffer_px=2))
    assert forced_all.tolist() == [[W, L, L, L, L]]
    assert buffered.tolist() == [[W, W, W, L, L]]
