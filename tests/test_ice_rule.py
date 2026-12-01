"""Ice-active reservoirs: winter months by hemisphere and the OPERA winter ice evidence (no data needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from global_opera.ice_correction import opera_winter_ice_p90, winter_months


def test_winter_months_by_hemisphere() -> None:
    assert winter_months(45.0) == [12, 1, 2, 3]
    assert winter_months(-30.0) == [6, 7, 8, 9]


def test_opera_winter_p90_uses_low_cloud_winter_scenes_only() -> None:
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-05", "2024-01-20", "2024-02-10", "2024-07-01", "2024-01-25"]),
            "n_ice_px": [80, 90, 0, 0, 100],
            "n_ice_water_px": [20, 10, 100, 100, 0],
            "cloud_fraction_of_support": [0.1, 0.2, 0.0, 0.0, 0.9],  # last scene too cloudy
        }
    )
    assert opera_winter_ice_p90(raw, 45.0) == pytest.approx(np.quantile([0.8, 0.9, 0.0], 0.9))
    assert np.isnan(opera_winter_ice_p90(raw.iloc[3:4], 45.0))  # summer only -> no evidence
