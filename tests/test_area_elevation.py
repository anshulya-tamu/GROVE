"""Area-elevation curves, storage change and the inversion, on a synthetic reservoir (no data needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from global_opera.analysis.area_elevation import (
    AECurve, AESettings, anomaly_metrics, curve_metrics, datum_offset, fit_curve, pair, storage_at_passes, storage_from_area,
)
from global_opera.analysis.cloud_contamination import casf

H = np.linspace(100.0, 110.0, 40)


def true_area(h):  # km2
    x = np.asarray(h, float) - 100.0
    return 20.0 + 3.0 * x + 0.1 * x ** 2


def true_storage(h):  # km3 above 100 m
    x = np.asarray(h, float) - 100.0
    return (20.0 * x + 1.5 * x ** 2 + 0.1 * x ** 3 / 3.0) / 1000.0


def test_quadratic_fit_integral_and_inverse() -> None:
    curve = fit_curve(H, true_area(H))
    assert (curve.c0, curve.c1, curve.c2) == pytest.approx((20.0, 3.0, 0.1), abs=1e-6)
    assert np.allclose(curve.area([100.0, 105.0, 110.0]), true_area([100.0, 105.0, 110.0]))
    assert np.allclose(curve.storage_change([103.0, 110.0]), true_storage([103.0, 110.0]))
    assert np.isnan(curve.area([99.9, 110.1])).all() and np.isnan(curve.storage_change([99.9])).all()  # no extrapolation
    assert np.allclose(curve.elevation_from_area(true_area([101.0, 108.5])), [101.0, 108.5])
    assert np.isnan(curve.elevation_from_area([true_area(100.0) - 1.0, true_area(110.0) + 1.0])).all()


def test_fit_needs_enough_points_and_elevation_range() -> None:
    assert fit_curve(H[:5], true_area(H[:5])) is None
    flat = 100.0 + np.linspace(0, 0.2, 40)
    assert fit_curve(flat, true_area(flat)) is None
    assert fit_curve(flat, true_area(flat), AESettings(min_span_m=0.1)) is not None


def test_inverse_uses_only_the_increasing_part() -> None:
    curve = AECurve(c0=30.0, c1=4.0, c2=-0.5, h_min=100.0, h_max=110.0, n=20)  # area peaks 4 m above h_min
    assert curve.increasing_range() == pytest.approx((100.0, 104.0))
    assert curve.elevation_from_area([curve.area(102.0)])[0] == pytest.approx(102.0)
    assert np.isnan(curve.elevation_from_area([curve.area(102.0)], min_span_m=5.0)).all()
    decreasing = AECurve(c0=30.0, c1=-1.0, c2=0.0, h_min=100.0, h_max=110.0, n=20)
    assert np.isnan(decreasing.elevation_from_area([25.0])).all()


def test_pairing_and_storage_series() -> None:
    days = pd.date_range("2024-01-01", periods=40, freq="10D")
    passes = pd.DataFrame({"datetime": days, "swot_date": days, "elevation_m": H, "elevation_u_m": [0.05] * 39 + [0.5],
                           "lakesp_area_km2": true_area(H) * 0.9, "lakesp_area_usable": True})
    opera = pd.DataFrame({"date": days + pd.Timedelta(days=1), "opera_area_km2": true_area(H), "q": "Q0", "u90": 0.0, "cloud_raw_pct": 0.0})
    pairs = pair(passes, opera, window_days=1)
    assert len(pairs) == 40 and (pairs["date_offset_days"] == 1).all()
    assert pair(passes, opera.assign(date=days + pd.Timedelta(days=3)), window_days=1).empty

    curve = fit_curve(pairs["elevation_m"], pairs["opera_area_km2"])
    at_passes = storage_at_passes(curve, passes)
    assert len(at_passes) == 39  # the pass with 0.5 m elevation uncertainty is not used
    assert np.allclose(at_passes["storage_change_km3"], true_storage(H[:39]))

    between = pd.date_range("2024-01-06", periods=30, freq="10D")
    h_between = np.interp(between.asi8, days.asi8, H)
    dense = storage_from_area(curve, between, true_area(h_between), days[0], days[-1])
    assert np.allclose(dense["storage_change_km3"], true_storage(h_between))
    assert storage_from_area(curve, [days[0] - pd.Timedelta(days=5)], [true_area(101.0)], days[0], days[-1]).empty

    insitu = pd.DataFrame({"date": days, "storage_km3": 0.4 + true_storage(H), "elevation_m": H - 0.3})
    m = anomaly_metrics(at_passes, insitu)
    assert m["n"] == 39 and m["nrmse_range_pct"] == pytest.approx(0.0, abs=1e-6) and m["r"] == pytest.approx(1.0)
    assert datum_offset(passes, insitu) == pytest.approx(0.3)
    lakesp = fit_curve(passes["elevation_m"], passes["lakesp_area_km2"])
    reference = fit_curve(insitu["elevation_m"], true_area(H))
    assert curve_metrics(curve, reference, 0.3)["nrmse_pct"] == pytest.approx(0.0, abs=1e-6)
    assert curve_metrics(lakesp, reference, 0.3)["rbias_pct"] == pytest.approx(-10.0)


def test_cloud_affected_scene_fraction() -> None:
    scenes = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5), "cloud_raw_pct": [0.0, 15.0, 25.0, 100.0, 100.0],
                           "surface_area_corr_km2": 10.0, "ice_corr_km2": [0, 0, 0, 0, 5.0], "lowess_ice_fraction_target": 0.0})
    assert casf(scenes, 20.0) == pytest.approx(0.5)  # the frozen scene is not counted
    assert casf(scenes, 10.0) == pytest.approx(0.75)
