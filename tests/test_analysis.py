"""Analysis building blocks on small synthetic inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from global_opera.analysis.insitu import DERIVED, NO_AREA, PUBLISHED, area_type_from_datum
from global_opera.analysis.observability import interval_stats
from global_opera.analysis.quality import QualitySettings, classify, coverage_table
from global_opera.analysis.validation import area_metrics, correlation_metrics


def test_area_type_from_datum() -> None:
    assert area_type_from_datum("AHD; area_skm derived from dS/dE", True) == DERIVED
    assert area_type_from_datum("NOT APPLICABLE: storage only", False) == NO_AREA
    assert area_type_from_datum("NAVD88 +0.26", True) == PUBLISHED
    assert area_type_from_datum("UNKNOWN", False) == NO_AREA


def test_area_metrics() -> None:
    m = area_metrics(pd.Series([9.0, 11.0, 10.0, 10.0]), pd.Series([10.0, 10.0, 10.0, 12.0]))
    assert m["n"] == 4
    assert m["rmse_km2"] == pytest.approx(np.sqrt((1 + 1 + 0 + 4) / 4))
    assert m["nrmse_pct"] == pytest.approx(100 * m["rmse_km2"] / 10.5)
    assert m["rbias_pct"] == pytest.approx(100 * -0.5 / 10.5)  # mean(pred - ref) = -0.5
    assert correlation_metrics(pd.Series([1.0, 2, 3, 4]), pd.Series([2.0, 4, 6, 9]))["spearman_r"] == pytest.approx(1.0)


def test_interval_stats_counts_dates_once() -> None:
    s = interval_stats(pd.Series(pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-05", "2024-01-15"])))
    assert s == {"n_dates": 3, "mean_interval_days": 7.0, "max_gap_days": 10.0}


def test_classify_q_classes() -> None:
    scenes = pd.DataFrame(
        {
            "cloud_raw_pct": [5, 40, 40, 40, 40],
            "cloud_corr_pct": [5, 2, 2, 30, 50],
            "theta": [np.nan, 60, 60, 60, np.nan],
            "did_jrc_fill": [False, True, True, True, False],
            "water_raw_km2": [10, 4, 4, 4, 4],
            "water_corr_km2": [10, 9, 9, 9, 6],
            "note": ["ok", "ok", "ok", "ok", "no_visible_shoreline"],
        }
    )
    u90 = pd.Series([0.0, 5.0, 20.0, 5.0, 5.0])
    assert classify(scenes, u90, QualitySettings()).tolist() == ["Q0", "Q1", "Q2", "Q2", "Q3"]


def test_coverage_table() -> None:
    rows = pd.DataFrame({"cloud_raw_pct": [20, 30, 60, 99], "excess_abs_err_pct": [1, 5, 2, 50]})
    table = coverage_table(rows, pd.Series([2, 4, 3, 60]))
    assert table.loc["all", "coverage"] == pytest.approx(0.75)
