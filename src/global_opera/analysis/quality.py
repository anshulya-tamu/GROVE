"""Scene quality: calibrated U90 and the Q0-Q4 classes.

U90 is the predicted 90th percentile of a corrected scene's *excess* relative area error: its
error against in-situ area minus the median error of that reservoir's clear raw scenes. The
reservoir's systematic offset (area definitions, mixed pixels) is therefore not counted as
correction uncertainty; it is reported separately as clear-scene bias.

The model is a gradient-boosted quantile regression (q = 0.9) whose predictions can only rise
with each diagnostic (more cloud or a worse shoreline match never lowers U90). It is fitted on
reservoirs with published in-situ area; every reported accuracy number uses out-of-fold
predictions (reservoir-blocked cross-validation), and the global product uses a model fitted on
all calibration reservoirs.

Classes (scenes are classified from their own diagnostics only, so the rule applies globally):

    Q0  raw cloud <= q0_raw_cloud_max                                     direct observation
    Q1  corrected, valid shoreline threshold, residual unresolved <= q1_residual_cloud_max,
        U90 <= q1_u90_max                                                 usable corrected
    Q2  corrected but U90 or residual unresolved above the limits          diagnostic only
    Q3  temporal fill only (no valid shoreline threshold)                  diagnostic only
    Q4  no usable area (processing error, no data)                         excluded
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class QualitySettings:
    q0_raw_cloud_max: float = 10.0
    q1_residual_cloud_max: float = 10.0
    q1_u90_max: float = 10.0
    quantile: float = 0.9
    features: list[str] = field(default_factory=lambda: ["cloud_raw_pct", "cloud_corr_pct", "match_metric_value"])
    min_clear_pairs: int = 5
    n_folds: int = 5
    random_state: int = 42


def settings_for(model, base: QualitySettings | None = None) -> QualitySettings:
    """QualitySettings whose predictors are the ones the fitted model was trained on."""
    from dataclasses import replace

    base = base or QualitySettings()
    names = getattr(model, "feature_names_in_", None)
    return replace(base, features=list(names)) if names is not None else base


def scene_features(scenes: pd.DataFrame, settings: QualitySettings) -> pd.DataFrame:
    x = scenes[settings.features].apply(pd.to_numeric, errors="coerce")
    return x.fillna(x.max())  # a missing diagnostic counts as the worst observed value


def excess_error_targets(pairs: pd.DataFrame, settings: QualitySettings) -> pd.DataFrame:
    """Calibration rows: ice-free cloudy corrected scenes with an in-situ area, and their excess |relative error|."""
    use = pairs[~pairs["frozen"] & (pairs["area_skm"] > 0)].copy()
    use["rel_err_raw"] = (use["water_raw_km2"] - use["area_skm"]) / use["area_skm"]
    use["rel_err_corr"] = (use["water_corr_km2"] - use["area_skm"]) / use["area_skm"]
    clear = use[use["cloud_raw_pct"] <= settings.q0_raw_cloud_max]
    offset = clear.groupby("slug").agg(clear_bias=("rel_err_raw", "median"), n_clear=("rel_err_raw", "size"))
    offset = offset[offset["n_clear"] >= settings.min_clear_pairs]
    rows = use[(use["cloud_raw_pct"] > settings.q0_raw_cloud_max) & use["slug"].isin(offset.index)].join(offset, on="slug")
    rows["excess_abs_err_pct"] = 100.0 * (rows["rel_err_corr"] - rows["clear_bias"]).abs()
    return rows.dropna(subset=["excess_abs_err_pct"])


def _model(settings: QualitySettings):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        loss="quantile", quantile=settings.quantile, monotonic_cst=[1] * len(settings.features),
        max_iter=300, learning_rate=0.05, min_samples_leaf=200, random_state=settings.random_state,
    )


def fit_u90(rows: pd.DataFrame, settings: QualitySettings):
    model = _model(settings)
    model.fit(scene_features(rows, settings), rows["excess_abs_err_pct"])
    return model


def out_of_fold_u90(rows: pd.DataFrame, settings: QualitySettings) -> pd.Series:
    """U90 for each calibration row, predicted by a model that never saw that row's reservoir."""
    from sklearn.model_selection import GroupKFold

    pred = pd.Series(np.nan, index=rows.index)
    for train, test in GroupKFold(n_splits=settings.n_folds).split(rows, groups=rows["slug"]):
        model = fit_u90(rows.iloc[train], settings)
        pred.iloc[test] = model.predict(scene_features(rows.iloc[test], settings))
    return pred.clip(lower=0)


def classify(scenes: pd.DataFrame, u90: pd.Series, settings: QualitySettings) -> pd.Series:
    raw_cloud = pd.to_numeric(scenes["cloud_raw_pct"], errors="coerce")
    residual = pd.to_numeric(scenes["cloud_corr_pct"], errors="coerce")
    theta_ok = pd.to_numeric(scenes.get("theta"), errors="coerce").notna()
    jrc = scenes.get("did_jrc_fill", pd.Series(False, index=scenes.index)).astype(str).str.lower().isin(["true", "1"])
    error = scenes.get("note", pd.Series("", index=scenes.index)).fillna("").eq("scene_error")
    valid_raw = pd.to_numeric(scenes["water_raw_km2"], errors="coerce").notna() & raw_cloud.notna()
    valid_corr = pd.to_numeric(scenes["water_corr_km2"], errors="coerce").notna()

    q4 = error | ~(valid_raw | valid_corr)
    q0 = ~q4 & valid_raw & (raw_cloud <= settings.q0_raw_cloud_max)
    corrected = ~q4 & ~q0 & valid_corr & theta_ok & jrc
    q1 = corrected & (residual <= settings.q1_residual_cloud_max) & (u90 <= settings.q1_u90_max)
    q2 = corrected & ~q1
    q3 = ~q4 & ~q0 & ~corrected & valid_corr
    return pd.Series(np.select([q0, q1, q2, q3, q4], ["Q0", "Q1", "Q2", "Q3", "Q4"], default="Q4"), index=scenes.index)


def coverage_table(rows: pd.DataFrame, u90: pd.Series, bins=(10, 25, 50, 75, 95, 100.01)) -> pd.DataFrame:
    """Share of held-out excess errors at or below U90, overall and by raw-cloud bin (target: 0.90)."""
    df = pd.DataFrame({"cloud": rows["cloud_raw_pct"], "err": rows["excess_abs_err_pct"], "u90": u90})
    df["bin"] = pd.cut(df["cloud"], [0, *bins], include_lowest=True)
    out = df.groupby("bin", observed=True).apply(
        lambda g: pd.Series({"n": len(g), "coverage": (g["err"] <= g["u90"]).mean(), "median_u90": g["u90"].median()}),
        include_groups=False,
    )
    total = pd.DataFrame({"n": [len(df)], "coverage": [(df["err"] <= df["u90"]).mean()], "median_u90": [df["u90"].median()]}, index=["all"])
    return pd.concat([out, total])
