"""Per-scene OPERA area uncertainty (A +- dA) for clear, accepted-corrected and uncertain-corrected scenes.

Target: a scene's *precision* error, |relative area error - the reservoir's clear-scene bias| (percent), for Q0, Q1
and Q2 scenes with a same-day in situ area. The reservoir's constant offset (area definitions, mixed pixels, polygon)
is excluded because storage change is computed from anomalies, where a constant offset cancels.

Two gradient-boosted quantile regressions (q = 0.683 and q = 0.90; predictions rise monotonically with raw cloud,
residual unresolved cloud and the shoreline chamfer distance) give

    sigma_pct  ~ 1-sigma relative error (68.3% of |errors| below it, the normal-equivalent standard deviation)
    d90_pct    90% bound on the relative error

so dA = A * sigma_pct / 100. Fitted on published-area reservoirs; coverage is reported out of fold (reservoir-blocked
cross-validation) and on derived-area reservoirs as an independent test.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

QUANTILES = {"sigma_pct": 0.683, "d90_pct": 0.90}
CLASSES = ("Q0", "Q1", "Q2")


@dataclass
class AreaUncertaintySettings:
    features: list[str] = field(default_factory=lambda: ["cloud_raw_pct", "cloud_corr_pct", "shoreline_chamfer_px"])
    q0_raw_cloud_max: float = 10.0
    min_clear_pairs: int = 5
    n_folds: int = 5
    random_state: int = 42


def opera_area(scenes: pd.DataFrame) -> pd.Series:
    """The area used downstream: corrected water area, raw where no corrected value exists."""
    a = pd.to_numeric(scenes["water_corr_km2"], errors="coerce")
    return a.where(a.notna(), pd.to_numeric(scenes["water_raw_km2"], errors="coerce"))


def features(scenes: pd.DataFrame, settings: AreaUncertaintySettings) -> pd.DataFrame:
    x = scenes[settings.features].apply(pd.to_numeric, errors="coerce")
    return x.fillna(x.max())  # a missing diagnostic counts as the worst observed value


def precision_targets(pairs: pd.DataFrame, u90_model, settings: AreaUncertaintySettings) -> pd.DataFrame:
    """Ice-free Q0/Q1/Q2 HLS scenes with in situ area, their class and precision error (%)."""
    from .quality import classify, scene_features, settings_for

    use = pairs[(pairs["product"] == "dswx-hls") & ~pairs["frozen"] & (pairs["area_skm"] > 0)].copy()
    qs = settings_for(u90_model)
    use["u90"] = np.clip(u90_model.predict(scene_features(use, qs)), 0, None)
    use["q"] = classify(use, use["u90"], qs)
    use = use[use["q"].isin(CLASSES)].copy()
    use["opera_area_km2"] = opera_area(use)
    use["rel_err"] = (use["opera_area_km2"] - use["area_skm"]) / use["area_skm"]
    clear = use[use["q"] == "Q0"].groupby("slug")["rel_err"].agg(["median", "size"])
    clear = clear[clear["size"] >= settings.min_clear_pairs]["median"].rename("clear_bias")
    use = use.join(clear, on="slug", how="inner")
    use["precision_err_pct"] = 100.0 * (use["rel_err"] - use["clear_bias"]).abs()
    return use.dropna(subset=["precision_err_pct"])


def _model(q: float, n_features: int, seed: int):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(loss="quantile", quantile=q, monotonic_cst=[1] * n_features, max_iter=300,
                                         learning_rate=0.05, min_samples_leaf=200, random_state=seed)


def fit(rows: pd.DataFrame, settings: AreaUncertaintySettings) -> dict:
    x = features(rows, settings)
    return {name: _model(q, x.shape[1], settings.random_state).fit(x, rows["precision_err_pct"]) for name, q in QUANTILES.items()}


def predict(models: dict, scenes: pd.DataFrame, settings: AreaUncertaintySettings | None = None) -> pd.DataFrame:
    settings = settings or AreaUncertaintySettings(features=list(models["sigma_pct"].feature_names_in_))
    x = features(scenes, settings)
    return pd.DataFrame({name: np.clip(m.predict(x), 0.1, None) for name, m in models.items()}, index=scenes.index)


def out_of_fold(rows: pd.DataFrame, settings: AreaUncertaintySettings) -> pd.DataFrame:
    from sklearn.model_selection import GroupKFold

    pred = pd.DataFrame(np.nan, index=rows.index, columns=list(QUANTILES))
    for train, test in GroupKFold(n_splits=settings.n_folds).split(rows, groups=rows["slug"]):
        pred.iloc[test] = predict(fit(rows.iloc[train], settings), rows.iloc[test], settings).to_numpy()
    return pred


def coverage(rows: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Share of precision errors within sigma (target 0.683) and d90 (target 0.90), by class and overall."""
    d = rows[["q", "precision_err_pct"]].join(pred)
    d["in_sigma"] = d["precision_err_pct"] <= d["sigma_pct"]
    d["in_d90"] = d["precision_err_pct"] <= d["d90_pct"]
    out = d.groupby("q").agg(scenes=("in_sigma", "size"), coverage_sigma=("in_sigma", "mean"), coverage_d90=("in_d90", "mean"),
                             median_sigma_pct=("sigma_pct", "median"), median_d90_pct=("d90_pct", "median"),
                             median_precision_err_pct=("precision_err_pct", "median"))
    out.loc["all"] = [len(d), d["in_sigma"].mean(), d["in_d90"].mean(), d["sigma_pct"].median(), d["d90_pct"].median(),
                      d["precision_err_pct"].median()]
    return out
