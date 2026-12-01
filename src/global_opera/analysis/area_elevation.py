"""Area-elevation (A-E) curves from SWOT elevation and satellite area, and relative storage change.

For one reservoir:

1. :func:`opera_daily` keeps the ice-free OPERA DSWx-HLS scenes of the accepted quality classes,
   one per date (the scene with the lowest cloud contamination).
2. :func:`swot_passes` reads the screened SWOT LakeSP passes (water-surface elevation, LakeSP area).
3. :func:`pair` gives each pass the nearest OPERA date within ``window_days``.
4. :func:`fit_curve` fits a quadratic A(h) to an area source against SWOT elevation.
5. :meth:`AECurve.storage_change` integrates the curve from the lowest sampled elevation,
   dV(h) = integral of A dz from h_min to h, which is the relative storage change at a SWOT pass.
6. :meth:`AECurve.elevation_from_area` inverts the curve over its increasing portion, so an area
   observed between SWOT passes gives an elevation and then a storage change (:func:`storage_from_area`).

Storage is relative to the lowest sampled elevation: without a known volume at a reference
elevation it is a change, not an absolute volume. Series are therefore compared with in situ
storage as anomalies (:func:`anomaly_metrics`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .quality import QualitySettings, classify, scene_features, settings_for
from .swot import read_lakesp, screen, usable_area
from .validation import frozen


@dataclass
class AESettings:
    window_days: int = 1  # OPERA date within +-window_days of the SWOT pass
    accepted_q: tuple[str, ...] = ("Q0", "Q1")  # the high-quality record; add "Q2" for the expanded record
    min_points: int = 10  # observations needed to fit a curve
    min_span_m: float = 0.5  # ... spanning at least this much elevation
    max_wse_u_m: float = 0.2  # passes with a larger elevation uncertainty are not used for storage
    min_invertible_span_m: float = 0.5  # the increasing part of a curve must span this much to be inverted


# ----------------------------------------------------------------------------- inputs


def opera_daily(scenes: pd.DataFrame, u90_model, accepted_q: tuple[str, ...] = ("Q0", "Q1"),
                qsettings: QualitySettings | None = None) -> pd.DataFrame:
    """Ice-free DSWx-HLS area per date for the accepted classes (lowest cloud contamination on a date)."""
    qsettings = qsettings or settings_for(u90_model)
    s = scenes[~frozen(scenes)].copy()
    columns = ["date", "opera_area_km2", "q", "u90", "cloud_raw_pct"]
    if s.empty:
        return pd.DataFrame(columns=columns)
    s["u90"] = np.clip(u90_model.predict(scene_features(s, qsettings)), 0, None)
    s["q"] = classify(s, s["u90"], qsettings)
    area = pd.to_numeric(s["water_corr_km2"], errors="coerce")
    s["opera_area_km2"] = area.where(area.notna(), pd.to_numeric(s["water_raw_km2"], errors="coerce"))
    s = s[s["q"].isin(accepted_q) & s["opera_area_km2"].notna()]
    return s.sort_values(["date", "cloud_raw_pct"]).drop_duplicates("date")[columns].reset_index(drop=True)


def swot_passes(path: str | Path, start: str, end: str) -> pd.DataFrame:
    """Accepted SWOT passes in [start, end]: elevation, its uncertainty, LakeSP area and whether that area is usable."""
    s = screen(read_lakesp(path))
    s["lakesp_area_usable"] = usable_area(s)
    s = s[s["accepted"] & (s["date"] >= pd.Timestamp(start)) & (s["date"] <= pd.Timestamp(end))]
    s = s.rename(columns={"date": "swot_date", "wse": "elevation_m", "wse_u": "elevation_u_m", "area_total": "lakesp_area_km2"})
    cols = ["datetime", "swot_date", "elevation_m", "elevation_u_m", "lakesp_area_km2", "lakesp_area_usable"]
    return s[cols].sort_values("datetime").reset_index(drop=True)


def pair(passes: pd.DataFrame, opera: pd.DataFrame, window_days: int = 1) -> pd.DataFrame:
    """Each SWOT pass with the nearest OPERA date within the window (passes without one are dropped)."""
    if passes.empty or opera.empty:
        return pd.DataFrame()
    right = opera.rename(columns={"date": "opera_date"}).sort_values("opera_date")
    out = pd.merge_asof(passes.sort_values("swot_date"), right, left_on="swot_date", right_on="opera_date",
                        direction="nearest", tolerance=pd.Timedelta(days=window_days))
    out = out.dropna(subset=["opera_area_km2"])
    out["date_offset_days"] = (out["opera_date"] - out["swot_date"]).dt.days.abs()
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------- curve


@dataclass
class AECurve:
    """A(h) = c0 + c1 x + c2 x^2 with x = h - h_min, valid for h_min <= h <= h_max (area km2, elevation m)."""

    c0: float
    c1: float
    c2: float
    h_min: float
    h_max: float
    n: int

    def area(self, h) -> np.ndarray:
        """Area at elevation h; NaN outside the sampled elevation range (no extrapolation)."""
        h = np.asarray(h, float)
        x = h - self.h_min
        a = self.c0 + self.c1 * x + self.c2 * x ** 2
        return np.where((h >= self.h_min) & (h <= self.h_max), a, np.nan)

    def storage_change(self, h) -> np.ndarray:
        """Relative storage change (km3): the integral of A from h_min to h; NaN outside the sampled range."""
        h = np.asarray(h, float)
        x = h - self.h_min
        v = (self.c0 * x + self.c1 * x ** 2 / 2.0 + self.c2 * x ** 3 / 3.0) / 1000.0  # km2 * m -> km3
        return np.where((h >= self.h_min) & (h <= self.h_max), v, np.nan)

    def increasing_range(self) -> tuple[float, float]:
        """The part of [h_min, h_max] where dA/dh > 0, as elevations (equal values when there is none)."""
        span = self.h_max - self.h_min
        lo, hi = 0.0, span
        if self.c2 == 0:
            if self.c1 <= 0:
                hi = lo
        else:
            vertex = -self.c1 / (2.0 * self.c2)  # dA/dh = c1 + 2 c2 x changes sign here
            if self.c2 > 0:
                lo = min(max(lo, vertex), span)
            else:
                hi = max(min(hi, vertex), 0.0)
        return self.h_min + lo, self.h_min + max(lo, hi)

    def elevation_from_area(self, area, min_span_m: float = 0.5) -> np.ndarray:
        """Elevation whose fitted area equals ``area``, on the increasing part of the curve.

        NaN when that part spans less than ``min_span_m`` or the area lies outside the areas fitted on it.
        """
        a = np.asarray(area, float)
        h_lo, h_hi = self.increasing_range()
        out = np.full(a.shape, np.nan)
        if h_hi - h_lo < min_span_m:
            return out
        a_lo, a_hi = float(self.area(h_lo)), float(self.area(h_hi))
        ok = np.isfinite(a) & (a >= a_lo) & (a <= a_hi)
        if self.c2 == 0:
            x = (a[ok] - self.c0) / self.c1
        else:
            disc = np.sqrt(np.clip(self.c1 ** 2 - 4.0 * self.c2 * (self.c0 - a[ok]), 0, None))
            x = (-self.c1 + disc) / (2.0 * self.c2)  # the root on the increasing branch for either sign of c2
        out[ok] = self.h_min + x
        return out


def fit_curve(elevation_m, area_km2, settings: AESettings | None = None) -> AECurve | None:
    """Least-squares quadratic A(h); None with fewer than ``min_points`` or less than ``min_span_m`` of elevation."""
    settings = settings or AESettings()
    h, a = np.asarray(elevation_m, float), np.asarray(area_km2, float)
    ok = np.isfinite(h) & np.isfinite(a)
    h, a = h[ok], a[ok]
    if len(h) < settings.min_points or (h.max() - h.min()) < settings.min_span_m:
        return None
    c2, c1, c0 = np.polyfit(h - h.min(), a, 2)
    return AECurve(float(c0), float(c1), float(c2), float(h.min()), float(h.max()), int(len(h)))


# ----------------------------------------------------------------------------- storage change


def storage_at_passes(curve: AECurve, passes: pd.DataFrame, settings: AESettings | None = None) -> pd.DataFrame:
    """Relative storage change at SWOT passes: one pass per date, elevation uncertainty at most ``max_wse_u_m``."""
    settings = settings or AESettings()
    p = passes[passes["elevation_u_m"] <= settings.max_wse_u_m].sort_values(["swot_date", "elevation_u_m"])
    p = p.drop_duplicates("swot_date")
    out = pd.DataFrame({"date": p["swot_date"].to_numpy(), "elevation_m": p["elevation_m"].to_numpy(),
                        "storage_change_km3": curve.storage_change(p["elevation_m"])})
    return out.dropna(subset=["storage_change_km3"]).reset_index(drop=True)


def storage_from_area(curve: AECurve, dates, area_km2, first_pass, last_pass, settings: AESettings | None = None) -> pd.DataFrame:
    """Relative storage change from area alone: area -> elevation (inverse curve) -> storage change.

    Only dates between the first and last accepted SWOT passes, and only areas inside the fitted range.
    """
    settings = settings or AESettings()
    dates = pd.to_datetime(pd.Series(dates).to_numpy())
    h = curve.elevation_from_area(area_km2, settings.min_invertible_span_m)
    out = pd.DataFrame({"date": dates, "area_km2": np.asarray(area_km2, float), "elevation_m": h,
                        "storage_change_km3": curve.storage_change(h)})
    inside = (out["date"] >= pd.Timestamp(first_pass)) & (out["date"] <= pd.Timestamp(last_pass))
    return out[inside].dropna(subset=["storage_change_km3"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- comparison with in situ records


def datum_offset(passes: pd.DataFrame, insitu: pd.DataFrame, min_matches: int = 10, max_spread_m: float = 0.15) -> float:
    """Median of same-day (SWOT elevation - gauge elevation): the shift between the two vertical datums.

    NaN with fewer than ``min_matches`` same-day pairs or a robust spread (1.4826 x MAD) above ``max_spread_m``.
    """
    m = passes.merge(insitu[["date", "elevation_m"]].rename(columns={"date": "swot_date", "elevation_m": "gauge_m"}), on="swot_date")
    d = (m["elevation_m"] - m["gauge_m"]).dropna()
    if len(d) < min_matches:
        return float("nan")
    offset = float(d.median())
    spread = 1.4826 * float((d - offset).abs().median())
    return offset if spread <= max_spread_m else float("nan")


def curve_metrics(curve: AECurve, reference: AECurve, offset_m: float = 0.0, grid_points: int = 100) -> dict:
    """nRMSE and relative bias (% of the mean reference area) of a fitted curve against a reference curve.

    ``reference`` is in gauge elevations; ``offset_m`` (SWOT minus gauge) moves it to SWOT elevations.
    Compared where both curves were sampled.
    """
    lo, hi = max(curve.h_min, reference.h_min + offset_m), min(curve.h_max, reference.h_max + offset_m)
    if not np.isfinite(offset_m) or hi <= lo:
        return {"nrmse_pct": np.nan, "rbias_pct": np.nan, "h_from_m": np.nan, "h_to_m": np.nan}
    h = np.linspace(lo, hi, grid_points)
    fit, ref = curve.area(h), reference.area(h - offset_m)
    return {"nrmse_pct": 100.0 * float(np.sqrt(np.mean((fit - ref) ** 2))) / float(ref.mean()),
            "rbias_pct": 100.0 * float(np.mean(fit - ref)) / float(ref.mean()), "h_from_m": float(lo), "h_to_m": float(hi)}


def anomaly_metrics(estimate: pd.DataFrame, insitu: pd.DataFrame, min_dates: int = 5) -> dict:
    """Storage-change anomalies against in situ storage on common dates.

    Both series are referenced to their mean over the common dates; nRMSE is in percent of the
    in situ storage range over those dates.
    """
    ref = insitu[["date", "storage_km3"]].dropna()
    m = estimate[["date", "storage_change_km3"]].merge(ref, on="date")
    if len(m) < min_dates:
        return {"n": int(len(m)), "nrmse_range_pct": np.nan, "r": np.nan}
    est = m["storage_change_km3"] - m["storage_change_km3"].mean()
    obs = m["storage_km3"] - m["storage_km3"].mean()
    span = float(obs.max() - obs.min())
    rmse = float(np.sqrt(np.mean((est - obs) ** 2)))
    return {"n": int(len(m)), "nrmse_range_pct": 100.0 * rmse / span if span > 0 else np.nan,
            "r": float(np.corrcoef(est, obs)[0, 1]) if est.std() > 0 and obs.std() > 0 else np.nan}
