"""Scene-level comparison of OPERA area with in-situ records.

``reservoir_pairs`` matches each HLS scene with the in-situ record of the same day (or the
nearest within ``window_days``). Areas are compared where the in-situ area is published or
derived; reservoirs with only elevation/storage are compared by correlation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .insitu import read_series

SCENE_COLUMNS = [
    "date", "product", "filename", "water_raw_km2", "water_tmp_km2", "water_corr_km2", "ice_corr_km2",
    "surface_area_corr_km2", "cloud_raw_pct", "cloud_tmp_pct", "cloud_corr_pct", "match_metric_value", "theta",
    "did_temporal_fill", "did_jrc_fill", "note", "lowess_ice_fraction_target", "ice_active",
    # shoreline-score components (algorithm.record_shoreline_diagnostics); absent in older runs
    "shoreline_chamfer_px", "shoreline_perimeter_ratio", "shoreline_score", "shoreline_n_vis_total",
]


def read_scenes(results_root: str | Path, slug: str, product: str = "dswx-hls") -> pd.DataFrame:
    path = Path(results_root) / slug / "scene_timeseries.csv"
    frame = pd.read_csv(path, usecols=lambda c: c in SCENE_COLUMNS, low_memory=False)
    frame = frame[frame["product"].eq(product)].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    return frame.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


def frozen(scenes: pd.DataFrame, ice_fraction: float = 0.02) -> pd.Series:
    """Scenes treated as frozen: corrected ice > ice_fraction of surface area, or an active ice target >= ice_fraction."""
    surface = pd.to_numeric(scenes.get("surface_area_corr_km2"), errors="coerce")
    ice = pd.to_numeric(scenes.get("ice_corr_km2"), errors="coerce").fillna(0)
    target = pd.to_numeric(scenes.get("lowess_ice_fraction_target"), errors="coerce").fillna(0)
    return ((ice > ice_fraction * surface.clip(lower=1e-9)) | (target >= ice_fraction)).fillna(False)


def reservoir_pairs(scenes: pd.DataFrame, insitu_path: str | Path, window_days: int = 0) -> pd.DataFrame:
    """Scene rows joined with the in-situ record of the same day (or nearest within window_days)."""
    insitu = read_series(insitu_path)[["date", "area_skm", "elevation_m", "storage_km3"]]
    left = scenes.sort_values("date")
    if window_days == 0:
        out = left.merge(insitu, on="date", how="inner")
    else:
        out = pd.merge_asof(left, insitu.sort_values("date"), on="date", direction="nearest",
                            tolerance=pd.Timedelta(days=window_days))
    out["frozen"] = frozen(out)
    return out


def area_metrics(pred: pd.Series, ref: pd.Series) -> dict:
    """RMSE (km2), nRMSE and relative bias (% of mean reference area), Pearson r, n."""
    ok = np.isfinite(pred) & np.isfinite(ref)
    p, r = np.asarray(pred[ok], float), np.asarray(ref[ok], float)
    if len(p) < 2 or r.mean() <= 0:
        return {"n": int(len(p)), "rmse_km2": np.nan, "nrmse_pct": np.nan, "rbias_pct": np.nan, "r": np.nan}
    rmse = float(np.sqrt(np.mean((p - r) ** 2)))
    return {
        "n": int(len(p)),
        "rmse_km2": rmse,
        "nrmse_pct": 100.0 * rmse / r.mean(),
        "rbias_pct": 100.0 * (p - r).mean() / r.mean(),
        "r": float(np.corrcoef(p, r)[0, 1]) if p.std() > 0 and r.std() > 0 else np.nan,
    }


def correlation_metrics(pred: pd.Series, ref: pd.Series) -> dict:
    """Pearson and Spearman correlation (for elevation- or storage-only references)."""
    ok = np.isfinite(pred) & np.isfinite(ref)
    p, r = pd.Series(np.asarray(pred[ok], float)), pd.Series(np.asarray(ref[ok], float))
    if len(p) < 3 or p.std() == 0 or r.std() == 0:
        return {"n": int(len(p)), "pearson_r": np.nan, "spearman_r": np.nan}
    return {"n": int(len(p)), "pearson_r": float(p.corr(r)), "spearman_r": float(p.corr(r, method="spearman"))}


def _pairs_task(task: tuple) -> pd.DataFrame | None:
    slug, results_root, insitu_path, area_type, window_days = task
    try:
        scenes = read_scenes(results_root, slug)
        pairs = reservoir_pairs(scenes, insitu_path, window_days)
    except Exception:  # noqa: BLE001 - a reservoir without a scene table is skipped, not fatal
        return None
    if pairs.empty:
        return None
    pairs.insert(0, "slug", slug)
    pairs.insert(1, "area_type", area_type)
    return pairs


def build_pairs(results_root: str | Path, index: pd.DataFrame, slug_by_gid: dict[int, str],
                window_days: int = 0, workers: int = 12) -> pd.DataFrame:
    """All scene x in-situ pairs for the reservoirs in ``index`` (from insitu.collated_index)."""
    from concurrent.futures import ProcessPoolExecutor

    tasks = [(slug_by_gid[g], str(results_root), p, t, window_days)
             for g, p, t in zip(index["GRAND_ID"], index["path"], index["area_type"]) if g in slug_by_gid]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        frames = [f for f in ex.map(_pairs_task, tasks, chunksize=8) if f is not None]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


SUBSETS = {
    "clear (raw cloud <= 10%)": lambda p: p["cloud_raw_pct"] <= 10,
    "cloudy (raw cloud > 10%)": lambda p: p["cloud_raw_pct"] > 10,
    "all scenes": lambda p: p["cloud_raw_pct"].notna(),
}


def reservoir_area_table(pairs: pd.DataFrame, min_pairs: int = 10) -> pd.DataFrame:
    """Per reservoir and subset: metrics of raw and corrected area against in-situ area (ice-free scenes)."""
    rows = []
    use = pairs[~pairs["frozen"] & pairs["area_skm"].notna() & (pairs["area_skm"] > 0)]
    for (slug, area_type), g in use.groupby(["slug", "area_type"]):
        for subset, select in SUBSETS.items():
            s = g[select(g)]
            if len(s) < min_pairs:
                continue
            for source, column in (("raw", "water_raw_km2"), ("corrected", "water_corr_km2")):
                rows.append({"slug": slug, "area_type": area_type, "subset": subset, "source": source,
                             **area_metrics(s[column], s["area_skm"])})
    return pd.DataFrame(rows)


def reservoir_correlation_table(pairs: pd.DataFrame, min_pairs: int = 10) -> pd.DataFrame:
    """Per reservoir: correlation of corrected (and clear-scene raw) area with in-situ elevation and storage."""
    rows = []
    use = pairs[~pairs["frozen"]]
    for (slug, area_type), g in use.groupby(["slug", "area_type"]):
        for reference in ("elevation_m", "storage_km3"):
            if g[reference].notna().sum() < min_pairs:
                continue
            clear = g[g["cloud_raw_pct"] <= 10]
            rows.append({"slug": slug, "area_type": area_type, "reference": reference, "source": "corrected (all scenes)",
                         **correlation_metrics(g["water_corr_km2"], g[reference])})
            rows.append({"slug": slug, "area_type": area_type, "reference": reference, "source": "raw (clear scenes)",
                         **correlation_metrics(clear["water_raw_km2"], clear[reference])})
            cloudy = g[g["cloud_raw_pct"] > 10]
            rows.append({"slug": slug, "area_type": area_type, "reference": reference, "source": "corrected (cloudy scenes)",
                         **correlation_metrics(cloudy["water_corr_km2"], cloudy[reference])})
    return pd.DataFrame(rows)


def summarize(table: pd.DataFrame, by: list[str], value_columns: list[str]) -> pd.DataFrame:
    """Median and IQR across reservoirs."""
    def iqr(s: pd.Series) -> str:
        return f"{s.quantile(.25):.1f} to {s.quantile(.75):.1f}"

    agg = {"slug": ("slug", "nunique")}
    for c in value_columns:
        agg[f"{c}_median"] = (c, "median")
        agg[f"{c}_iqr"] = (c, iqr)
    return table.groupby(by).agg(**agg).reset_index()
