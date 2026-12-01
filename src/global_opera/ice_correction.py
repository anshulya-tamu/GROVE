"""Ice-aware temporal correction helpers for daily OPERA DSWx rasters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
import re

import numpy as np
import pandas as pd
from scipy import ndimage

from .config import get_cfg, settings_from_cfg
from .constants import ICE_CODES, SNOW_ICE_VALUE, UNKNOWN_CODES, WATER_CODES
from .core.masks import jrc_valid_mask, jrc_water_mask  # noqa: F401  (re-exported)


ERA5_FILE_RE = re.compile(r"era5_temp_(\d+)_(\d+)")
ERA5_USECOLS = [
    "GRAND_ID",
    "reservoir_gid",
    "slug",
    "res_name",
    "sample_lat",
    "sample_lon",
    "date",
    "image_id",
    "lake_ice_depth_m",
    "lake_ice_depth_max_m",
    "lake_ice_depth_min_m",
    "t2m_c",
    "t2m_max_c",
    "t2m_min_c",
]


@dataclass
class IceSettings:
    enabled: bool = False
    mode: str = "auto"
    era5_root: str | None = None
    candidate_slugs: tuple[str, ...] = ()
    candidate_slugs_file: str | None = None
    candidate_slugs_file_is_exclusive: bool = False
    auto_era5_proxy_threshold: float = 0.03
    auto_raw_ice_fraction_threshold: float = 0.02
    auto_use_raw_screen: bool = False
    # Daily-run check on candidates: require OPERA's own winter ice evidence (0 = off).
    # 90th percentile of ice / (ice + water) over winter scenes with cloud <= opera_winter_max_cloud.
    opera_winter_ice_p90_min: float = 0.0
    opera_winter_max_cloud: float = 0.30
    treat_inactive_ice_as_unknown: bool = False
    winter_proxy_threshold: float = 0.03
    winter_buffer_days: int = 14
    qc_cloud_threshold: float = 0.10
    clear_cloud_threshold: float = 0.50
    lowess_frac: float = 0.22
    lowess_min_neighbors: int = 8
    qc_weight: float = 8.0
    clear_weight: float = 2.0
    qc_uses_cloud_upper: bool = True
    post_smooth_days: int = 11
    ice_suspect_threshold: float = 0.05
    ice_suspect_buffer_days: int = 21
    ice_suspect_taper_days: int = 14
    clamp_outside_ice_suspect: bool = True
    full_cloud_threshold: float = 0.99
    budget_window_days: int = 7
    min_direct_ice_obs: int = 1
    cloud_persistence_weight: float = 3.0
    temporal_ice_weight: float = 2.0
    current_ice_weight: float = 0.75
    shoreline_weight: float = 0.25
    temporal_water_penalty: float = 3.0
    current_ice_distance_scale_px: float = 8.0
    shoreline_distance_scale_px: float = 12.0
    min_target_for_ice_phase: float = 0.02
    phase_window_days: int = 21
    slope_eps_per_day: float = 0.002
    output_ice_value: int = SNOW_ICE_VALUE

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> "IceSettings":
        base_dir = Path(get_cfg(cfg, "paths.base_dir", "."))
        primary_era5_root = base_dir / "data/era5_reservoir_temperature"
        fallback_era5_root = base_dir / "data/era5_temperature_exports/era5_reservoir_temperature"
        configured_era5_root = get_cfg(cfg, "ice.era5_root", None)
        default_era5_root = Path(configured_era5_root) if configured_era5_root else primary_era5_root
        if not default_era5_root.exists() and fallback_era5_root.exists():
            default_era5_root = fallback_era5_root

        return settings_from_cfg(
            cls,
            cfg,
            "ice",
            special={
                "enabled": bool(get_cfg(cfg, "ice.enabled", get_cfg(cfg, "algorithm.enable_ice_correction", False))),
                "mode": str(get_cfg(cfg, "ice.mode", cls.mode)).lower(),
                "era5_root": str(default_era5_root),
                "candidate_slugs": tuple(str(s) for s in (get_cfg(cfg, "ice.candidate_slugs", ()) or ())),
                "candidate_slugs_file_is_exclusive": bool(
                    get_cfg(
                        cfg,
                        "ice.candidate_slugs_file_is_exclusive",
                        get_cfg(cfg, "ice.only_candidate_slugs_file", False),
                    )
                ),
            },
        )


@dataclass
class IceContext:
    slug: str
    enabled: bool
    active: bool
    reason: str
    df_ice: pd.DataFrame
    raw_metrics: pd.DataFrame
    lowess_curve: pd.DataFrame


def inactive_ice_context(slug: str, enabled: bool, reason: str, df_ice: pd.DataFrame | None = None) -> IceContext:
    return IceContext(
        slug=slug,
        enabled=enabled,
        active=False,
        reason=reason,
        df_ice=pd.DataFrame() if df_ice is None else df_ice,
        raw_metrics=pd.DataFrame(),
        lowess_curve=pd.DataFrame(),
    )


def reservoir_gid_from_slug(slug: str) -> int:
    return int(str(slug).split("_", 1)[0])


def ice_year_from_date(values: pd.Series | pd.DatetimeIndex, start_month: int = 9) -> pd.Series:
    dates = pd.Series(pd.to_datetime(values))
    return dates.dt.year + (dates.dt.month >= int(start_month)).astype(int)


def read_candidate_slugs(settings: IceSettings) -> set[str]:
    candidates = set(settings.candidate_slugs)
    if settings.candidate_slugs_file:
        path = Path(settings.candidate_slugs_file)
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                value = line.strip()
                if value and not value.startswith("#"):
                    candidates.add(value)
    return candidates


def list_era5_files(era5_root: str | Path | None) -> list[Path]:
    if era5_root is None:
        return []
    root = Path(era5_root)
    files = list(root.glob("era5_temp_*.parquet")) + list(root.glob("era5_temp_*.csv"))
    return sorted(files, key=lambda p: (0 if p.suffix.lower() == ".parquet" else 1, "(" in p.stem, p.name))


def parse_era5_file_range(path: str | Path) -> tuple[int, int] | None:
    match = ERA5_FILE_RE.search(Path(path).stem)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


ERA5_INDEX_NAME = "era5_id_index.json"
ERA5_INDEX_VERSION = 2
_ERA5_INDEX_MEMO: dict[str, dict[int, list[str]]] = {}


def era5_id_index(era5_root: str | Path) -> dict[int, list[str]]:
    """Reservoir ID -> ERA5 file names (one per export period), cached as <root>/era5_id_index.json.

    The chunk numbers in era5_temp_SSSSS_EEEEE are row positions in the export
    table, not IDs, so the ID -> file mapping has to be read from the files. A later
    export period is written as era5_temp_SSSSS_EEEEE__<start>_<end> next to the
    original, so one reservoir can appear in several files. The cache is rebuilt
    whenever a file's name, size or modification time changes.
    """
    import json
    import os

    root = Path(era5_root)
    files = list_era5_files(root)
    fingerprint = [[p.name, p.stat().st_size, int(p.stat().st_mtime)] for p in files]
    key = json.dumps([str(root.resolve()), fingerprint])
    if key in _ERA5_INDEX_MEMO:
        return _ERA5_INDEX_MEMO[key]
    cache = root / ERA5_INDEX_NAME
    if cache.exists():
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if data.get("version") == ERA5_INDEX_VERSION and data.get("files") == fingerprint:
                index = {int(k): list(v) for k, v in data["index"].items()}
                _ERA5_INDEX_MEMO[key] = index
                return index
        except (ValueError, KeyError, TypeError):
            pass
    index: dict[int, list[str]] = {}
    for path in files:
        if path.suffix.lower() == ".parquet":
            cols = pd.read_parquet(path).columns
            id_col = "GRAND_ID" if "GRAND_ID" in cols else "reservoir_gid"
            ids = pd.read_parquet(path, columns=[id_col])[id_col]
        else:
            head = pd.read_csv(path, nrows=0).columns
            id_col = "GRAND_ID" if "GRAND_ID" in head else "reservoir_gid"
            ids = pd.read_csv(path, usecols=[id_col])[id_col]
        for gid in pd.to_numeric(ids, errors="coerce").dropna().astype(int).unique():
            index.setdefault(int(gid), []).append(path.name)
    try:
        tmp = cache.with_name(f".{cache.name}.{os.getpid()}.tmp")
        payload = {"version": ERA5_INDEX_VERSION, "files": fingerprint, "index": {str(k): v for k, v in sorted(index.items())}}
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(cache)
    except OSError:
        pass  # read-only data dir: keep the in-memory index
    _ERA5_INDEX_MEMO[key] = index
    return index


def find_era5_files_for_gid(gid: int, era5_root: str | Path | None) -> list[Path]:
    """Every ERA5 file holding this reservoir (all export periods)."""
    files = list_era5_files(era5_root)
    if era5_root is not None and files:
        names = era5_id_index(era5_root).get(int(gid))
        if names:
            return [Path(era5_root) / n for n in names]
    for idx in [int(gid) - 1, int(gid)]:
        hits = [p for p in files if (b := parse_era5_file_range(p)) is not None and b[0] <= idx <= b[1]]
        if hits:
            return hits
    raise FileNotFoundError(f"Could not infer ERA5 chunk file for reservoir GID {gid}")


def find_era5_file_for_gid(gid: int, era5_root: str | Path | None) -> Path:
    return find_era5_files_for_gid(gid, era5_root)[0]


def read_era5_chunk(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, usecols=lambda c: c in ERA5_USECOLS)
    raise ValueError(f"Unsupported ERA5 file type: {path}")


def normalize_era5_daily(df: pd.DataFrame, gid: int | None = None, source_path: str | Path | None = None) -> pd.DataFrame:
    out = df.copy()
    if "reservoir_gid" not in out.columns and "GRAND_ID" in out.columns:
        out = out.rename(columns={"GRAND_ID": "reservoir_gid"})
    missing = [c for c in ["date", "t2m_c"] if c not in out.columns]
    if missing:
        raise ValueError(f"ERA5 table is missing required columns: {missing}")
    if "reservoir_gid" in out.columns:
        out["reservoir_gid"] = pd.to_numeric(out["reservoir_gid"], errors="coerce").astype("Int64")
        if gid is not None:
            out = out[out["reservoir_gid"] == int(gid)].copy()
    elif gid is not None:
        out["reservoir_gid"] = int(gid)
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    if "t2m_min_c" not in out.columns:
        out["t2m_min_c"] = out["t2m_c"]
    if "t2m_max_c" not in out.columns:
        out["t2m_max_c"] = out["t2m_c"]
    for col in ["lake_ice_depth_m", "lake_ice_depth_min_m", "lake_ice_depth_max_m"]:
        if col not in out.columns:
            out[col] = 0.0
    for col in ["t2m_c", "t2m_min_c", "t2m_max_c", "lake_ice_depth_m", "lake_ice_depth_min_m", "lake_ice_depth_max_m"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if source_path is not None:
        out["era5_source_file"] = Path(source_path).name
    keep = [c for c in ERA5_USECOLS + ["era5_source_file"] if c in out.columns]
    out = out[keep].sort_values("date")
    subset = ["reservoir_gid", "date"] if "reservoir_gid" in out.columns else ["date"]
    return out.drop_duplicates(subset, keep="last").reset_index(drop=True)


def load_era5_for_reservoir(gid: int, era5_root: str | Path | None, scan_fallback: bool = True) -> pd.DataFrame:
    """Daily ERA5 rows for one reservoir, combined over every export period that holds it."""
    try:
        paths = find_era5_files_for_gid(gid, era5_root)
    except FileNotFoundError:
        if not scan_fallback:
            raise
        paths = []
    frames = []
    for path in paths:
        try:
            era5 = normalize_era5_daily(read_era5_chunk(path), gid=gid, source_path=path)
        except Exception:
            continue
        if not era5.empty:
            frames.append(era5)
    if not frames and scan_fallback:
        for path in list_era5_files(era5_root):
            if path in paths:
                continue
            try:
                era5 = normalize_era5_daily(read_era5_chunk(path), gid=gid, source_path=path)
            except Exception:
                continue
            if not era5.empty:
                frames.append(era5)
                break
    if not frames:
        raise ValueError(f"No ERA5 rows found for reservoir GID {gid}")
    out = pd.concat(frames, ignore_index=True).sort_values("date")
    subset = ["reservoir_gid", "date"] if "reservoir_gid" in out.columns else ["date"]
    return out.drop_duplicates(subset, keep="first").reset_index(drop=True)


def add_era5_ice_proxy(
    df: pd.DataFrame,
    date_col: str = "date",
    group_col: str | None = None,
    freeze_base_c: float = 0.0,
    thaw_base_c: float = 0.0,
    ice_year_start_month: int = 9,
    depth_eps: float = 0.01,
    robust_q: float = 0.95,
) -> pd.DataFrame:
    out = df.copy()
    out["_date"] = pd.to_datetime(out[date_col]).dt.normalize()
    out = out.sort_values("_date").copy()
    out["ice_year"] = out["_date"].dt.year + (out["_date"].dt.month >= ice_year_start_month).astype(int)
    for col in ["t2m_c", "t2m_min_c", "t2m_max_c"]:
        if col not in out.columns:
            out[col] = out["t2m_c"]
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in ["lake_ice_depth_m", "lake_ice_depth_min_m", "lake_ice_depth_max_m"]:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    temp = out["t2m_c"].astype(float)
    out["FDD"] = np.maximum(freeze_base_c - temp, 0.0)
    out["TDD"] = np.maximum(temp - thaw_base_c, 0.0)
    out["FDD_from_tmin"] = np.maximum(freeze_base_c - out["t2m_min_c"], 0.0)
    out["TDD_from_tmax"] = np.maximum(out["t2m_max_c"] - thaw_base_c, 0.0)
    out["FDD_blend"] = 0.75 * out["FDD"] + 0.25 * out["FDD_from_tmin"]
    out["TDD_blend"] = 0.75 * out["TDD"] + 0.25 * out["TDD_from_tmax"]
    group_keys = [c for c in [group_col] if c is not None] + ["ice_year"]

    def process_one_ice_year(group: pd.DataFrame) -> pd.DataFrame:
        group = group.sort_values("_date").copy()
        prelim_storage: list[float] = []
        storage_value = 0.0
        for fdd, tdd in zip(group["FDD_blend"].values, group["TDD_blend"].values):
            storage_value = max(0.0, storage_value + fdd - 2.0 * tdd)
            prelim_storage.append(storage_value)
        peak_pos = int(np.nanargmax(prelim_storage)) if len(prelim_storage) and np.nanmax(prelim_storage) > 0 else len(group)
        storage: list[float] = []
        storage_value = 0.0
        for i, (fdd, tdd) in enumerate(zip(group["FDD_blend"].values, group["TDD_blend"].values)):
            melt_factor = 2.0 if i < peak_pos else 10.0
            storage_value = max(0.0, storage_value + fdd - melt_factor * tdd)
            storage.append(storage_value)
        group["thermal_ice_index"] = storage
        scale = group["thermal_ice_index"].quantile(robust_q)
        if not np.isfinite(scale) or scale <= 0:
            scale = group["thermal_ice_index"].max()
        if np.isfinite(scale) and scale > 0:
            group["thermal_ice_proxy"] = np.clip(group["thermal_ice_index"] / scale, 0, 1)
        else:
            group["thermal_ice_proxy"] = 0.0

        depth = group["lake_ice_depth_m"].astype(float).clip(lower=0)
        depth_scale = depth[depth > depth_eps].quantile(robust_q)
        if not np.isfinite(depth_scale) or depth_scale <= 0:
            depth_scale = depth.max()
        if np.isfinite(depth_scale) and depth_scale > 0:
            group["era5_depth_proxy"] = np.clip(depth / depth_scale, 0, 1)
        else:
            group["era5_depth_proxy"] = 0.0

        group["era5_any_ice_flag"] = group["lake_ice_depth_max_m"] > depth_eps
        group["era5_full_ice_flag"] = group["lake_ice_depth_min_m"] > depth_eps
        group["ice_extent_proxy"] = np.clip(0.99 * group["thermal_ice_proxy"] + 0.01 * group["era5_depth_proxy"], 0, 1)
        warm_no_depth = (group["lake_ice_depth_max_m"] <= depth_eps) & (group["t2m_c"] > 2.0)
        group.loc[warm_no_depth, "ice_extent_proxy"] = 0.0
        return group

    out = out.groupby(group_keys, group_keys=False).apply(process_one_ice_year).reset_index(drop=True)
    out["date"] = out["_date"]
    return out.drop(columns=["_date"], errors="ignore")


def load_era5_ice_proxy_for_slug(slug: str, settings: IceSettings, source_id: Any = None) -> pd.DataFrame:
    """ERA5 rows are keyed by the catalog's source_id (GRAND_ID for GRanD); the slug prefix is a legacy fallback."""
    gid = int(source_id) if source_id is not None else reservoir_gid_from_slug(slug)
    era5_daily = load_era5_for_reservoir(gid, settings.era5_root)
    return add_era5_ice_proxy(era5_daily, date_col="date", group_col=None)


def raw_ice_metrics_for_array(
    cls_arr: np.ndarray,
    *,
    date: pd.Timestamp,
    product: str,
    filename: str,
    filepath: str,
    area_mask: np.ndarray,
    occ: np.ndarray,
    px_area_m2: float,
) -> dict[str, Any]:
    water_domain = area_mask & jrc_water_mask(occ)
    n_support = int(water_domain.sum())
    ice = water_domain & np.isin(cls_arr, ICE_CODES)
    cloud = water_domain & np.isin(cls_arr, UNKNOWN_CODES)
    water = water_domain & np.isin(cls_arr, WATER_CODES)
    n_ice = int(ice.sum())
    n_cloud = int(cloud.sum())
    n_water = int(water.sum())
    px_km2 = float(px_area_m2) / 1_000_000.0
    return {
        "date": pd.to_datetime(date).normalize(),
        "product": product,
        "filename": filename,
        "filepath": filepath,
        "n_ice_support_px": n_support,
        "n_ice_px": n_ice,
        "n_ice_cloud_px": n_cloud,
        "n_ice_water_px": n_water,
        "ice_fraction_of_support": n_ice / n_support if n_support else np.nan,
        "cloud_fraction_of_support": n_cloud / n_support if n_support else np.nan,
        "water_fraction_of_support": n_water / n_support if n_support else np.nan,
        "ice_area_km2": n_ice * px_km2,
        "cloud_area_km2": n_cloud * px_km2,
        "water_area_km2": n_water * px_km2,
    }


def winter_months(latitude: float) -> list[int]:
    """Dec-Mar in the northern hemisphere, Jun-Sep in the southern."""
    return [12, 1, 2, 3] if latitude >= 0 else [6, 7, 8, 9]


def opera_winter_ice_p90(raw_metrics: pd.DataFrame, latitude: float, max_cloud: float = 0.30) -> float:
    """p90 of raw OPERA ice / (ice + water) over low-cloud winter scenes (NaN if there are none)."""
    if raw_metrics is None or raw_metrics.empty:
        return float("nan")
    rm = raw_metrics.copy()
    months = pd.to_datetime(rm["date"]).dt.month
    rm = rm[months.isin(winter_months(latitude)) & (pd.to_numeric(rm["cloud_fraction_of_support"], errors="coerce") <= max_cloud)]
    denom = (rm["n_ice_px"] + rm["n_ice_water_px"]).replace(0, np.nan)
    frac = (rm["n_ice_px"] / denom).dropna()
    return float(frac.quantile(0.9)) if len(frac) else float("nan")


def era5_lake_ice_days_table(era5_root: str | Path, min_days_per_year: int = 330) -> pd.DataFrame:
    """Per reservoir ID: median over complete ice years (Sep-Aug) of ERA5-Land lake-ice days
    (lake_ice_depth_max_m > 1 mm) and freezing degree-days (sum of max(0, -t2m_c))."""
    rows = []
    groups: dict[object, list[Path]] = {}
    for path in list_era5_files(era5_root):  # files of one chunk (all export periods) are read together
        groups.setdefault(parse_era5_file_range(path) or path.name, []).append(path)
    cols = ["GRAND_ID", "reservoir_gid", "date", "t2m_c", "lake_ice_depth_max_m"]
    for paths in groups.values():
        parts = []
        for path in paths:
            part = read_era5_chunk(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path, usecols=lambda c: c in cols)
            parts.append(part.rename(columns={"GRAND_ID": "reservoir_gid"}) if "reservoir_gid" not in part.columns else part)
        d = pd.concat(parts, ignore_index=True)
        d["date"] = pd.to_datetime(d["date"])
        d = d.drop_duplicates(["reservoir_gid", "date"])
        d["ice_year"] = ice_year_from_date(d["date"]).to_numpy()
        d["ice_day"] = pd.to_numeric(d["lake_ice_depth_max_m"], errors="coerce").fillna(0) > 0.001
        d["fdd"] = (-pd.to_numeric(d["t2m_c"], errors="coerce")).clip(lower=0)
        g = d.groupby(["reservoir_gid", "ice_year"]).agg(n_days=("date", "size"), ice_days=("ice_day", "sum"), fdd=("fdd", "sum"))
        g = g[g["n_days"] >= min_days_per_year]
        rows.append(g.groupby("reservoir_gid")[["ice_days", "fdd"]].median().assign(n_ice_years=g.groupby("reservoir_gid").size()))
    out = pd.concat(rows) if rows else pd.DataFrame(columns=["ice_days", "fdd", "n_ice_years"])
    out.index = out.index.astype(int)
    return out[~out.index.duplicated()]


def should_activate_ice(slug: str, df_ice: pd.DataFrame, settings: IceSettings, raw_screen: pd.DataFrame | None = None) -> tuple[bool, str]:
    if not settings.enabled or settings.mode == "off":
        return False, "disabled"
    if settings.mode == "on":
        return True, "mode_on"
    candidates = read_candidate_slugs(settings)
    if slug in candidates:
        return True, "candidate_slug"
    if df_ice is not None and not df_ice.empty and "ice_extent_proxy" in df_ice.columns:
        max_proxy = pd.to_numeric(df_ice["ice_extent_proxy"], errors="coerce").max(skipna=True)
        if np.isfinite(max_proxy) and float(max_proxy) >= settings.auto_era5_proxy_threshold:
            return True, f"era5_proxy_max={float(max_proxy):.3f}"
    if settings.auto_use_raw_screen and raw_screen is not None and not raw_screen.empty:
        max_raw = pd.to_numeric(raw_screen["ice_fraction_of_support"], errors="coerce").max(skipna=True)
        if np.isfinite(max_raw) and float(max_raw) >= settings.auto_raw_ice_fraction_threshold:
            return True, f"raw_ice_max={float(max_raw):.3f}"
    return False, "auto_no_ice_signal"


def _build_soft_binary_gate(mask: np.ndarray, taper_days: int = 0) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    taper_days = int(taper_days or 0)
    if taper_days <= 0 or len(mask) == 0 or not mask.any():
        return mask.astype(float)
    gate = np.zeros(len(mask), dtype=float)
    idx = np.flatnonzero(mask)
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    for start, end in zip(starts, ends):
        pos = np.arange(start, end + 1)
        edge_dist = np.minimum(pos - start + 1, end - pos + 1)
        phase = np.clip(edge_dist / (taper_days + 1.0), 0.0, 1.0)
        gate[pos] = np.maximum(gate[pos], 0.5 - 0.5 * np.cos(np.pi * phase))
    return gate


def _weighted_local_constant_lowess_predict(
    x: np.ndarray,
    y: np.ndarray,
    x_eval: np.ndarray,
    weights: np.ndarray | None = None,
    frac: float = 0.22,
    min_neighbors: int = 8,
) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_eval = np.asarray(x_eval, dtype=float)
    weights = np.ones_like(x, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (weights > 0)
    x, y, weights = x[ok], y[ok], weights[ok]
    if len(x) == 0:
        return np.zeros_like(x_eval, dtype=float)
    if len(x) == 1:
        return np.full_like(x_eval, y[0], dtype=float)
    span = int(np.ceil(np.clip(frac, 0.001, 1.0) * len(x)))
    span = max(2, min(len(x), max(int(min_neighbors), span)))
    pred = np.zeros_like(x_eval, dtype=float)
    for i, x0 in enumerate(x_eval):
        dist = np.abs(x - x0)
        h = np.partition(dist, span - 1)[span - 1]
        if h <= 0:
            h = dist[dist > 0].min() if np.any(dist > 0) else 1.0
        u = dist / h
        kernel = np.where(u <= 1.0, (1.0 - u**3) ** 3, 0.0)
        w = kernel * weights
        pred[i] = np.sum(w * y) / np.sum(w) if w.sum() > 0 else np.average(y, weights=weights)
    return pred


def daily_curve_frame(df_ice: pd.DataFrame, raw_metrics: pd.DataFrame) -> pd.DataFrame:
    raw_dates = pd.to_datetime(raw_metrics["date"]).dt.normalize()
    if df_ice is not None and not df_ice.empty:
        daily = df_ice.copy()
        daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
        if "ice_year" not in daily.columns:
            daily["ice_year"] = daily["date"].dt.year + (daily["date"].dt.month >= 9).astype(int)
        d0 = min(raw_dates.min(), daily["date"].min())
        d1 = max(raw_dates.max(), daily["date"].max())
        dates = pd.DataFrame({"date": pd.date_range(d0, d1, freq="D")})
        daily = dates.merge(daily.sort_values("date").drop_duplicates("date", keep="last"), on="date", how="left")
        daily["ice_year"] = daily["date"].dt.year + (daily["date"].dt.month >= 9).astype(int)
        for col in [
            "ice_extent_proxy",
            "t2m_c",
            "t2m_min_c",
            "t2m_max_c",
            "lake_ice_depth_m",
            "lake_ice_depth_max_m",
            "lake_ice_depth_min_m",
        ]:
            if col in daily.columns:
                daily[col] = pd.to_numeric(daily[col], errors="coerce").interpolate(limit_direction="both").fillna(0.0)
        return daily
    return pd.DataFrame({"date": pd.date_range(raw_dates.min(), raw_dates.max(), freq="D")})


def build_opera_lowess_ice_fraction_curve(
    daily_df: pd.DataFrame,
    ice_extent_df: pd.DataFrame,
    settings: IceSettings,
) -> pd.DataFrame:
    if daily_df is None or daily_df.empty:
        obs_dates = pd.to_datetime(ice_extent_df["date"]).dt.normalize()
        daily_df = pd.DataFrame({"date": pd.date_range(obs_dates.min(), obs_dates.max(), freq="D")})
    daily_cols = ["date"]
    if "ice_extent_proxy" in daily_df.columns:
        daily_cols.append("ice_extent_proxy")
    curve = daily_df[daily_cols].copy()
    curve["date"] = pd.to_datetime(curve["date"]).dt.normalize()
    curve = curve.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    curve["ice_year"] = curve["date"].dt.year + (curve["date"].dt.month >= 9).astype(int)

    if "ice_extent_proxy" in curve.columns:
        curve["ice_extent_proxy"] = pd.to_numeric(curve["ice_extent_proxy"], errors="coerce").fillna(0.0).clip(0, 1)
        suspect = curve["ice_extent_proxy"] >= settings.ice_suspect_threshold
        if settings.ice_suspect_buffer_days > 0:
            window = int(2 * settings.ice_suspect_buffer_days + 1)
            suspect = suspect.astype(float).rolling(window, center=True, min_periods=1).max().astype(bool)
        curve["era5_ice_suspect_period"] = suspect.values
        curve["era5_ice_suspect_gate"] = _build_soft_binary_gate(
            curve["era5_ice_suspect_period"].values,
            taper_days=settings.ice_suspect_taper_days,
        )
    else:
        curve["era5_ice_suspect_period"] = True
        curve["era5_ice_suspect_gate"] = 1.0

    obs = ice_extent_df.copy()
    obs["date"] = pd.to_datetime(obs["date"]).dt.normalize()
    obs = obs[["date", "ice_fraction_of_support", "cloud_fraction_of_support"]].copy()
    obs["ice_fraction_of_support"] = pd.to_numeric(obs["ice_fraction_of_support"], errors="coerce")
    obs["cloud_fraction_of_support"] = pd.to_numeric(obs["cloud_fraction_of_support"], errors="coerce")
    obs = obs.sort_values("date").drop_duplicates("date", keep="last")
    obs = obs.rename(
        columns={
            "ice_fraction_of_support": "observed_ice_fraction",
            "cloud_fraction_of_support": "observed_cloud_fraction",
        }
    )
    curve = curve.merge(obs, on="date", how="left")
    curve["qc_observed_ice_upper"] = (
        curve["observed_ice_fraction"] + curve["observed_cloud_fraction"].fillna(0.0)
    ).clip(0, 1)
    curve["lowess_anchor_type"] = "none"
    curve["lowess_anchor_target"] = np.nan
    curve["lowess_anchor_weight"] = np.nan

    candidate_low_cloud = (
        curve["observed_ice_fraction"].notna()
        & curve["observed_cloud_fraction"].notna()
        & (curve["observed_cloud_fraction"] <= settings.clear_cloud_threshold)
    )
    suspect_mask = curve["era5_ice_suspect_period"].astype(bool)
    curve["ignored_outside_suspect_low_cloud"] = candidate_low_cloud & settings.clamp_outside_ice_suspect & ~suspect_mask
    low_cloud = candidate_low_cloud & suspect_mask if settings.clamp_outside_ice_suspect else candidate_low_cloud
    qc_mask = low_cloud & (curve["observed_cloud_fraction"] <= settings.qc_cloud_threshold)
    clear_mask = low_cloud & ~qc_mask

    curve.loc[clear_mask, "lowess_anchor_type"] = "clear"
    curve.loc[clear_mask, "lowess_anchor_target"] = curve.loc[clear_mask, "observed_ice_fraction"]
    curve.loc[clear_mask, "lowess_anchor_weight"] = settings.clear_weight * (
        1.0 - curve.loc[clear_mask, "observed_cloud_fraction"] / settings.clear_cloud_threshold
    ).clip(lower=0.1, upper=1.0)
    curve.loc[qc_mask, "lowess_anchor_type"] = "qc"
    if settings.qc_uses_cloud_upper:
        curve.loc[qc_mask, "lowess_anchor_target"] = curve.loc[qc_mask, "qc_observed_ice_upper"]
    else:
        curve.loc[qc_mask, "lowess_anchor_target"] = curve.loc[qc_mask, "observed_ice_fraction"]
    curve.loc[qc_mask, "lowess_anchor_weight"] = settings.qc_weight

    pieces = []
    for _, group in curve.groupby("ice_year", sort=False):
        group = group.sort_values("date").copy()
        x_eval = (group["date"] - group["date"].min()).dt.days.astype(float).to_numpy()
        anchor_mask = group["lowess_anchor_target"].notna()
        if anchor_mask.any():
            yhat = _weighted_local_constant_lowess_predict(
                x_eval[anchor_mask.to_numpy()],
                group.loc[anchor_mask, "lowess_anchor_target"].astype(float).to_numpy(),
                x_eval,
                weights=group.loc[anchor_mask, "lowess_anchor_weight"].astype(float).to_numpy(),
                frac=settings.lowess_frac,
                min_neighbors=settings.lowess_min_neighbors,
            )
        else:
            yhat = np.zeros(len(group), dtype=float)
        group["opera_lowess_ice_fraction_target"] = np.clip(yhat, 0, 1)
        if settings.post_smooth_days > 1:
            group["opera_lowess_ice_fraction_target"] = (
                group["opera_lowess_ice_fraction_target"]
                .rolling(int(settings.post_smooth_days), center=True, min_periods=1)
                .mean()
                .clip(0, 1)
            )
        if settings.clamp_outside_ice_suspect:
            group["opera_lowess_ice_fraction_target"] = (
                group["opera_lowess_ice_fraction_target"] * group["era5_ice_suspect_gate"].astype(float)
            ).clip(0, 1)
        group["simple_lowess_ice_fraction_target"] = group["opera_lowess_ice_fraction_target"]
        group["n_qc_anchors"] = int((group["lowess_anchor_type"] == "qc").sum())
        group["n_clear_anchors"] = int((group["lowess_anchor_type"] == "clear").sum())
        pieces.append(group)
    out = pd.concat(pieces, ignore_index=True)
    out["scaled_era5_ice_fraction"] = out["opera_lowess_ice_fraction_target"]
    return out.reset_index(drop=True)


def make_ice_context(slug: str, df_ice: pd.DataFrame, raw_metrics: pd.DataFrame, settings: IceSettings, reason: str) -> IceContext:
    if raw_metrics.empty:
        return inactive_ice_context(slug, settings.enabled, "active_but_no_raw_hls_metrics", df_ice=df_ice)
    daily_df = daily_curve_frame(df_ice, raw_metrics)
    curve = build_opera_lowess_ice_fraction_curve(daily_df, raw_metrics, settings)
    return IceContext(
        slug=slug,
        enabled=settings.enabled,
        active=True,
        reason=reason,
        df_ice=df_ice,
        raw_metrics=raw_metrics,
        lowess_curve=curve,
    )


def default_ice_diagnostics(context: IceContext | None = None, date: pd.Timestamp | None = None) -> dict[str, Any]:
    ice_year = np.nan
    if date is not None and not pd.isna(date):
        ts = pd.to_datetime(date).normalize()
        ice_year = int(ts.year + (ts.month >= 9))
    return {
        "ice_active": bool(context.active) if context is not None else False,
        "ice_context_reason": context.reason if context is not None else "not_configured",
        "ice_year": ice_year,
        "ice_phase": None,
        "lowess_ice_fraction_target": np.nan,
        "ice_target_px": np.nan,
        "ice_observed_px": 0,
        "ice_direct_fill_px": 0,
        "ice_budget_initial_px": 0,
        "ice_budget_after_direct_px": 0,
        "ice_budgeted_fill_px": 0,
        "ice_direct_exceeds_lowess_px": 0,
        "ice_temporal_neighbors_used": 0,
        "ice_temporal_neighbors_skipped_full_cloud": 0,
        "ice_budget_neighbors_used": 0,
        "ice_budget_neighbors_skipped_full_cloud": 0,
        "ice_mean_budget_score": np.nan,
        "ice_used_dates": None,
    }


def target_phase_from_curve(
    curve: pd.DataFrame,
    target_date: pd.Timestamp,
    settings: IceSettings,
) -> dict[str, Any]:
    out = {
        "ice_phase": "unknown",
        "lowess_ice_fraction_target": np.nan,
        "ice_target_slope_per_day": np.nan,
        "era5_ice_suspect_period": False,
    }
    if curve is None or curve.empty or "opera_lowess_ice_fraction_target" not in curve.columns:
        return out
    target_date = pd.to_datetime(target_date).normalize()
    data = curve[["date", "opera_lowess_ice_fraction_target", "era5_ice_suspect_period"]].copy()
    data["date"] = pd.to_datetime(data["date"]).dt.normalize()
    data = data.dropna(subset=["opera_lowess_ice_fraction_target"]).sort_values("date")
    if data.empty:
        return out
    day = (data["date"] - target_date).dt.days.astype(float).to_numpy()
    val = data["opera_lowess_ice_fraction_target"].astype(float).clip(0, 1).to_numpy()
    order = np.argsort(day)
    day, val = day[order], val[order]
    target = float(np.interp(0.0, day, val, left=val[0], right=val[-1])) if len(day) > 1 else float(val[0])
    local = np.abs(day) <= settings.phase_window_days
    slope = float(np.polyfit(day[local], val[local], 1)[0]) if int(local.sum()) >= 2 else 0.0
    local_max = float(np.nanmax(val[local])) if int(local.sum()) else target
    if target < settings.min_target_for_ice_phase and local_max < settings.min_target_for_ice_phase:
        phase = "no_ice"
    elif slope > settings.slope_eps_per_day:
        phase = "freezeup"
    elif slope < -settings.slope_eps_per_day:
        phase = "melt"
    else:
        phase = "stable_ice"
    exact = data[data["date"] == target_date]
    suspect = bool(exact["era5_ice_suspect_period"].iloc[0]) if not exact.empty else bool(local_max >= settings.min_target_for_ice_phase)
    out.update(
        {
            "ice_phase": phase,
            "lowess_ice_fraction_target": target,
            "ice_target_slope_per_day": slope,
            "era5_ice_suspect_period": suspect,
        }
    )
    return out


def phase_ice_window(phase: str) -> tuple[int, int]:
    if phase == "freezeup":
        return 7, 5
    if phase == "melt":
        return 5, 7
    if phase == "stable_ice":
        return 5, 5
    return 0, 0


def neighbor_rows(
    df_all: pd.DataFrame,
    target_date: pd.Timestamp,
    center_filepath: str,
    past_days: int,
    future_days: int,
    product: str = "dswx-hls",
) -> pd.DataFrame:
    scenes = df_all.copy()
    scenes["date"] = pd.to_datetime(scenes["date"]).dt.normalize()
    target_date = pd.to_datetime(target_date).normalize()
    scenes["_day_delta"] = (scenes["date"] - target_date).dt.days
    out = scenes[
        (scenes["product"] == product)
        & (scenes["_day_delta"] >= -int(past_days))
        & (scenes["_day_delta"] <= int(future_days))
        & (scenes["_day_delta"] != 0)
        & (scenes["filepath"].astype(str) != str(center_filepath))
    ].copy()
    return out.sort_values(["_day_delta", "date", "filename"]).reset_index(drop=True)


def raw_cloud_fraction(arr: np.ndarray, water_domain: np.ndarray) -> float:
    denom = int(water_domain.sum())
    if denom <= 0:
        return np.nan
    return float((np.isin(arr, UNKNOWN_CODES) & water_domain).sum()) / float(denom)


def distance_decay(seed_mask: np.ndarray, scale_px: float) -> np.ndarray:
    seed = np.asarray(seed_mask, dtype=bool)
    if not seed.any() or scale_px <= 0:
        return seed.astype(np.float32)
    return np.exp(-ndimage.distance_transform_edt(~seed) / float(scale_px)).astype(np.float32)


def shoreline_proximity_score(support_mask: np.ndarray, scale_px: float) -> np.ndarray:
    support = np.asarray(support_mask, dtype=bool)
    if not support.any():
        return np.zeros(support.shape, dtype=np.float32)
    eroded = ndimage.binary_erosion(support, structure=np.ones((3, 3), dtype=bool), border_value=0)
    edge = support & ~eroded
    return distance_decay(edge, scale_px)


def ranked_budget_fill(arr: np.ndarray, candidate_mask: np.ndarray, score: np.ndarray, budget_px: int, ice_value: int) -> tuple[np.ndarray, np.ndarray, float]:
    out = np.asarray(arr).copy()
    idx = np.flatnonzero(np.asarray(candidate_mask, dtype=bool).ravel())
    budget_px = int(max(0, budget_px))
    if budget_px <= 0 or len(idx) == 0:
        return out, np.zeros(out.shape, dtype=bool), np.nan
    scores = np.nan_to_num(np.asarray(score).ravel()[idx], nan=0.0, posinf=0.0, neginf=0.0)
    order = np.argsort(scores, kind="mergesort")[::-1]
    chosen = idx[order[: min(budget_px, len(idx))]]
    flat = out.ravel()
    flat[chosen] = int(ice_value)
    out = flat.reshape(out.shape)
    chosen_mask = np.zeros(out.shape, dtype=bool)
    chosen_mask.ravel()[chosen] = True
    return out, chosen_mask, float(np.mean(scores[order[: len(chosen)]])) if len(chosen) else np.nan


def apply_simple_ice_correction(
    cls_center: np.ndarray,
    row: pd.Series,
    df_all: pd.DataFrame,
    area_mask: np.ndarray,
    occ: np.ndarray,
    context: IceContext,
    settings: IceSettings,
    read_neighbor_array: Callable[[pd.Series], np.ndarray],
) -> tuple[np.ndarray, dict[str, Any]]:
    diagnostics = default_ice_diagnostics(context, row.get("date"))
    if not settings.enabled or context is None or not context.active:
        return cls_center.copy(), diagnostics

    out = np.asarray(cls_center).copy()
    water_domain = area_mask & jrc_water_mask(occ)
    n_support = int(water_domain.sum())
    if n_support <= 0:
        diagnostics["ice_context_reason"] = "no_jrc_water_support"
        return out, diagnostics

    phase_info = target_phase_from_curve(context.lowess_curve, row["date"], settings)
    diagnostics.update(phase_info)
    if phase_info["ice_phase"] == "no_ice" and not phase_info["era5_ice_suspect_period"]:
        return out, diagnostics

    observed_ice = water_domain & np.isin(out, ICE_CODES)
    target_cloud = water_domain & np.isin(out, UNKNOWN_CODES)
    observed_ice_px = int(observed_ice.sum())
    target_frac = phase_info["lowess_ice_fraction_target"]
    target_px = int(np.rint(float(np.clip(target_frac, 0, 1)) * n_support)) if np.isfinite(target_frac) else np.nan
    cloud_px = int(target_cloud.sum())
    initial_budget_px = max(0, int(target_px) - observed_ice_px) if np.isfinite(target_px) else 0
    initial_budget_px = min(initial_budget_px, cloud_px)
    diagnostics.update(
        {
            "ice_target_px": target_px,
            "ice_observed_px": observed_ice_px,
            "ice_budget_initial_px": int(initial_budget_px),
        }
    )

    past_days, future_days = phase_ice_window(str(phase_info["ice_phase"]))
    direct_used = 0
    direct_skipped = 0
    direct_used_dates: list[str] = []
    if past_days or future_days:
        ice_count = np.zeros(out.shape, dtype=np.uint16)
        for _, neighbor in neighbor_rows(df_all, row["date"], row["filepath"], past_days, future_days).iterrows():
            nb_arr = read_neighbor_array(neighbor)
            if nb_arr.shape != out.shape:
                continue
            cf = raw_cloud_fraction(nb_arr, water_domain)
            if np.isfinite(cf) and cf >= settings.full_cloud_threshold:
                direct_skipped += 1
                continue
            ice_count += (water_domain & np.isin(nb_arr, ICE_CODES)).astype(np.uint16)
            direct_used += 1
            direct_used_dates.append(pd.to_datetime(neighbor["date"]).strftime("%Y-%m-%d"))
        direct_mask = target_cloud & (ice_count >= int(settings.min_direct_ice_obs))
        out[direct_mask] = int(settings.output_ice_value)
    else:
        direct_mask = np.zeros(out.shape, dtype=bool)

    direct_px = int(direct_mask.sum())
    diagnostics.update(
        {
            "ice_direct_fill_px": direct_px,
            "ice_temporal_neighbors_used": direct_used,
            "ice_temporal_neighbors_skipped_full_cloud": direct_skipped,
        }
    )

    if np.isfinite(target_px):
        remaining_budget_px = max(0, int(target_px) - observed_ice_px - direct_px)
        diagnostics["ice_direct_exceeds_lowess_px"] = max(0, observed_ice_px + direct_px - int(target_px))
    else:
        remaining_budget_px = max(0, initial_budget_px - direct_px)

    cloud_after_direct = water_domain & np.isin(out, UNKNOWN_CODES)
    remaining_budget_px = min(remaining_budget_px, int(cloud_after_direct.sum()))
    diagnostics["ice_budget_after_direct_px"] = int(remaining_budget_px)
    if remaining_budget_px <= 0:
        diagnostics["ice_used_dates"] = "|".join(direct_used_dates) if direct_used_dates else None
        return out, diagnostics

    ice_count = np.zeros(out.shape, dtype=np.float32)
    water_count = np.zeros(out.shape, dtype=np.float32)
    cloud_count = np.zeros(out.shape, dtype=np.float32)
    budget_used = 0
    budget_skipped = 0
    budget_used_dates: list[str] = []
    for _, neighbor in neighbor_rows(
        df_all,
        row["date"],
        row["filepath"],
        settings.budget_window_days,
        settings.budget_window_days,
    ).iterrows():
        nb_arr = read_neighbor_array(neighbor)
        if nb_arr.shape != out.shape:
            continue
        cf = raw_cloud_fraction(nb_arr, water_domain)
        if np.isfinite(cf) and cf >= settings.full_cloud_threshold:
            budget_skipped += 1
            continue
        ice_count += (water_domain & np.isin(nb_arr, ICE_CODES)).astype(np.float32)
        water_count += (water_domain & np.isin(nb_arr, WATER_CODES)).astype(np.float32)
        cloud_count += (water_domain & np.isin(nb_arr, UNKNOWN_CODES)).astype(np.float32)
        budget_used += 1
        budget_used_dates.append(pd.to_datetime(neighbor["date"]).strftime("%Y-%m-%d"))

    den = max(budget_used, 1)
    temporal_ice_score = ice_count / den
    temporal_water_score = water_count / den
    persistent_cloud_score = cloud_count / den
    current_ice_score = distance_decay(water_domain & np.isin(out, ICE_CODES), settings.current_ice_distance_scale_px)
    shore_score = shoreline_proximity_score(water_domain, settings.shoreline_distance_scale_px)
    score = (
        settings.cloud_persistence_weight * persistent_cloud_score
        + settings.temporal_ice_weight * temporal_ice_score
        + settings.current_ice_weight * current_ice_score
        + settings.shoreline_weight * shore_score
        - settings.temporal_water_penalty * temporal_water_score
    )
    out, budget_mask, mean_score = ranked_budget_fill(out, cloud_after_direct, score, remaining_budget_px, settings.output_ice_value)
    used_dates = sorted(set(direct_used_dates + budget_used_dates))
    diagnostics.update(
        {
            "ice_budgeted_fill_px": int(budget_mask.sum()),
            "ice_budget_neighbors_used": budget_used,
            "ice_budget_neighbors_skipped_full_cloud": budget_skipped,
            "ice_mean_budget_score": mean_score,
            "ice_used_dates": "|".join(used_dates) if used_dates else None,
        }
    )
    return out, diagnostics
