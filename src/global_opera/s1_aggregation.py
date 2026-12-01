"""Build phase-aware, JRC-corrected DSWx-S1 rasters for daily processing."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any
import os
import shutil
import time
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.io import MemoryFile
from tqdm.auto import tqdm

from .config import get_cfg, settings_from_cfg
from .constants import LAND_CODES, LAND_VALUE, OPEN_WATER_VALUE, UNKNOWN_CODES, WATER_CODES
from .preprocess import zip_mode_to_constant
from .reservoirs import get_reservoir_row, load_grand_reservoirs, resolve_slug
from .core.grid import pixel_size_m
from .core.jrc_fill import fill_unknown_with_jrc
from .core.shoreline import match_theta_hls_shoreline
from .provenance import write_table_metadata
from .raster_io import write_raster
from .shoreline_timeseries import AlgorithmSettings


@dataclass
class S1AggregationSettings:
    n_workers: int = 10
    hls_half_window_days: int = 5
    hls_max_scene_cloud_pct: float = 95.0
    hls_min_clear_obs: int = 2
    hls_consensus_fraction: float = 0.67
    ice_target_threshold: float = 0.02
    jrc_water_clip_margin: int = 10
    ice_land_fill_offset: int = 5
    max_scenes: int | None = None
    overwrite: bool = False
    archive: bool = True
    cleanup_work_dir: bool = True
    zip_mode: str = "stored"
    zip_compresslevel: int | None = None
    require_ice_context: bool = True
    verbose: bool = False

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> "S1AggregationSettings":
        max_scenes = get_cfg(cfg, "s1_aggregation.max_scenes", None)
        return settings_from_cfg(
            cls,
            cfg,
            "s1_aggregation",
            special={
                "max_scenes": int(max_scenes) if max_scenes not in (None, 0) else None,
                "verbose": bool(get_cfg(cfg, "runtime.verbose", False)),
            },
        )


def parse_dswx_date(name: str) -> pd.Timestamp:
    base = Path(name).name
    value = base.split("_", 1)[0]
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.notna(parsed):
        return parsed.normalize()
    match = pd.Series([base]).str.extract(r"_(\d{8})T\d{6}Z_", expand=False).iloc[0]
    return pd.to_datetime(match, format="%Y%m%d", errors="coerce")


def simple_jrc_land_fill(
    arr: np.ndarray,
    raw_s1: np.ndarray,
    occ: np.ndarray,
    match_mask: np.ndarray,
    theta: int,
    *,
    offset: int = 5,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fill original S1 land pixels where JRC exceeds min(theta + offset, 99)."""
    out = np.asarray(arr).copy()
    occurrence_threshold = min(int(theta) + int(offset), 99)
    valid_occ = np.isfinite(occ) & (occ >= 0) & (occ <= 100)
    fill = (
        (np.asarray(raw_s1) == LAND_VALUE)
        & (out == LAND_VALUE)
        & np.asarray(match_mask, dtype=bool)
        & valid_occ
        & (occ > occurrence_threshold)
    )
    out[fill] = OPEN_WATER_VALUE
    return out, fill, occurrence_threshold


def _zip_members(zip_path: Path, folder: str) -> list[str]:
    with zipfile.ZipFile(zip_path, "r") as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".tif")]
    selected = [name for name in members if folder in Path(name).parts]
    return sorted(selected)


def _read_zip_raster(zip_path: str | Path, member: str) -> tuple[np.ndarray, dict[str, Any]]:
    with zipfile.ZipFile(zip_path, "r") as archive:
        payload = archive.read(member)
    with MemoryFile(payload) as mem:
        with mem.open() as src:
            return src.read(1), src.profile.copy()


def _read_raster(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    with rasterio.open(path) as src:
        return src.read(1), src.profile.copy()


def _assert_same_grid(
    profile: dict[str, Any],
    reference_profile: dict[str, Any],
    label: str,
) -> None:
    for key in ("crs", "transform", "width", "height"):
        if profile.get(key) != reference_profile.get(key):
            raise ValueError(f"{label}.{key} does not match aligned JRC.{key}")


def _water_area_km2(arr: np.ndarray, area_mask: np.ndarray, pixel_area_km2: float) -> float:
    return int((np.isin(arr, WATER_CODES) & area_mask).sum()) * float(pixel_area_km2)


def _unknown_pct(arr: np.ndarray, support: np.ndarray) -> float:
    denominator = int(support.sum())
    if denominator == 0:
        return float("nan")
    return 100.0 * int((np.isin(arr, UNKNOWN_CODES) & support).sum()) / denominator


def _scene_table(results_root: Path, slug: str) -> pd.DataFrame:
    path = results_root / slug / "scene_timeseries.csv"
    if not path.exists():
        return pd.DataFrame()
    table = pd.read_csv(path)
    table["date"] = pd.to_datetime(table["date"], errors="coerce").dt.normalize()
    return table


def _ice_series(scene_table: pd.DataFrame, require: bool) -> tuple[np.ndarray, np.ndarray]:
    if scene_table.empty or "lowess_ice_fraction_target" not in scene_table:
        if require:
            raise FileNotFoundError(
                "S1 aggregation requires an existing scene_timeseries.csv with "
                "lowess_ice_fraction_target. Run the HLS daily pipeline first."
            )
        return np.array([], dtype=float), np.array([], dtype=float)
    hls = scene_table[scene_table["product"].eq("dswx-hls")].copy()
    hls["lowess_ice_fraction_target"] = pd.to_numeric(
        hls["lowess_ice_fraction_target"], errors="coerce"
    )
    daily = (
        hls[["date", "lowess_ice_fraction_target"]]
        .dropna()
        .groupby("date", as_index=False)["lowess_ice_fraction_target"]
        .median()
        .sort_values("date")
    )
    if daily.empty:
        if "ice_active" in hls:
            active = hls["ice_active"].map(
                lambda value: value
                if isinstance(value, bool)
                else str(value).strip().lower() in {"1", "true", "t", "yes", "y"}
            )
            if not bool(active.any()):
                return np.array([], dtype=float), np.array([], dtype=float)
        if require:
            raise ValueError(
                "The reservoir has no valid HLS LOWESS ice target and is not explicitly "
                "marked ice-inactive in scene_timeseries.csv"
            )
        return np.array([], dtype=float), np.array([], dtype=float)
    days = daily["date"].map(pd.Timestamp.toordinal).to_numpy(dtype=float)
    values = daily["lowess_ice_fraction_target"].to_numpy(dtype=float)
    return days, values


def _hls_inventory(
    hls_zip: Path,
    scene_table: pd.DataFrame,
) -> pd.DataFrame:
    rows = [
        {
            "date": parse_dswx_date(member),
            "filename": Path(member).name,
            "member": member,
        }
        for member in _zip_members(hls_zip, "dswx_pad")
    ]
    inventory = pd.DataFrame(rows).dropna(subset=["date"])
    if inventory.empty:
        return inventory
    if not scene_table.empty and "cloud_raw_pct" in scene_table:
        cloud = scene_table[scene_table["product"].eq("dswx-hls")][
            ["filename", "cloud_raw_pct"]
        ].copy()
        cloud["cloud_raw_pct"] = pd.to_numeric(cloud["cloud_raw_pct"], errors="coerce")
        cloud = cloud.drop_duplicates("filename", keep="last")
        inventory = inventory.merge(cloud, on="filename", how="left")
    else:
        inventory["cloud_raw_pct"] = np.nan
    return inventory.sort_values(["date", "filename"]).reset_index(drop=True)


def _s1_inventory(s1_zip: Path, output_dir: Path) -> list[dict[str, Any]]:
    tasks = []
    for member in _zip_members(s1_zip, "dswx_pad"):
        date = parse_dswx_date(member)
        if pd.isna(date):
            continue
        input_name = Path(member).name
        output_name = (
            input_name[:-8] + "_agg.tif"
            if input_name.endswith("_pad.tif")
            else f"{date:%Y-%m-%d}_agg.tif"
        )
        tasks.append(
            {
                "date": date,
                "member": member,
                "filename": input_name,
                "output_path": str(output_dir / output_name),
            }
        )
    return sorted(tasks, key=lambda item: (item["date"], item["filename"]))


def _shoreline_settings(
    cfg: dict[str, Any],
    settings: S1AggregationSettings,
) -> AlgorithmSettings:
    base = AlgorithmSettings.from_cfg(cfg)
    return replace(
        base,
        include_hls=False,
        include_s1=True,
        smooth_px=int(get_cfg(cfg, "s1_aggregation.shoreline_smooth_px", 0)),
        dilate_px=int(get_cfg(cfg, "s1_aggregation.shoreline_dilate_px", 1)),
        shoreline_water_mode=str(get_cfg(cfg, "s1_aggregation.shoreline_water_mode", "any")),
        shoreline_visibility_ring_px=int(
            get_cfg(cfg, "s1_aggregation.shoreline_visibility_ring_px", 4)
        ),
        shoreline_candidate_corridor_px=get_cfg(
            cfg, "s1_aggregation.shoreline_candidate_corridor_px", 0
        ),
        shoreline_candidate_morph_px=int(
            get_cfg(cfg, "s1_aggregation.shoreline_candidate_morph_px", 1)
        ),
        shoreline_perimeter_penalty_weight=float(
            get_cfg(cfg, "s1_aggregation.shoreline_perimeter_penalty_weight", 5.0)
        ),
        gamma=float(get_cfg(cfg, "s1_aggregation.gamma", 0.0)),
        w_floor=float(get_cfg(cfg, "s1_aggregation.w_floor", 1.0)),
        lambda_c2v=float(get_cfg(cfg, "s1_aggregation.lambda_c2v", 1.0)),
        shoreline_support_mode=str(
            get_cfg(cfg, "s1_aggregation.shoreline_support_mode", "match_mask_occ")
        ),
        parallelize_scenes=False,
        scene_max_workers=1,
        verbose=settings.verbose,
    )


_WORKER_CONTEXT: dict[str, Any] | None = None


def _init_worker(context: dict[str, Any]) -> None:
    global _WORKER_CONTEXT
    occ, occ_profile = _read_raster(context["jrc_path"])
    with np.load(context["mask_path"], allow_pickle=False) as masks:
        area_mask = np.asarray(masks["area_mask"], dtype=bool)
        match_mask = np.asarray(masks["match_mask"], dtype=bool)
    if area_mask.shape != occ.shape or match_mask.shape != occ.shape:
        raise ValueError("Cached reservoir masks do not match aligned JRC shape")
    context = dict(context)
    context["occ"] = occ
    context["occ_profile"] = occ_profile
    context["area_mask"] = area_mask
    context["match_mask"] = match_mask
    context["hls_inventory"] = pd.DataFrame(context["hls_inventory"])
    context["settings"] = S1AggregationSettings(**context["settings"])
    context["shoreline_settings"] = AlgorithmSettings(**context["shoreline_settings"])
    _WORKER_CONTEXT = context


def _ice_target(date: pd.Timestamp, days: np.ndarray, values: np.ndarray) -> float:
    if len(days) == 0:
        return 0.0
    target = float(pd.Timestamp(date).toordinal())
    return float(np.interp(target, days, values, left=values[0], right=values[-1]))


def _aggregate_hls_window(
    date: pd.Timestamp,
    context: dict[str, Any],
) -> dict[str, Any]:
    settings: S1AggregationSettings = context["settings"]
    inventory: pd.DataFrame = context["hls_inventory"]
    match_mask = context["match_mask"]
    shape = match_mask.shape
    delta = (inventory["date"] - date).dt.days.abs()
    rows = inventory[delta.le(settings.hls_half_window_days)].copy()
    if "cloud_raw_pct" in rows:
        rows = rows[
            rows["cloud_raw_pct"].fillna(100.0).le(settings.hls_max_scene_cloud_pct)
        ]
    n_water = np.zeros(shape, dtype=np.uint16)
    n_land = np.zeros(shape, dtype=np.uint16)
    for row in rows.itertuples(index=False):
        arr, profile = _read_zip_raster(context["hls_zip"], row.member)
        _assert_same_grid(profile, context["occ_profile"], row.filename)
        n_water += (np.isin(arr, WATER_CODES) & match_mask).astype(np.uint16)
        n_land += (np.isin(arr, LAND_CODES) & match_mask).astype(np.uint16)
    n_clear = n_water + n_land
    fraction = np.divide(
        n_water,
        n_clear,
        out=np.full(shape, np.nan, dtype=np.float32),
        where=n_clear > 0,
    )
    enough = n_clear >= settings.hls_min_clear_obs
    return {
        "water_mask": enough & (fraction >= settings.hls_consensus_fraction),
        "land_mask": enough & (fraction <= 1.0 - settings.hls_consensus_fraction),
        "rows": rows,
    }


def _process_task(task: dict[str, Any]) -> dict[str, Any]:
    if _WORKER_CONTEXT is None:
        raise RuntimeError("S1 aggregation worker was not initialized")
    context = _WORKER_CONTEXT
    settings: S1AggregationSettings = context["settings"]
    output_path = Path(task["output_path"])
    if output_path.exists() and not settings.overwrite:
        return {
            "date": task["date"],
            "filename": task["filename"],
            "output_path": str(output_path),
            "status": "skipped_exists",
            "error": None,
        }

    raw_s1, profile = _read_zip_raster(context["s1_zip"], task["member"])
    _assert_same_grid(profile, context["occ_profile"], task["filename"])
    occ = context["occ"]
    area_mask = context["area_mask"]
    match_mask = context["match_mask"]
    valid_occ = np.isfinite(occ) & (occ >= 0) & (occ <= 100)
    reservoir_support = area_mask & valid_occ
    date = pd.Timestamp(task["date"]).normalize()
    target = _ice_target(date, context["ice_days"], context["ice_values"])
    ice_suspect = bool(target >= settings.ice_target_threshold)

    if ice_suspect:
        temporal_water = np.zeros(raw_s1.shape, dtype=bool)
        temporal_land = np.zeros(raw_s1.shape, dtype=bool)
        hls_rows = pd.DataFrame()
        prepared = raw_s1.copy()
    else:
        temporal = _aggregate_hls_window(date, context)
        temporal_water = temporal["water_mask"]
        temporal_land = temporal["land_mask"]
        hls_rows = temporal["rows"]
        prepared = raw_s1.copy()
        prepared[temporal_land] = LAND_VALUE
        prepared[temporal_water] = OPEN_WATER_VALUE

    theta, theta_coarse, score, note, support_mode = match_theta_hls_shoreline(
        prepared,
        occ,
        match_mask,
        pixel_size_m(profile),
        context["shoreline_settings"],
        area_mask=area_mask,
    )
    if theta is None:
        corrected = prepared.copy()
        water_clip = np.zeros(raw_s1.shape, dtype=bool)
        land_fill = np.zeros(raw_s1.shape, dtype=bool)
        land_threshold = np.nan
    else:
        corrected = fill_unknown_with_jrc(prepared, occ, int(theta), match_mask)
        low_occurrence = valid_occ & (
            occ < max(1, int(theta) - settings.jrc_water_clip_margin)
        )
        water_clip = np.isin(corrected, WATER_CODES) & low_occurrence & match_mask
        water_clip &= ~temporal_water
        corrected[water_clip] = LAND_VALUE
        if ice_suspect:
            corrected, land_fill, land_threshold = simple_jrc_land_fill(
                corrected,
                raw_s1,
                occ,
                match_mask,
                int(theta),
                offset=settings.ice_land_fill_offset,
            )
        else:
            land_fill = np.zeros(raw_s1.shape, dtype=bool)
            land_threshold = np.nan

    write_raster(output_path, corrected, profile)
    pixel_area = abs(float(profile["transform"].a) * float(profile["transform"].e)) / 1e6
    temporal_changed = (prepared != raw_s1) & match_mask
    total_changed = (corrected != raw_s1) & match_mask
    return {
        "date": date,
        "filename": task["filename"],
        "input_member": task["member"],
        "output_path": str(output_path),
        "ice_target": target,
        "ice_suspect": ice_suspect,
        "s1_role": "lake_surface_cap" if ice_suspect else "open_water",
        "temporal_applied": not ice_suspect,
        "hls_window_scene_count": len(hls_rows),
        "hls_window_dates": "|".join(
            pd.to_datetime(hls_rows["date"]).dt.strftime("%Y-%m-%d").tolist()
        )
        if len(hls_rows)
        else "",
        "temporal_changed_px": int(temporal_changed.sum()),
        "theta": theta,
        "theta_coarse": theta_coarse,
        "shoreline_score": score,
        "shoreline_note": note,
        "shoreline_support_mode": support_mode,
        "jrc_water_clipped_px": int(water_clip.sum()),
        "jrc_land_filled_px": int(land_fill.sum()),
        "land_fill_occurrence_threshold": land_threshold,
        "total_changed_px": int(total_changed.sum()),
        "raw_s1_area_km2": _water_area_km2(raw_s1, area_mask, pixel_area),
        "corrected_s1_area_km2": _water_area_km2(corrected, area_mask, pixel_area),
        "raw_s1_unknown_pct": _unknown_pct(raw_s1, reservoir_support),
        "corrected_s1_unknown_pct": _unknown_pct(corrected, reservoir_support),
        "status": "ok",
        "error": None,
    }


def replace_archive_folder(
    archive_path: str | Path,
    source_dir: str | Path,
    *,
    slug: str,
    folder: str = "dswx_agg",
    zip_mode: str = "stored",
    compresslevel: int | None = None,
    include_names: set[str] | None = None,
) -> Path:
    """Atomically replace one folder in a slug archive while preserving all others."""
    archive_path = Path(archive_path)
    source_dir = Path(source_dir)
    if not archive_path.exists():
        raise FileNotFoundError(f"S1 padded archive not found: {archive_path}")
    if not source_dir.exists():
        raise FileNotFoundError(f"S1 aggregate directory not found: {source_dir}")
    tmp_path = archive_path.with_name(f"{archive_path.stem}.agg-{os.getpid()}.tmp.zip")
    if tmp_path.exists():
        tmp_path.unlink()
    compression = zip_mode_to_constant(zip_mode)
    kwargs: dict[str, Any] = {"compression": compression, "allowZip64": True}
    if compression == zipfile.ZIP_DEFLATED and compresslevel is not None:
        kwargs["compresslevel"] = compresslevel
    try:
        with zipfile.ZipFile(archive_path, "r") as src, zipfile.ZipFile(
            tmp_path, "w", **kwargs
        ) as dst:
            for info in src.infolist():
                parts = Path(info.filename).parts
                is_target = folder in parts and (
                    parts[0] == slug or parts[0] == folder
                )
                if is_target:
                    continue
                if info.is_dir():
                    dst.writestr(info, b"")
                else:
                    with src.open(info, "r") as reader, dst.open(info, "w") as writer:
                        shutil.copyfileobj(reader, writer, length=1024 * 1024)
            for path in sorted(source_dir.glob("*.tif")):
                if include_names is not None and path.name not in include_names:
                    continue
                dst.write(path, arcname=f"{slug}/{folder}/{path.name}")
        tmp_path.replace(archive_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return archive_path


def build_s1_agg_for_slug(
    cfg: dict[str, Any],
    *,
    slug: str,
    lakes_gdf: gpd.GeoDataFrame,
    settings: S1AggregationSettings | None = None,
) -> pd.DataFrame:
    settings = settings or S1AggregationSettings.from_cfg(cfg)
    if settings.max_scenes is not None and settings.archive:
        raise ValueError(
            "A limited --max-scenes run cannot replace the production dswx_agg archive. "
            "Use --no-archive for a raster test."
        )
    row = get_reservoir_row(lakes_gdf, slug)
    slug = str(row["slug"])
    padded_root = Path(get_cfg(cfg, "paths.padded_archives_root"))
    # The HLS daily table (ice target, scene cloud) is read from, and diagnostics written to,
    # paths.hls_results_root; it defaults to results_root.
    results_root = Path(get_cfg(cfg, "paths.hls_results_root", None) or get_cfg(cfg, "paths.results_root"))
    mask_root = Path(get_cfg(cfg, "paths.mask_cache_root"))
    run_root = Path(get_cfg(cfg, "paths.run_root"))
    work_root = Path(
        get_cfg(cfg, "paths.s1_agg_work_root", run_root / "s1_aggregation")
    )
    hls_zip = padded_root / "opera-dswx-hls" / f"{slug}.zip"
    s1_zip = padded_root / "opera-dswx-s1" / f"{slug}.zip"
    jrc_path = Path(row["jrc_path"])
    mask_path = mask_root / slug / "reservoir_masks.npz"
    output_dir = work_root / slug / "dswx_agg"
    output_dir.mkdir(parents=True, exist_ok=True)
    slug_results = results_root / slug
    slug_results.mkdir(parents=True, exist_ok=True)
    diagnostics_name = (
        f"s1_agg_timeseries_test_{settings.max_scenes}.csv"
        if settings.max_scenes is not None
        else "s1_agg_timeseries.csv"
    )
    diagnostics_path = slug_results / diagnostics_name
    for path in (hls_zip, s1_zip, jrc_path, mask_path):
        if not path.exists():
            raise FileNotFoundError(path)

    scenes = _scene_table(results_root, slug)
    ice_days, ice_values = _ice_series(scenes, settings.require_ice_context)
    hls_inventory = _hls_inventory(hls_zip, scenes)
    if hls_inventory.empty:
        raise FileNotFoundError(f"No HLS dswx_pad rasters found in {hls_zip}")
    tasks = _s1_inventory(s1_zip, output_dir)
    if settings.max_scenes is not None:
        tasks = tasks[: settings.max_scenes]
    if not tasks:
        raise FileNotFoundError(f"No S1 dswx_pad rasters found in {s1_zip}")
    if settings.max_scenes is None and not settings.overwrite:
        expected_names = {Path(task["output_path"]).name for task in tasks}
        archived_names = {
            Path(member).name for member in _zip_members(s1_zip, "dswx_agg")
        }
        if expected_names.issubset(archived_names):
            if diagnostics_path.exists():
                existing = pd.read_csv(diagnostics_path)
                if "date" in existing:
                    existing["date"] = pd.to_datetime(existing["date"], errors="coerce")
                return existing
            return pd.DataFrame(
                [
                    {
                        "date": task["date"],
                        "filename": task["filename"],
                        "output_path": None,
                        "status": "skipped_complete_archive",
                        "error": None,
                    }
                    for task in tasks
                ]
            )

    context = {
        "jrc_path": str(jrc_path),
        "mask_path": str(mask_path),
        "hls_zip": str(hls_zip),
        "s1_zip": str(s1_zip),
        "hls_inventory": hls_inventory.to_dict(orient="records"),
        "ice_days": ice_days,
        "ice_values": ice_values,
        "settings": asdict(settings),
        "shoreline_settings": asdict(_shoreline_settings(cfg, settings)),
    }
    records: list[dict[str, Any]] = []
    if settings.n_workers > 1:
        with ProcessPoolExecutor(
            max_workers=settings.n_workers,
            initializer=_init_worker,
            initargs=(context,),
        ) as executor:
            futures = [executor.submit(_process_task, task) for task in tasks]
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"{slug} S1 dswx_agg",
            ):
                records.append(future.result())
    else:
        _init_worker(context)
        for task in tqdm(tasks, desc=f"{slug} S1 dswx_agg"):
            records.append(_process_task(task))

    output = pd.DataFrame(records).sort_values(["date", "filename"]).reset_index(drop=True)
    output.to_csv(diagnostics_path, index=False)
    write_table_metadata(diagnostics_path, cfg=cfg, reservoir_row=row, table=output, extra={"jrc_path": str(jrc_path)})

    if settings.archive:
        expected = {Path(task["output_path"]).name for task in tasks}
        available = {path.name for path in output_dir.glob("*.tif")}
        missing = sorted(expected - available)
        if missing:
            raise RuntimeError(
                f"Refusing to archive incomplete dswx_agg for {slug}; missing {len(missing)} raster(s)"
            )
        replace_archive_folder(
            s1_zip,
            output_dir,
            slug=slug,
            zip_mode=settings.zip_mode,
            compresslevel=settings.zip_compresslevel,
            include_names=expected,
        )
        archived = {Path(member).name for member in _zip_members(s1_zip, "dswx_agg")}
        missing_after_write = sorted(expected - archived)
        if missing_after_write:
            raise RuntimeError(
                f"S1 archive verification failed for {slug}; "
                f"missing {len(missing_after_write)} dswx_agg raster(s)"
            )
        if settings.cleanup_work_dir:
            shutil.rmtree(output_dir)
            if output_dir.parent.exists() and not any(output_dir.parent.iterdir()):
                output_dir.parent.rmdir()
    return output


def _parse_slug_file(path: str | None) -> list[str]:
    if not path:
        return []
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_s1_aggregation(cfg: dict[str, Any], args) -> dict[str, Path]:
    cfg.setdefault("runtime", {})
    cfg["runtime"]["verbose"] = bool(args.verbose)
    requested = list(args.slug or []) + _parse_slug_file(args.slug_file)
    lakes = load_grand_reservoirs(
        cfg,
        selected_reservoirs=requested or None,
        verbose=bool(args.verbose),
    )
    slugs = (
        [resolve_slug(lakes, value) for value in requested]
        if requested
        else lakes["slug"].dropna().astype(str).tolist()
    )
    if args.limit and args.limit > 0:
        slugs = slugs[: args.limit]

    settings = S1AggregationSettings.from_cfg(cfg)
    if args.max_scenes and args.max_scenes > 0:
        settings.max_scenes = int(args.max_scenes)
    if args.overwrite:
        settings.overwrite = True
    if args.no_archive:
        settings.archive = False
        settings.cleanup_work_dir = False
    if args.keep_work:
        settings.cleanup_work_dir = False

    rows = []
    for slug in slugs:
        started = time.perf_counter()
        if settings.verbose:
            print(f"{slug}: S1 dswx_agg generation starting", flush=True)
        try:
            table = build_s1_agg_for_slug(
                cfg,
                slug=slug,
                lakes_gdf=lakes,
                settings=settings,
            )
            rows.append(
                {
                    "slug": slug,
                    "status": "ok",
                    "n_scenes": len(table),
                    "n_ice": int(table.get("ice_suspect", pd.Series(dtype=bool)).sum()),
                    "n_errors": int(table.get("error", pd.Series(dtype=object)).notna().sum()),
                    "elapsed_seconds": time.perf_counter() - started,
                    "error": None,
                }
            )
            if settings.verbose:
                print(
                    f"{slug}: S1 dswx_agg generation ended, "
                    f"wrote {len(table)} scene(s), took {time.perf_counter() - started:.1f}s",
                    flush=True,
                )
        except Exception as exc:
            rows.append(
                {
                    "slug": slug,
                    "status": "failed",
                    "n_scenes": 0,
                    "n_ice": 0,
                    "n_errors": 1,
                    "elapsed_seconds": time.perf_counter() - started,
                    "error": str(exc),
                }
            )
            if settings.verbose:
                print(
                    f"{slug}: S1 dswx_agg generation failed after "
                    f"{time.perf_counter() - started:.1f}s: {exc}",
                    flush=True,
                )
            if not bool(get_cfg(cfg, "batch.continue_on_error", True)):
                raise
    results_root = Path(get_cfg(cfg, "paths.hls_results_root", None) or get_cfg(cfg, "paths.results_root"))
    batch_root = results_root / "_s1_agg_batches"
    batch_root.mkdir(parents=True, exist_ok=True)
    label = Path(args.slug_file).stem if args.slug_file else f"pid_{os.getpid()}"
    summary_path = batch_root / f"s1_agg_summary_{label}.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    return {"summary_csv": summary_path}
