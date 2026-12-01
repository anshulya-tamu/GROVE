"""Daily area time series of one reservoir: scene inventory, ice context, and the scene-by-scene cloud correction."""

from __future__ import annotations

from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from datetime import datetime
import shutil
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from tqdm.auto import tqdm

from .config import get_cfg, settings_from_cfg
from .constants import (  # noqa: F401  (class codes re-exported)
    CLOUD_SHADOW_VALUE,
    ICE_CODES,
    LAND_CODES,
    LAND_VALUE,
    NODATA_VALUE,
    OCEAN_MASK_VALUE,
    OPEN_WATER_VALUE,
    PARTIAL_WATER_VALUE,
    SNOW_ICE_VALUE,
    UNKNOWN_CODES,
    WATER_CODES,
)
from .core.grid import (  # noqa: F401  (re-exported)
    assert_same_grid,
    pixel_area_m2,
    pixel_size_m,
    build_reservoir_masks,
)
from .core.masks import (  # noqa: F401  (re-exported)
    jrc_valid_mask,
    jrc_water_mask,
    decode_masks,
    cloud_pct,
    ice_area_km2,
    ice_to_unknown,
    apply_occ_zero_as_land,
    cloud_stats_mask,
    valid_raster_support_mask,
    area_km2,
)
from .core.morphology import (  # noqa: F401  (re-exported)
    binary_dilate,
    circular_footprint,
    binary_open_close,
    smooth_binary,
    remove_small_components,
    filter_support_components,
)
from .core.shoreline import (  # noqa: F401  (re-exported)
    hls_support_masks,
    weighted_mean,
    occ_weight_map,
    distance_to_shore_m,
    shoreline_water_land_masks,
    visible_shoreline,
    shoreline_visibility_ring,
    candidate_shoreline_from_occ,
    resolve_candidate_corridor_px,
    visible_shoreline_corridor,
    symmetric_chamfer_score,
    match_theta_hls_shoreline,
)
from .core.temporal_fill import temporal_fill_unknowns
from .core.jrc_fill import (  # noqa: F401  (re-exported)
    fill_unknown_with_jrc,
    iou_score,
    best_jrc_threshold_iou,
    filter_s1_with_jrc_iou,
)
from .ice_correction import (
    IceContext,
    IceSettings,
    apply_simple_ice_correction,
    default_ice_diagnostics,
    inactive_ice_context,
    load_era5_ice_proxy_for_slug,
    make_ice_context,
    opera_winter_ice_p90,
    raw_ice_metrics_for_array,
    read_candidate_slugs,
    should_activate_ice,
)
from .preprocess import slug_work_dir, zip_slug_dir
from .provenance import write_table_metadata
from .raster_io import read_raster, write_raster  # noqa: F401  (re-exported)
from .scene_steps import (  # noqa: F401  (prepare_neighbor_for_temporal_fill re-exported)
    DEFAULT_CORRECT_STEPS,
    DEFAULT_PREPARE_STEPS,
    NO_TEMPORAL_STATS,
    SceneContext,
    SceneState,
    build_steps,
    initial_hls_record,
    prepare_neighbor_for_temporal_fill,
    run_steps,
)
from .reservoirs import get_reservoir_row


@dataclass
class AlgorithmSettings:
    include_hls: bool = True
    include_s1: bool = True
    s1_scene_dir: str = "dswx_agg"
    process_s1_like_hls: bool = True
    date_start: str | None = None
    date_end: str | None = None
    max_scenes: int | None = None
    match_buffer_deg: float = 0.01
    partial_water_weight: float = 0.5
    use_s1_in_hls_temporal_fill: bool = True
    window_days: float = 10.0
    min_cloud_pct_to_agg: float = 2.5
    min_clear_obs: int = 1
    water_frac_thr: float = 0.10
    img_weight_floor: float = 0.025
    temporal_fill_mode: str = "maxwater"
    maxwater_min_water_obs: int = 1
    allow_land_rescue: bool = True
    # "all": any target-scene land pixel can be re-assigned to water by the neighbours (original behaviour);
    # "constrained": only land within land_rescue_dilate_px of water/unresolved pixels and with JRC occurrence
    # >= land_rescue_min_occ; "off": observed land is never changed.
    land_rescue_mode: str = "all"
    land_rescue_dilate_px: int = 2
    land_rescue_min_occ: int = 10
    # Pixels with JRC occurrence 0 are forced to land, except within this many pixels of JRC > 0 (0 = force all).
    jrc_zero_land_buffer_px: int = 0
    # Add shoreline-score components (distance in pixels, perimeter ratio, shoreline sizes) to the scene table.
    record_shoreline_diagnostics: bool = False
    thr_coarse: list[int] | None = None
    fine_half: int = 5
    fine_step: int = 1
    min_occ_support: int = 1
    smooth_px: int = 1
    dilate_px: int = 1
    shoreline_water_mode: str = "any"
    shoreline_min_water_component_px: int = 0
    shoreline_min_land_component_px: int = 0
    shoreline_support_component_mode: str = "all"
    shoreline_visibility_ring_px: int = 0
    shoreline_candidate_corridor_px: int | str = "auto"
    shoreline_candidate_morph_px: int = 0
    shoreline_perimeter_penalty_weight: float = 0.0
    gamma: float = 1.0
    w_floor: float = 0.01
    lambda_c2v: float = 2.0
    min_cloud_pct_to_correct: float = 1.0
    use_s1_iou_filter: bool = False
    s1_keep_dilate_px: int = 1
    save_corrected_rasters: bool = True
    zip_corrected_rasters: bool = False
    cleanup_corrected_raster_dir: bool = True
    corrected_raster_zip_mode: str = "stored"
    corrected_raster_zip_compresslevel: int | None = None
    save_scene_table: bool = True
    scene_max_workers: int = 1
    parallelize_scenes: bool = False
    verbose: bool = False
    debug: bool = False
    skip_scene_errors: bool = True
    force_jrc_zero_land: bool = True
    cloud_occ_support_only: bool = True
    cloud_pct_mode: str = "support"
    save_temporal_debug_rasters: bool = False
    shoreline_support_mode: str = "fallback_to_valid_raster"
    # Per-scene step lists (see scene_steps.STEP_REGISTRY); tmp metrics are taken between them.
    prepare_steps: list[str] = field(default_factory=lambda: list(DEFAULT_PREPARE_STEPS))
    correct_steps: list[str] = field(default_factory=lambda: list(DEFAULT_CORRECT_STEPS))
    mask_cache_root: str | None = None
    require_mask_cache: bool = False

    # Fields read from other sections (paths.*), not from algorithm.*
    CONFIG_EXTERNAL = frozenset({"mask_cache_root", "require_mask_cache"})

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> "AlgorithmSettings":
        coarse = get_cfg(cfg, "algorithm.thr_coarse", None)
        if coarse is None:
            coarse = list(range(5, 96, 5))
        return settings_from_cfg(
            cls,
            cfg,
            "algorithm",
            special={
                "thr_coarse": [int(x) for x in coarse],
                "verbose": bool(get_cfg(cfg, "runtime.verbose", False) or get_cfg(cfg, "algorithm.verbose", False)),
                "debug": bool(get_cfg(cfg, "runtime.debug", False) or get_cfg(cfg, "algorithm.debug", False)),
                "save_temporal_debug_rasters": bool(
                    get_cfg(cfg, "algorithm.save_temporal_debug_rasters", False) or get_cfg(cfg, "runtime.debug", False)
                ),
                "mask_cache_root": get_cfg(cfg, "paths.mask_cache_root", None),
                "require_mask_cache": bool(get_cfg(cfg, "paths.require_mask_cache", False)),
            },
        )


def log_message(log_path: Path, message: str, *, verbose: bool = False) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now().isoformat()} | {message}"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    if verbose:
        print(message, flush=True)


@contextmanager
def timed_log(log_path: Path, label: str, *, verbose: bool = False):
    t0 = time.perf_counter()
    log_message(log_path, f"{label} starting", verbose=verbose)
    try:
        yield
    finally:
        log_message(log_path, f"{label} ended, took {time.perf_counter() - t0:.1f}s", verbose=verbose)


def reservoir_mask_cache_path(mask_cache_root: str | Path, slug: str) -> Path:
    return Path(mask_cache_root) / str(slug) / "reservoir_masks.npz"


def _profile_transform6(profile: dict[str, Any]) -> np.ndarray:
    transform = profile["transform"]
    return np.array([transform.a, transform.b, transform.c, transform.d, transform.e, transform.f], dtype=np.float64)


def write_reservoir_mask_cache(
    mask_cache_root: str | Path,
    slug: str,
    area_mask: np.ndarray,
    match_mask: np.ndarray,
    raster_profile: dict[str, Any],
    buffer_deg: float,
) -> Path:
    cache_path = reservoir_mask_cache_path(mask_cache_root, slug)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        area_mask=area_mask.astype(np.uint8),
        match_mask=match_mask.astype(np.uint8),
        height=np.array(int(raster_profile["height"]), dtype=np.int64),
        width=np.array(int(raster_profile["width"]), dtype=np.int64),
        crs=np.array(str(raster_profile["crs"])),
        transform=_profile_transform6(raster_profile),
        match_buffer_deg=np.array(float(buffer_deg), dtype=np.float64),
    )
    return cache_path


def _read_reservoir_mask_cache(
    mask_cache_root: str | Path,
    slug: str,
    raster_profile: dict[str, Any],
    buffer_deg: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    cache_path = reservoir_mask_cache_path(mask_cache_root, slug)
    if not cache_path.exists():
        return None

    with np.load(cache_path, allow_pickle=False) as data:
        height = int(data["height"])
        width = int(data["width"])
        crs = str(data["crs"])
        transform = np.asarray(data["transform"], dtype=np.float64)
        cached_buffer = float(data["match_buffer_deg"])
        expected_shape = (int(raster_profile["height"]), int(raster_profile["width"]))
        expected_transform = _profile_transform6(raster_profile)

        if (height, width) != expected_shape:
            return None
        if crs != str(raster_profile["crs"]):
            return None
        if not np.allclose(transform, expected_transform, rtol=0.0, atol=1e-9):
            return None
        if not np.isclose(cached_buffer, float(buffer_deg), rtol=0.0, atol=1e-12):
            return None

        area_mask = np.asarray(data["area_mask"], dtype=bool)
        match_mask = np.asarray(data["match_mask"], dtype=bool)
    return area_mask, match_mask


def get_reservoir_masks(
    slug: str,
    res_geom_4326,
    raster_profile: dict[str, Any],
    settings: AlgorithmSettings,
) -> tuple[np.ndarray, np.ndarray]:
    if settings.mask_cache_root:
        cached = _read_reservoir_mask_cache(
            settings.mask_cache_root,
            slug,
            raster_profile,
            settings.match_buffer_deg,
        )
        if cached is not None:
            return cached
        if settings.require_mask_cache:
            raise FileNotFoundError(
                "Missing or incompatible cached reservoir masks for "
                f"{slug}: {reservoir_mask_cache_path(settings.mask_cache_root, slug)}"
            )

    return build_reservoir_masks(res_geom_4326, raster_profile, settings.match_buffer_deg)


def should_treat_ice_as_unknown(ice_context: IceContext | None, ice_settings: IceSettings | None) -> bool:
    return bool(
        ice_settings is not None
        and ice_settings.treat_inactive_ice_as_unknown
        and ice_context is not None
        and ice_context.enabled
        and not ice_context.active
    )


def temporal_debug_raster_path(results_root: Path, slug: str, product: str, filename: str) -> Path:
    return results_root / slug / "debug_rasters" / "temporal_aggregated" / product / filename.replace(".tif", "_tmp.tif")


def scene_error_record(row: pd.Series, error: Exception | str) -> dict[str, Any]:
    ice_diag = default_ice_diagnostics(None, row.get("date"))
    return {
        "date": row["date"],
        "product": row["product"],
        "filename": row["filename"],
        "filepath": row["filepath"],
        "water_raw_km2": np.nan,
        "water_tmp_km2": np.nan,
        "water_corr_km2": np.nan,
        "area_raw_km2": np.nan,
        "area_tmp_km2": np.nan,
        "area_corr_km2": np.nan,
        "ice_raw_km2": np.nan,
        "ice_tmp_km2": np.nan,
        "ice_corr_km2": np.nan,
        "surface_area_raw_km2": np.nan,
        "surface_area_tmp_km2": np.nan,
        "surface_area_corr_km2": np.nan,
        "cloud_raw_pct": np.nan,
        "cloud_tmp_pct": np.nan,
        "cloud_corr_pct": np.nan,
        "did_temporal_fill": False,
        "did_jrc_fill": False,
        "used_dates": None,
        "temporal_fill_pixels": 0,
        "temporal_fill_water_pixels": 0,
        "temporal_fill_land_pixels": 0,
        "temporal_land_rescue_pixels": 0,
        "theta": np.nan,
        "theta_coarse": np.nan,
        "match_metric_name": None,
        "match_metric_value": np.nan,
        "shoreline_support_mode_used": None,
        "note": "scene_error",
        "corrected_raster_path": None,
        "temporal_raster_path": None,
        "error": str(error),
        **ice_diag,
    }


def temporal_fill_unknowns_hls_mixed(
    cls_center: np.ndarray,
    center_date: pd.Timestamp,
    center_filepath: str,
    df_window: pd.DataFrame,
    occ: np.ndarray,
    occ_prof: dict[str, Any],
    match_mask: np.ndarray,
    temporal_cache: dict[tuple[str, bool], np.ndarray],
    settings: AlgorithmSettings,
):
    """Backward-compatible wrapper around core.temporal_fill.temporal_fill_unknowns."""

    def read_neighbor(neighbor: pd.Series) -> np.ndarray:
        return prepare_neighbor_for_temporal_fill(neighbor, occ, occ_prof, match_mask, temporal_cache, settings)

    return temporal_fill_unknowns(
        cls_center=cls_center,
        center_date=center_date,
        center_filepath=center_filepath,
        df_window=df_window,
        match_mask=match_mask,
        settings=settings,
        read_neighbor=read_neighbor,
    )


def corrected_raster_path(results_root: Path, slug: str, product: str, filename: str) -> Path:
    return results_root / slug / "corrected_rasters" / product / filename.replace(".tif", "_corr.tif")


def corrected_raster_archive_path(results_root: Path, slug: str) -> Path:
    return results_root / slug / "corrected_rasters.zip"


def corrected_raster_archive_member_path(results_root: Path, slug: str, raster_path: str | Path | None) -> str | None:
    if raster_path is None or (isinstance(raster_path, float) and np.isnan(raster_path)):
        return None
    raster = Path(raster_path)
    base_dir = results_root / slug / "corrected_rasters"
    try:
        rel = raster.relative_to(base_dir)
    except ValueError:
        return None
    return str(Path("corrected_rasters") / rel).replace("\\", "/")


def archive_corrected_rasters(
    results_root: Path,
    slug: str,
    *,
    zip_mode: str = "stored",
    compresslevel: int | None = None,
    remove_dir: bool = True,
) -> Path | None:
    corrected_dir = results_root / slug / "corrected_rasters"
    if not corrected_dir.exists():
        return None

    archive_path = corrected_raster_archive_path(results_root, slug)
    zip_slug_dir(
        corrected_dir,
        archive_path,
        zip_mode=zip_mode,
        compresslevel=compresslevel,
        overwrite=True,
    )
    if remove_dir:
        shutil.rmtree(corrected_dir)
    return archive_path


def build_scene_inventory(slug: str, run_root: str | Path, settings: AlgorithmSettings) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    if settings.include_hls:
        hls_dir = slug_work_dir(run_root, "hls", slug) / "dswx_pad"
        if hls_dir.exists():
            for fp in sorted(hls_dir.glob("*_pad.tif")):
                dt = pd.to_datetime(fp.stem.split("_")[0], format="%Y-%m-%d", errors="coerce")
                rows.append({"date": dt, "filepath": str(fp), "filename": fp.name, "product": "dswx-hls"})

    if settings.include_s1:
        s1_dir = slug_work_dir(run_root, "s1", slug) / settings.s1_scene_dir
        if s1_dir.exists():
            for fp in sorted(s1_dir.glob("*.tif")):
                dt = pd.to_datetime(fp.stem.split("_")[0], format="%Y-%m-%d", errors="coerce")
                rows.append({"date": dt, "filepath": str(fp), "filename": fp.name, "product": "dswx-s1"})

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["date", "filepath", "filename", "product"])

    df = df.dropna(subset=["date"]).sort_values(["date", "product", "filename"]).reset_index(drop=True)
    if settings.date_start is not None:
        df = df[df["date"] >= pd.to_datetime(settings.date_start)]
    if settings.date_end is not None:
        df = df[df["date"] <= pd.to_datetime(settings.date_end)]
    if settings.max_scenes is not None:
        df = df.head(int(settings.max_scenes)).copy()
    return df.reset_index(drop=True)


def build_ice_context_for_slug(
    *,
    slug: str,
    df_all: pd.DataFrame,
    occ: np.ndarray,
    occ_prof: dict[str, Any],
    reservoir_geom_4326,
    settings: AlgorithmSettings,
    ice_settings: IceSettings,
    log_path: Path,
    static_masks: tuple[np.ndarray, np.ndarray] | None = None,
    source_id: Any = None,
) -> IceContext:
    if not ice_settings.enabled:
        return inactive_ice_context(slug, enabled=False, reason="disabled")

    if ice_settings.candidate_slugs_file_is_exclusive:
        if ice_settings.candidate_slugs_file and not Path(ice_settings.candidate_slugs_file).exists():
            raise FileNotFoundError(f"Configured ice candidate_slugs_file does not exist: {ice_settings.candidate_slugs_file}")
        candidates = read_candidate_slugs(ice_settings)
        if slug not in candidates:
            return inactive_ice_context(slug, enabled=True, reason="not_in_ice_candidate_slugs_file")

    hls_df = df_all[df_all["product"] == "dswx-hls"].copy()
    if hls_df.empty:
        return inactive_ice_context(slug, enabled=True, reason="no_hls_scenes")

    try:
        with timed_log(log_path, "Ice prepass ERA5 loading", verbose=settings.verbose):
            df_ice = load_era5_ice_proxy_for_slug(slug, ice_settings, source_id=source_id)
        log_message(
            log_path,
            f"Ice prepass: loaded ERA5 proxy rows={len(df_ice)}",
            verbose=settings.verbose,
        )
    except Exception as exc:
        df_ice = pd.DataFrame()
        log_message(
            log_path,
            f"Ice prepass: ERA5 unavailable ({exc})",
            verbose=settings.verbose,
        )

    active, reason = should_activate_ice(slug, df_ice, ice_settings)
    if not active and not ice_settings.auto_use_raw_screen:
        return inactive_ice_context(slug, enabled=True, reason=reason, df_ice=df_ice)

    first_arr, first_prof = read_raster(hls_df.iloc[0]["filepath"])
    assert_same_grid(first_prof, occ_prof, "first_hls_scene", "jrc_occ")
    if static_masks is None:
        area_mask, match_mask = get_reservoir_masks(slug, reservoir_geom_4326, first_prof, settings)
    else:
        area_mask, match_mask = static_masks
    px_area = pixel_area_m2(first_prof)

    raw_rows: list[dict[str, Any]] = []
    with timed_log(log_path, f"Ice prepass raw HLS scan ({len(hls_df)} scenes)", verbose=settings.verbose):
        for _, scene_row in tqdm(hls_df.iterrows(), total=len(hls_df), desc=f"{slug} ice prepass"):
            cls_arr, cls_prof = read_raster(scene_row["filepath"])
            assert_same_grid(cls_prof, occ_prof, "ice_prepass_scene", "jrc_occ")
            cls_work = apply_occ_zero_as_land(cls_arr, occ, match_mask, settings)
            raw_rows.append(
                raw_ice_metrics_for_array(
                    cls_work,
                    date=scene_row["date"],
                    product=scene_row["product"],
                    filename=scene_row["filename"],
                    filepath=scene_row["filepath"],
                    area_mask=area_mask,
                    occ=occ,
                    px_area_m2=px_area,
                )
            )
    raw_metrics = pd.DataFrame(raw_rows).sort_values(["date", "filename"]).reset_index(drop=True)

    if active and ice_settings.opera_winter_ice_p90_min > 0:
        latitude = float(reservoir_geom_4326.representative_point().y)
        p90 = opera_winter_ice_p90(raw_metrics, latitude, ice_settings.opera_winter_max_cloud)
        log_message(log_path, f"Ice OPERA winter check: p90 ice fraction {p90:.3f} (min {ice_settings.opera_winter_ice_p90_min})", verbose=settings.verbose)
        if not (p90 >= ice_settings.opera_winter_ice_p90_min):
            return inactive_ice_context(slug, enabled=True, reason=f"opera_no_winter_ice_p90={p90:.3f}", df_ice=df_ice)

    if not active:
        active, reason = should_activate_ice(slug, df_ice, ice_settings, raw_screen=raw_metrics)
    if not active:
        return inactive_ice_context(slug, enabled=True, reason=reason, df_ice=df_ice)

    with timed_log(log_path, "Ice LOWESS context building", verbose=settings.verbose):
        context = make_ice_context(slug, df_ice, raw_metrics, ice_settings, reason=reason)
    if context.active:
        max_raw_ice = float(pd.to_numeric(raw_metrics["ice_fraction_of_support"], errors="coerce").max(skipna=True))
        max_target = float(
            pd.to_numeric(context.lowess_curve["opera_lowess_ice_fraction_target"], errors="coerce").max(skipna=True)
        )
        log_message(
            log_path,
            f"Ice prepass active: reason={context.reason} raw_anchor_rows={len(raw_metrics)} max_raw_ice={max_raw_ice:.3f} max_lowess_target={max_target:.3f}",
            verbose=settings.verbose,
        )
    return context


def process_scene(
    row: pd.Series,
    df_all: pd.DataFrame,
    occ: np.ndarray,
    occ_prof: dict[str, Any],
    reservoir_geom_4326,
    slug: str,
    temporal_cache: dict[tuple[str, bool], np.ndarray],
    settings: AlgorithmSettings,
    results_root: Path,
    ice_context: IceContext | None = None,
    ice_settings: IceSettings | None = None,
    static_masks: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    cls_raw, cls_prof = read_raster(row["filepath"])
    assert_same_grid(cls_prof, occ_prof, "scene", "jrc_occ")

    if static_masks is None:
        area_mask, match_mask = get_reservoir_masks(slug, reservoir_geom_4326, cls_prof, settings)
    else:
        area_mask, match_mask = static_masks
    cloud_mask = cloud_stats_mask(area_mask, occ, settings)
    cls_work = apply_occ_zero_as_land(cls_raw, occ, match_mask, settings)
    inactive_ice_as_unknown = should_treat_ice_as_unknown(ice_context, ice_settings)
    if inactive_ice_as_unknown:
        cls_work = ice_to_unknown(cls_work, match_mask)
    px_area = pixel_area_m2(cls_prof)
    pix_m = pixel_size_m(cls_prof)
    raw_area = area_km2(cls_work, area_mask, px_area, settings.partial_water_weight)
    raw_ice = ice_area_km2(cls_work, area_mask, px_area)
    raw_surface_area = raw_area + raw_ice
    raw_cloud = cloud_pct(cls_work, cloud_mask, settings)
    tmp_raster = None
    ice_diag = default_ice_diagnostics(ice_context, row["date"])
    shoreline_diag: dict[str, Any] = {}

    process_with_hls_workflow = (
        row["product"] == "dswx-hls"
        or (row["product"] == "dswx-s1" and settings.process_s1_like_hls)
    )
    if process_with_hls_workflow:
        ctx = SceneContext(
            df_all=df_all,
            occ=occ,
            occ_prof=occ_prof,
            temporal_cache=temporal_cache,
            settings=settings,
            ice_context=ice_context,
            ice_settings=ice_settings,
        )
        state = SceneState(
            row=row,
            cls=cls_work,
            area_mask=area_mask,
            match_mask=match_mask,
            pix_m=pix_m,
            raw_cloud=raw_cloud,
            record=initial_hls_record(row),
        )
        run_steps(build_steps(settings.prepare_steps), state, ctx)
        cls_tmp = state.cls
        tmp_cloud = cloud_pct(cls_tmp, cloud_mask, settings)
        tmp_area = area_km2(cls_tmp, area_mask, px_area, settings.partial_water_weight)
        tmp_ice = ice_area_km2(cls_tmp, area_mask, px_area)
        run_steps(build_steps(settings.correct_steps), state, ctx)
        cls_corr = state.cls

        rec = state.record
        ice_diag = rec.get("ice_diag", ice_diag)
        shoreline_diag = rec.get("shoreline_diagnostics", {})
        used_dates = rec["used_dates"]
        tstats = {k: rec[k] for k in NO_TEMPORAL_STATS}
        did_temporal_fill = rec["did_temporal_fill"]
        did_jrc_fill = rec["did_jrc_fill"]
        theta, theta_coarse = rec["theta"], rec["theta_coarse"]
        match_metric_name, match_metric = rec["match_metric_name"], rec["match_metric_value"]
        note, support_mode_used = rec["note"], rec["shoreline_support_mode_used"]

        if settings.save_temporal_debug_rasters:
            tmp_raster = temporal_debug_raster_path(results_root, slug, row["product"], row["filename"])
            write_raster(tmp_raster, cls_tmp, cls_prof)
    elif row["product"] == "dswx-s1":
        if settings.use_s1_iou_filter:
            cls_corr, theta, theta_coarse, match_metric, note = filter_s1_with_jrc_iou(cls_work, occ, match_mask, settings)
        else:
            cls_corr = cls_work.copy()
            theta = None
            theta_coarse = None
            match_metric = float("nan")
            note = "raw_s1_no_iou_filter"
        used_dates = [row["date"].strftime("%Y-%m-%d")]
        tstats = dict(NO_TEMPORAL_STATS)
        did_temporal_fill = False
        did_jrc_fill = False
        tmp_cloud = raw_cloud
        tmp_area = raw_area
        tmp_ice = raw_ice
        match_metric_name = "iou"
        support_mode_used = None
    else:
        raise ValueError(f"Unknown product: {row['product']}")

    corr_area = area_km2(cls_corr, area_mask, px_area, settings.partial_water_weight)
    corr_ice = ice_area_km2(cls_corr, area_mask, px_area)
    corr_surface_area = corr_area + corr_ice
    corr_cloud = cloud_pct(cls_corr, cloud_mask, settings)

    out_raster = None
    if settings.save_corrected_rasters:
        out_raster = corrected_raster_path(results_root, slug, row["product"], row["filename"])
        write_raster(out_raster, cls_corr, cls_prof)

    return {
        "date": row["date"],
        "product": row["product"],
        "filename": row["filename"],
        "filepath": row["filepath"],
        "water_raw_km2": raw_area,
        "water_tmp_km2": tmp_area,
        "water_corr_km2": corr_area,
        "area_raw_km2": raw_area,
        "area_tmp_km2": tmp_area,
        "area_corr_km2": corr_area,
        "ice_raw_km2": raw_ice,
        "ice_tmp_km2": tmp_ice,
        "ice_corr_km2": corr_ice,
        "surface_area_raw_km2": raw_surface_area,
        "surface_area_tmp_km2": tmp_area + tmp_ice,
        "surface_area_corr_km2": corr_surface_area,
        "cloud_raw_pct": raw_cloud,
        "cloud_tmp_pct": tmp_cloud,
        "cloud_corr_pct": corr_cloud,
        "inactive_ice_as_unknown": inactive_ice_as_unknown,
        "did_temporal_fill": did_temporal_fill,
        "did_jrc_fill": did_jrc_fill,
        "used_dates": "|".join(used_dates),
        "temporal_fill_pixels": tstats["temporal_fill_pixels"],
        "temporal_fill_water_pixels": tstats["temporal_fill_water_pixels"],
        "temporal_fill_land_pixels": tstats["temporal_fill_land_pixels"],
        "temporal_land_rescue_pixels": tstats["temporal_land_rescue_pixels"],
        "theta": theta,
        "theta_coarse": theta_coarse,
        "match_metric_name": match_metric_name,
        "match_metric_value": match_metric,
        "shoreline_support_mode_used": support_mode_used,
        "note": note,
        "corrected_raster_path": str(out_raster) if out_raster is not None else None,
        "temporal_raster_path": str(tmp_raster) if tmp_raster is not None else None,
        "error": None,
        **ice_diag,
        **shoreline_diag,
    }


_SCENE_WORKER_CONTEXT: dict[str, Any] | None = None


def _init_scene_worker(
    df_all_dicts,
    occ_path_str,
    reservoir_geom_wkb,
    slug,
    settings_dict,
    ice_settings_dict,
    ice_context,
    results_root_str,
):
    """Load static per-reservoir inputs once per worker process."""
    global _SCENE_WORKER_CONTEXT
    occ, occ_prof = read_raster(occ_path_str)
    settings = AlgorithmSettings(**settings_dict)
    reservoir_geom_4326 = gpd.GeoSeries.from_wkb([reservoir_geom_wkb], crs="EPSG:4326").iloc[0]
    static_masks = get_reservoir_masks(slug, reservoir_geom_4326, occ_prof, settings)
    _SCENE_WORKER_CONTEXT = {
        "df_all": pd.DataFrame(df_all_dicts),
        "occ": occ,
        "occ_prof": occ_prof,
        "reservoir_geom_4326": reservoir_geom_4326,
        "slug": slug,
        "settings": settings,
        "ice_settings": IceSettings(**ice_settings_dict),
        "ice_context": ice_context,
        "results_root": Path(results_root_str),
        "static_masks": static_masks,
    }


def _process_scene_worker(row_dict):
    if _SCENE_WORKER_CONTEXT is None:
        raise RuntimeError("Scene worker context was not initialized.")
    row = pd.Series(row_dict)
    ctx = _SCENE_WORKER_CONTEXT
    try:
        return process_scene(
            row=row,
            df_all=ctx["df_all"],
            occ=ctx["occ"],
            occ_prof=ctx["occ_prof"],
            reservoir_geom_4326=ctx["reservoir_geom_4326"],
            slug=ctx["slug"],
            temporal_cache={},
            settings=ctx["settings"],
            results_root=ctx["results_root"],
            ice_context=ctx["ice_context"],
            ice_settings=ctx["ice_settings"],
            static_masks=ctx["static_masks"],
        )
    except Exception as exc:
        return scene_error_record(row, exc)


def run_slug_timeseries(
    cfg: dict[str, Any],
    *,
    slug: str,
    lakes_gdf: gpd.GeoDataFrame,
    run_root: str | Path | None = None,
    results_root: str | Path | None = None,
) -> tuple[pd.DataFrame, str]:
    settings = AlgorithmSettings.from_cfg(cfg)
    ice_settings = IceSettings.from_cfg(cfg)
    base_run_root = Path(run_root or get_cfg(cfg, "paths.run_root"))
    base_results_root = Path(results_root or get_cfg(cfg, "paths.results_root"))
    base_results_root.mkdir(parents=True, exist_ok=True)

    row = get_reservoir_row(lakes_gdf, slug)
    slug = str(row["slug"])
    slug_dir = base_results_root / slug
    slug_dir.mkdir(parents=True, exist_ok=True)
    log_path = slug_dir / "run.log"

    reservoir_name = str(row.get("reservoir_name") or row.get("RES_NAME") or row.get("DAM_NAME") or slug)
    reservoir_geom_4326 = row.geometry
    occ_path = Path(row["jrc_path"])
    if not occ_path.exists():
        raise FileNotFoundError(f"Missing JRC occurrence raster: {occ_path}")

    with timed_log(log_path, "Scene inventory building", verbose=settings.verbose):
        df_all = build_scene_inventory(slug, base_run_root, settings)
    if df_all.empty:
        raise FileNotFoundError(f"No padded HLS/S1 scenes found for slug: {slug}")

    with timed_log(log_path, "JRC raster loading", verbose=settings.verbose):
        occ, occ_prof = read_raster(occ_path)
    with timed_log(log_path, "Static reservoir mask loading", verbose=settings.verbose):
        static_masks = get_reservoir_masks(slug, reservoir_geom_4326, occ_prof, settings)
    log_message(
        log_path,
        f"Loaded inventory for slug={slug}: n_scenes={len(df_all)} n_hls={(df_all['product'] == 'dswx-hls').sum()} n_s1={(df_all['product'] == 'dswx-s1').sum()}",
        verbose=settings.verbose,
    )
    log_message(
        log_path,
        f"Using JRC raster {occ_path}",
        verbose=settings.verbose,
    )
    with timed_log(log_path, "Ice correction context building", verbose=settings.verbose):
        ice_context = build_ice_context_for_slug(
            slug=slug,
            df_all=df_all,
            occ=occ,
            occ_prof=occ_prof,
            reservoir_geom_4326=reservoir_geom_4326,
            settings=settings,
            ice_settings=ice_settings,
            log_path=log_path,
            static_masks=static_masks,
            source_id=row.get("source_id"),
        )
    log_message(
        log_path,
        f"Ice correction context: enabled={ice_context.enabled} active={ice_context.active} reason={ice_context.reason}",
        verbose=settings.verbose,
    )

    if settings.parallelize_scenes and settings.scene_max_workers > 1:
        df_all_dicts = df_all.to_dict(orient="records")
        reservoir_geom_wkb = reservoir_geom_4326.wkb
        tasks = [scene_row.to_dict() for _, scene_row in df_all.iterrows()]
        records: list[dict[str, Any]] = []
        with timed_log(log_path, f"Parallel scene processing ({len(tasks)} scenes, {settings.scene_max_workers} workers)", verbose=settings.verbose):
            with ProcessPoolExecutor(
                max_workers=settings.scene_max_workers,
                initializer=_init_scene_worker,
                initargs=(
                    df_all_dicts,
                    str(occ_path),
                    reservoir_geom_wkb,
                    slug,
                    asdict(settings),
                    asdict(ice_settings),
                    ice_context,
                    str(base_results_root),
                ),
            ) as ex:
                futures = [ex.submit(_process_scene_worker, task) for task in tasks]
                for fut in tqdm(as_completed(futures), total=len(futures), desc=f"{slug} scenes"):
                    rec = fut.result()
                    if rec.get("error"):
                        log_message(
                            log_path,
                            f"Scene skipped date={rec.get('date')} product={rec.get('product')} file={rec.get('filename')} error={rec.get('error')}",
                            verbose=settings.verbose,
                        )
                        if settings.skip_scene_errors:
                            records.append(rec)
                            continue
                        raise RuntimeError(str(rec["error"]))
                    log_message(
                        log_path,
                        f"Scene complete date={rec.get('date')} product={rec.get('product')} file={rec.get('filename')} raw_cloud={rec.get('cloud_raw_pct')} did_temporal_fill={rec.get('did_temporal_fill')} did_jrc_fill={rec.get('did_jrc_fill')}",
                        verbose=settings.verbose,
                    )
                    records.append(rec)
    else:
        records = []
        temporal_cache: dict[tuple[str, bool], np.ndarray] = {}
        with timed_log(log_path, f"Serial scene processing ({len(df_all)} scenes)", verbose=settings.verbose):
            for _, scene_row in tqdm(df_all.iterrows(), total=len(df_all), desc=slug):
                log_message(
                    log_path,
                    f"Processing scene date={scene_row['date']} product={scene_row['product']} file={scene_row['filename']}",
                    verbose=settings.verbose,
                )
                try:
                    rec = process_scene(
                        row=scene_row,
                        df_all=df_all,
                        occ=occ,
                        occ_prof=occ_prof,
                        reservoir_geom_4326=reservoir_geom_4326,
                        slug=slug,
                        temporal_cache=temporal_cache,
                        settings=settings,
                        results_root=base_results_root,
                        ice_context=ice_context,
                        ice_settings=ice_settings,
                        static_masks=static_masks,
                    )
                    log_message(
                        log_path,
                        f"Scene complete date={rec.get('date')} product={rec.get('product')} file={rec.get('filename')} raw_cloud={rec.get('cloud_raw_pct')} did_temporal_fill={rec.get('did_temporal_fill')} did_jrc_fill={rec.get('did_jrc_fill')} note={rec.get('note')}",
                        verbose=settings.verbose,
                    )
                    records.append(rec)
                except Exception as exc:
                    log_message(
                        log_path,
                        f"Scene skipped date={scene_row['date']} product={scene_row['product']} file={scene_row['filename']} error={exc}",
                        verbose=settings.verbose,
                    )
                    if settings.skip_scene_errors:
                        records.append(scene_error_record(scene_row, exc))
                        continue
                    raise

    out_df = pd.DataFrame(records).sort_values(["date", "product", "filename"]).reset_index(drop=True)
    archive_path = None
    if settings.save_corrected_rasters and settings.zip_corrected_rasters:
        with timed_log(log_path, "Corrected raster archiving", verbose=settings.verbose):
            archive_path = archive_corrected_rasters(
                base_results_root,
                slug,
                zip_mode=settings.corrected_raster_zip_mode,
                compresslevel=settings.corrected_raster_zip_compresslevel,
                remove_dir=settings.cleanup_corrected_raster_dir,
            )
        if archive_path is not None:
            out_df["corrected_raster_archive_path"] = str(archive_path)
            out_df["corrected_raster_archive_member"] = out_df["corrected_raster_path"].apply(
                lambda path: corrected_raster_archive_member_path(base_results_root, slug, path)
            )
            log_message(
                log_path,
                f"Archived corrected rasters to {archive_path} cleanup_dir={settings.cleanup_corrected_raster_dir}",
                verbose=settings.verbose,
            )
    if settings.save_scene_table:
        with timed_log(log_path, "Scene table writing", verbose=settings.verbose):
            out_df.to_csv(slug_dir / "scene_timeseries.csv", index=False)
            write_table_metadata(
                slug_dir / "scene_timeseries.csv",
                cfg=cfg,
                reservoir_row=row,
                table=out_df,
                extra={"jrc_path": str(occ_path), "ice": {"active": ice_context.active, "reason": ice_context.reason}},
            )
    scene_error_count = int(out_df["error"].notna().sum()) if ("error" in out_df.columns) else 0
    log_message(
        log_path,
        f"Finished slug={slug}: rows={len(out_df)} scene_errors={scene_error_count}",
        verbose=settings.verbose,
    )
    return out_df, reservoir_name
