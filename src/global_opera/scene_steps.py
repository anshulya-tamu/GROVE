"""Per-scene processing steps for the daily pipeline.

A scene runs through two configurable step lists (``algorithm.prepare_steps``
and ``algorithm.correct_steps``). The "tmp" metrics are taken after the
prepare steps and the "corr" metrics after the correct steps. Each step reads
and replaces ``state.cls`` (never modifying arrays in place) and records its
diagnostics in ``state.record``.

To add an alternative algorithm, write a class with a ``name`` and a
``__call__(state, ctx)``, add it to ``STEP_REGISTRY``, and list its name in the
config. The output table keeps the same columns whatever steps run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Protocol

import numpy as np
import pandas as pd

from .core.grid import assert_same_grid
from .core.jrc_fill import fill_unknown_with_jrc, filter_s1_with_jrc_iou
from .core.masks import apply_occ_zero_as_land
from .core.shoreline import match_theta_hls_shoreline, shoreline_match_diagnostics
from .core.temporal_fill import temporal_fill_unknowns
from .ice_correction import IceContext, IceSettings, apply_simple_ice_correction
from .raster_io import read_raster

if TYPE_CHECKING:
    from .shoreline_timeseries import AlgorithmSettings

SHORELINE_DIAGNOSTIC_KEYS = ("v2c_m", "c2v_m", "chamfer_m", "chamfer_px", "perimeter_ratio", "perimeter_penalty", "score",
                             "n_vis_scored", "n_cand_scored", "n_vis_total", "n_cand_total")
DEFAULT_PREPARE_STEPS = ("ice.lowess_budget", "temporal.neighbor_fill")
DEFAULT_CORRECT_STEPS = ("shoreline.chamfer", "fill.jrc_theta")
NO_TEMPORAL_STATS = {
    "temporal_fill_pixels": 0,
    "temporal_fill_water_pixels": 0,
    "temporal_fill_land_pixels": 0,
    "temporal_land_rescue_pixels": 0,
}


@dataclass
class SceneContext:
    """Inputs shared by every scene of a reservoir."""

    df_all: pd.DataFrame
    occ: np.ndarray
    occ_prof: dict[str, Any]
    temporal_cache: dict[tuple[str, bool], np.ndarray]
    settings: AlgorithmSettings
    ice_context: IceContext | None = None
    ice_settings: IceSettings | None = None


@dataclass
class SceneState:
    """One scene as it moves through the steps."""

    row: pd.Series
    cls: np.ndarray
    area_mask: np.ndarray
    match_mask: np.ndarray
    pix_m: float
    raw_cloud: float
    record: dict[str, Any] = field(default_factory=dict)


class SceneStep(Protocol):
    name: str

    def __call__(self, state: SceneState, ctx: SceneContext) -> None: ...


def prepare_neighbor_for_temporal_fill(
    row: pd.Series,
    occ: np.ndarray,
    occ_prof: dict[str, Any],
    match_mask: np.ndarray,
    temporal_cache: dict[tuple[str, bool], np.ndarray],
    settings: AlgorithmSettings,
) -> np.ndarray:
    key = (str(row["filepath"]), settings.use_s1_iou_filter)
    if key in temporal_cache:
        return temporal_cache[key]

    cls_arr, cls_prof = read_raster(row["filepath"])
    assert_same_grid(cls_prof, occ_prof, "neighbor_scene", "jrc_occ")
    cls_arr = apply_occ_zero_as_land(cls_arr, occ, match_mask, settings)

    if row["product"] == "dswx-s1" and settings.use_s1_iou_filter:
        cls_use, _, _, _, _ = filter_s1_with_jrc_iou(cls_arr, occ, match_mask, settings)
    else:
        cls_use = cls_arr.copy()

    temporal_cache[key] = cls_use
    return cls_use


class IceLowessBudgetStep:
    """ERA5-gated LOWESS ice target; fills cloud pixels as ice (HLS scenes, ice-active reservoirs)."""

    name = "ice.lowess_budget"

    def __call__(self, state: SceneState, ctx: SceneContext) -> None:
        row = state.row
        if not (
            row["product"] == "dswx-hls"
            and ctx.ice_settings is not None
            and ctx.ice_context is not None
            and ctx.ice_context.active
        ):
            return
        cls_work = state.cls
        ice_neighbor_cache: dict[str, np.ndarray] = {str(row["filepath"]): cls_work}

        def read_ice_neighbor(neighbor_row: pd.Series) -> np.ndarray:
            key = str(neighbor_row["filepath"])
            if key not in ice_neighbor_cache:
                neighbor_arr, neighbor_prof = read_raster(neighbor_row["filepath"])
                assert_same_grid(neighbor_prof, ctx.occ_prof, "ice_neighbor_scene", "jrc_occ")
                ice_neighbor_cache[key] = apply_occ_zero_as_land(neighbor_arr, ctx.occ, state.match_mask, ctx.settings)
            return ice_neighbor_cache[key]

        state.cls, ice_diag = apply_simple_ice_correction(
            cls_center=cls_work,
            row=row,
            df_all=ctx.df_all,
            area_mask=state.area_mask,
            occ=ctx.occ,
            context=ctx.ice_context,
            settings=ctx.ice_settings,
            read_neighbor_array=read_ice_neighbor,
        )
        state.record["ice_diag"] = ice_diag


def land_rescue_allowed(cls_arr: np.ndarray, occ: np.ndarray, match_mask: np.ndarray, settings) -> np.ndarray | None:
    """Which target-scene land pixels the temporal step may turn into water (see AlgorithmSettings.land_rescue_mode)."""
    mode = str(getattr(settings, "land_rescue_mode", "all")).lower()
    if mode == "all":
        return None
    if mode == "off":
        return np.zeros(cls_arr.shape, dtype=bool)
    if mode != "constrained":
        raise ValueError(f"land_rescue_mode must be all, constrained or off, not {mode!r}")
    from .core.masks import decode_masks, jrc_valid_mask
    from .core.morphology import binary_dilate

    _, _, water_any, _, _, unknown, _ = decode_masks(cls_arr, match_mask)
    near = binary_dilate(water_any | unknown, int(settings.land_rescue_dilate_px))
    return near & jrc_valid_mask(occ) & (occ >= int(settings.land_rescue_min_occ))


class TemporalNeighborFillStep:
    """Fill cloud/unknown pixels from scenes within +/- window_days/2 (when cloud >= min_cloud_pct_to_agg)."""

    name = "temporal.neighbor_fill"

    def __call__(self, state: SceneState, ctx: SceneContext) -> None:
        settings = ctx.settings
        if state.raw_cloud < settings.min_cloud_pct_to_agg:
            return
        row = state.row

        def read_neighbor(neighbor_row: pd.Series) -> np.ndarray:
            return prepare_neighbor_for_temporal_fill(
                neighbor_row, ctx.occ, ctx.occ_prof, state.match_mask, ctx.temporal_cache, settings
            )

        state.cls, used_dates, tstats = temporal_fill_unknowns(
            cls_center=state.cls,
            center_date=row["date"],
            center_filepath=row["filepath"],
            df_window=ctx.df_all,
            match_mask=state.match_mask,
            settings=settings,
            read_neighbor=read_neighbor,
            rescue_allowed=land_rescue_allowed(state.cls, ctx.occ, state.match_mask, settings),
        )
        state.record.update(tstats)
        state.record["used_dates"] = used_dates
        state.record["did_temporal_fill"] = True


class ShorelineChamferStep:
    """Pick the JRC occurrence threshold theta whose shoreline best matches the visible shoreline."""

    name = "shoreline.chamfer"

    def __call__(self, state: SceneState, ctx: SceneContext) -> None:
        theta, theta_coarse, match_metric, note, support_mode_used = match_theta_hls_shoreline(
            state.cls,
            ctx.occ,
            state.match_mask,
            state.pix_m,
            ctx.settings,
            area_mask=state.area_mask,
        )
        state.record.update(
            {
                "theta": theta,
                "theta_coarse": theta_coarse,
                "match_metric_name": "chamfer_score",
                "match_metric_value": match_metric,
                "note": note,
                "shoreline_support_mode_used": support_mode_used,
            }
        )
        if getattr(ctx.settings, "record_shoreline_diagnostics", False):
            parts = {}
            if theta is not None:
                parts = shoreline_match_diagnostics(state.cls, ctx.occ, state.match_mask, state.pix_m, ctx.settings,
                                                    int(theta), support_mode_used, area_mask=state.area_mask)
            state.record["shoreline_diagnostics"] = {f"shoreline_{k}": v for k, v in parts.items()} or {
                f"shoreline_{k}": np.nan for k in SHORELINE_DIAGNOSTIC_KEYS}


class JrcThetaFillStep:
    """Fill remaining unknown pixels from JRC occurrence at theta (when cloud >= min_cloud_pct_to_correct)."""

    name = "fill.jrc_theta"

    def __call__(self, state: SceneState, ctx: SceneContext) -> None:
        theta = state.record.get("theta")
        if (theta is not None) and (state.raw_cloud >= ctx.settings.min_cloud_pct_to_correct):
            state.cls = fill_unknown_with_jrc(state.cls, ctx.occ, theta, state.match_mask)
            state.record["did_jrc_fill"] = True


STEP_REGISTRY: dict[str, Callable[[], SceneStep]] = {
    step.name: step
    for step in (IceLowessBudgetStep, TemporalNeighborFillStep, ShorelineChamferStep, JrcThetaFillStep)
}


def build_steps(names: list[str] | tuple[str, ...]) -> list[SceneStep]:
    unknown = [n for n in names if n not in STEP_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown scene step(s) {unknown}; registered: {sorted(STEP_REGISTRY)}")
    return [STEP_REGISTRY[n]() for n in names]


def initial_hls_record(row: pd.Series) -> dict[str, Any]:
    """Record values for a scene before any step runs (what a skipped step leaves behind)."""
    return {
        "used_dates": [row["date"].strftime("%Y-%m-%d")],
        **NO_TEMPORAL_STATS,
        "did_temporal_fill": False,
        "did_jrc_fill": False,
        "theta": None,
        "theta_coarse": None,
        "match_metric_name": "chamfer_score",
        "match_metric_value": float("nan"),
        "note": "shoreline_step_not_run",
        "shoreline_support_mode_used": None,
    }


def run_steps(steps: list[SceneStep], state: SceneState, ctx: SceneContext) -> None:
    for step in steps:
        step(state, ctx)

