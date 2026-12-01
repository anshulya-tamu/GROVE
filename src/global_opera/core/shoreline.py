"""Shoreline matching: choose the JRC occurrence threshold whose shoreline best matches the visible one."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

from .masks import decode_masks, jrc_valid_mask, valid_raster_support_mask
from .morphology import binary_dilate, binary_open_close, filter_support_components, remove_small_components, smooth_binary

if TYPE_CHECKING:
    from ..shoreline_timeseries import AlgorithmSettings


def hls_support_masks(
    cls_arr: np.ndarray,
    occ: np.ndarray,
    match_mask: np.ndarray,
    settings: AlgorithmSettings,
    area_mask: np.ndarray | None = None,
) -> list[tuple[str, np.ndarray]]:
    named_masks: list[tuple[str, np.ndarray]] = []
    seen: set[str] = set()

    def add(name: str, mask: np.ndarray) -> None:
        if name in seen:
            return
        seen.add(name)
        mask = filter_support_components(mask, area_mask, settings.shoreline_support_component_mode)
        named_masks.append((name, mask.astype(bool)))

    mode = settings.shoreline_support_mode
    if mode == "match_mask_occ":
        add("match_mask_occ", match_mask & jrc_valid_mask(occ) & (occ >= settings.min_occ_support))
    elif mode == "valid_raster":
        add("valid_raster", valid_raster_support_mask(cls_arr))
    elif mode == "fallback_to_valid_raster":
        add("match_mask_occ", match_mask & jrc_valid_mask(occ) & (occ >= settings.min_occ_support))
        add("valid_raster", valid_raster_support_mask(cls_arr))
    else:
        raise ValueError(f"Unknown shoreline_support_mode: {mode}")

    return named_masks


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    sw = float(np.sum(weights))
    return float("inf") if sw <= 0 else float(np.sum(values * weights) / sw)


def occ_weight_map(occ: np.ndarray, *, gamma: float, w_floor: float) -> np.ndarray:
    occf = np.clip(occ.astype(np.float32), 0, 100)
    weight = ((101.0 - occf) / 100.0) ** float(gamma)
    return np.maximum(weight, float(w_floor)).astype(np.float32)


def distance_to_shore_m(shore_bool: np.ndarray, pix_m: float) -> np.ndarray:
    return ndimage.distance_transform_edt(~shore_bool).astype(np.float32) * float(pix_m)


def shoreline_water_land_masks(
    cls_arr: np.ndarray,
    work_mask: np.ndarray,
    settings: AlgorithmSettings,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    open_water, _, water_any, _, land, _, clear = decode_masks(cls_arr, work_mask)
    water_mode = str(settings.shoreline_water_mode).strip().lower()
    if water_mode in {"open", "open_only", "open-water-only"}:
        water_for_shore = open_water
    elif water_mode in {"any", "water_any", "open_plus_partial"}:
        water_for_shore = water_any
    else:
        raise ValueError(f"Unknown shoreline_water_mode: {settings.shoreline_water_mode}")
    water_sm = smooth_binary(water_for_shore & clear, settings.smooth_px)
    land_sm = smooth_binary(land & clear, settings.smooth_px)
    water_sm = remove_small_components(water_sm, settings.shoreline_min_water_component_px)
    land_sm = remove_small_components(land_sm, settings.shoreline_min_land_component_px)
    return water_sm & work_mask, land_sm & work_mask, clear & work_mask


def visible_shoreline(cls_arr: np.ndarray, work_mask: np.ndarray, settings: AlgorithmSettings) -> np.ndarray:
    water_sm, land_sm, _ = shoreline_water_land_masks(cls_arr, work_mask, settings)
    return (water_sm & binary_dilate(land_sm, settings.dilate_px) & work_mask).astype(bool)


def shoreline_visibility_ring(
    cls_arr: np.ndarray,
    work_mask: np.ndarray,
    settings: AlgorithmSettings,
) -> np.ndarray | None:
    radius_px = int(settings.shoreline_visibility_ring_px or 0)
    if radius_px <= 0:
        return None
    water_sm, land_sm, clear = shoreline_water_land_masks(cls_arr, work_mask, settings)
    return (binary_dilate(water_sm, radius_px) & binary_dilate(land_sm, radius_px) & clear & work_mask).astype(bool)


def candidate_shoreline_from_occ(occ: np.ndarray, theta: int, support_mask: np.ndarray, settings: AlgorithmSettings) -> np.ndarray:
    valid_occ = jrc_valid_mask(occ)
    water = valid_occ & (occ >= int(theta)) & support_mask
    water = binary_open_close(water, settings.shoreline_candidate_morph_px) & support_mask & valid_occ
    land = support_mask & (~water)
    return (water & binary_dilate(land, settings.dilate_px)).astype(bool)


def resolve_candidate_corridor_px(
    settings: AlgorithmSettings,
    *,
    area_mask: np.ndarray | None = None,
    support_mask: np.ndarray | None = None,
    vis_shore: np.ndarray | None = None,
) -> int:
    raw = settings.shoreline_candidate_corridor_px

    if isinstance(raw, str):
        value = raw.strip().lower()
        if value in {"", "auto", "dynamic", "scale"}:
            basis = area_mask if area_mask is not None and int(area_mask.sum()) > 0 else support_mask
            if basis is None or int(basis.sum()) == 0:
                basis = vis_shore
            basis_px = int(basis.sum()) if basis is not None else 0
            if basis_px <= 0:
                return 10
            eq_radius_px = float(np.sqrt(basis_px / np.pi))
            return int(np.clip(round(0.05 * eq_radius_px), 10, 80))
        if value in {"0", "none", "off", "false", "no"}:
            return 0
        radius_px = int(float(value))
    else:
        radius_px = int(raw)

    if radius_px <= 0:
        return 0
    return max(10, radius_px)


def visible_shoreline_corridor(vis_shore: np.ndarray, radius_px: int) -> np.ndarray | None:
    radius_px = int(radius_px)
    if radius_px <= 0:
        return None
    return binary_dilate(vis_shore, radius_px)


def chamfer_components(
    vis_shore: np.ndarray,
    cand_shore: np.ndarray,
    pix_m: float,
    wmap: np.ndarray,
    settings: AlgorithmSettings,
    vis_scoring_mask: np.ndarray | None = None,
    candidate_scoring_mask: np.ndarray | None = None,
) -> dict:
    """Parts of the shoreline score: v2c / c2v (m), geometric chamfer (m), perimeter ratio and penalty, total."""
    if vis_scoring_mask is not None:
        vis_shore = vis_shore & vis_scoring_mask
    if candidate_scoring_mask is not None:
        cand_shore = cand_shore & candidate_scoring_mask

    n_vis, n_cand = int(vis_shore.sum()), int(cand_shore.sum())
    out = {"v2c_m": np.nan, "c2v_m": np.nan, "chamfer_m": np.nan, "perimeter_ratio": np.nan,
           "perimeter_penalty": 0.0, "score": float("inf"), "n_vis_scored": n_vis, "n_cand_scored": n_cand}
    if n_vis == 0 or n_cand == 0:
        return out

    dt_to_cand = distance_to_shore_m(cand_shore, pix_m)
    v2c = weighted_mean(dt_to_cand[vis_shore], wmap[vis_shore])

    dt_to_vis = distance_to_shore_m(vis_shore, pix_m)
    c2v = weighted_mean(dt_to_vis[cand_shore], wmap[cand_shore])
    lambda_c2v = float(settings.lambda_c2v)
    score = (v2c + lambda_c2v * c2v) / max(1.0 + lambda_c2v, 1e-6)
    out.update({"v2c_m": float(v2c), "c2v_m": float(c2v), "chamfer_m": float(score)})

    penalty_weight = float(settings.shoreline_perimeter_penalty_weight or 0.0)
    rho = n_cand / max(n_vis, 1)
    out["perimeter_ratio"] = float(rho)
    if penalty_weight > 0:
        perimeter_penalty = penalty_weight * abs(np.log(rho)) if rho > 0 else penalty_weight * 10.0
        score += perimeter_penalty
        out["perimeter_penalty"] = float(perimeter_penalty)
    out["score"] = float(score)
    return out


def symmetric_chamfer_score(
    vis_shore: np.ndarray,
    cand_shore: np.ndarray,
    pix_m: float,
    wmap: np.ndarray,
    settings: AlgorithmSettings,
    vis_scoring_mask: np.ndarray | None = None,
    candidate_scoring_mask: np.ndarray | None = None,
) -> float:
    return chamfer_components(
        vis_shore, cand_shore, pix_m, wmap, settings,
        vis_scoring_mask=vis_scoring_mask, candidate_scoring_mask=candidate_scoring_mask,
    )["score"]


def match_theta_hls_shoreline(
    cls_arr: np.ndarray,
    occ: np.ndarray,
    match_mask: np.ndarray,
    pix_m: float,
    settings: AlgorithmSettings,
    area_mask: np.ndarray | None = None,
):
    wmap = occ_weight_map(occ, gamma=settings.gamma, w_floor=settings.w_floor)

    for support_name, support in hls_support_masks(cls_arr, occ, match_mask, settings, area_mask=area_mask):
        vis_shore = visible_shoreline(cls_arr, support, settings)
        if int(vis_shore.sum()) == 0:
            continue

        coarse_scores = []
        coarse_grid = settings.thr_coarse or list(range(5, 96, 5))
        visibility_mask = shoreline_visibility_ring(cls_arr, support, settings)
        if visibility_mask is not None:
            vis_scoring_mask = visibility_mask
            candidate_scoring_mask = visibility_mask
        else:
            corridor_px = resolve_candidate_corridor_px(
                settings,
                area_mask=area_mask,
                support_mask=support,
                vis_shore=vis_shore,
            )
            vis_scoring_mask = None
            candidate_scoring_mask = visible_shoreline_corridor(vis_shore, corridor_px)
        for th in coarse_grid:
            cand = candidate_shoreline_from_occ(occ, int(th), support, settings)
            coarse_scores.append(
                symmetric_chamfer_score(
                    vis_shore,
                    cand,
                    pix_m,
                    wmap,
                    settings,
                    vis_scoring_mask=vis_scoring_mask,
                    candidate_scoring_mask=candidate_scoring_mask,
                )
            )

        theta_coarse = int(coarse_grid[int(np.argmin(coarse_scores))])
        fine_grid = list(
            range(
                max(1, theta_coarse - settings.fine_half),
                min(99, theta_coarse + settings.fine_half) + 1,
                settings.fine_step,
            )
        )

        fine_scores = []
        for th in fine_grid:
            cand = candidate_shoreline_from_occ(occ, int(th), support, settings)
            fine_scores.append(
                symmetric_chamfer_score(
                    vis_shore,
                    cand,
                    pix_m,
                    wmap,
                    settings,
                    vis_scoring_mask=vis_scoring_mask,
                    candidate_scoring_mask=candidate_scoring_mask,
                )
            )

        best_idx = int(np.argmin(fine_scores))
        theta = int(fine_grid[best_idx])
        best_score = float(fine_scores[best_idx])
        return theta, theta_coarse, best_score, "ok", support_name

    return None, None, float("nan"), "no_visible_shoreline", None


def shoreline_match_diagnostics(
    cls_arr: np.ndarray,
    occ: np.ndarray,
    match_mask: np.ndarray,
    pix_m: float,
    settings: AlgorithmSettings,
    theta: int,
    support_name: str,
    area_mask: np.ndarray | None = None,
) -> dict:
    """Score components at the selected threshold, with the same support and scoring masks as the search."""
    wmap = occ_weight_map(occ, gamma=settings.gamma, w_floor=settings.w_floor)
    support = dict(hls_support_masks(cls_arr, occ, match_mask, settings, area_mask=area_mask)).get(support_name)
    if support is None:
        return {}
    vis_shore = visible_shoreline(cls_arr, support, settings)
    visibility_mask = shoreline_visibility_ring(cls_arr, support, settings)
    if visibility_mask is not None:
        vis_scoring_mask = candidate_scoring_mask = visibility_mask
    else:
        corridor_px = resolve_candidate_corridor_px(settings, area_mask=area_mask, support_mask=support, vis_shore=vis_shore)
        vis_scoring_mask, candidate_scoring_mask = None, visible_shoreline_corridor(vis_shore, corridor_px)
    cand = candidate_shoreline_from_occ(occ, int(theta), support, settings)
    parts = chamfer_components(vis_shore, cand, pix_m, wmap, settings,
                               vis_scoring_mask=vis_scoring_mask, candidate_scoring_mask=candidate_scoring_mask)
    parts["chamfer_px"] = parts["chamfer_m"] / pix_m if np.isfinite(parts["chamfer_m"]) else np.nan
    parts["n_vis_total"] = int(vis_shore.sum())
    parts["n_cand_total"] = int(cand.sum())
    return parts
