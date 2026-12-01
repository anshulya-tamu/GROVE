"""Binary morphology helpers used by shoreline extraction."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def binary_dilate(mask: np.ndarray, radius_px: int = 1) -> np.ndarray:
    if radius_px <= 0:
        return mask.astype(bool)
    kernel = np.ones((2 * radius_px + 1, 2 * radius_px + 1), dtype=bool)
    return ndimage.binary_dilation(mask.astype(bool), structure=kernel)


def circular_footprint(radius_px: int) -> np.ndarray:
    radius_px = int(radius_px)
    if radius_px <= 0:
        return np.ones((1, 1), dtype=bool)
    y, x = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    return (x * x + y * y) <= radius_px * radius_px


def binary_open_close(mask: np.ndarray, radius_px: int = 0) -> np.ndarray:
    radius_px = int(radius_px)
    if radius_px <= 0:
        return mask.astype(bool)
    structure = circular_footprint(radius_px)
    opened = ndimage.binary_opening(mask.astype(bool), structure=structure)
    return ndimage.binary_closing(opened, structure=structure)


def smooth_binary(mask: np.ndarray, radius_px: int = 1) -> np.ndarray:
    if radius_px <= 0:
        return mask.astype(bool)
    kernel = 2 * radius_px + 1
    return ndimage.median_filter(mask.astype(np.uint8), size=(kernel, kernel)).astype(bool)


def remove_small_components(mask: np.ndarray, min_pixels: int = 0) -> np.ndarray:
    """Drop connected components smaller than min_pixels."""
    mask = mask.astype(bool)
    min_pixels = int(min_pixels)
    if min_pixels <= 1 or int(mask.sum()) == 0:
        return mask

    labels, n_labels = ndimage.label(mask)
    if n_labels == 0:
        return mask

    counts = np.bincount(labels.ravel())
    keep = counts >= min_pixels
    keep[0] = False
    return keep[labels]


def filter_support_components(
    support: np.ndarray,
    area_mask: np.ndarray | None,
    mode: str,
) -> np.ndarray:
    """Keep only the relevant connected component(s) of a shoreline support mask."""
    support = support.astype(bool)
    mode = str(mode or "all").strip().lower()
    if mode in {"all", "none"} or int(support.sum()) == 0:
        return support

    labels, n_labels = ndimage.label(support)
    if n_labels <= 1:
        return support

    counts = np.bincount(labels.ravel())
    counts[0] = 0

    if mode == "largest":
        keep_labels = [int(np.argmax(counts))]
    elif mode in {"intersects_area_mask", "intersects_reservoir"}:
        if area_mask is None:
            return support
        keep_labels = [int(x) for x in np.unique(labels[area_mask & support]) if int(x) != 0]
    elif mode in {"largest_intersecting_area_mask", "largest_intersecting_reservoir"}:
        if area_mask is None:
            return support
        overlap_counts = np.bincount(labels[area_mask & support].ravel(), minlength=len(counts))
        overlap_counts[0] = 0
        keep_labels = [int(np.argmax(overlap_counts))] if int(overlap_counts.max()) > 0 else []
    else:
        raise ValueError(f"Unknown shoreline_support_component_mode: {mode}")

    if not keep_labels:
        return support
    return np.isin(labels, keep_labels)
