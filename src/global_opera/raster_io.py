"""Single-band raster read/write helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio


def read_raster(path: str | Path):
    with rasterio.open(path) as src:
        arr = src.read(1)
        prof = src.profile.copy()
    return arr, prof


def write_raster(path: str | Path, arr: np.ndarray, profile: dict[str, Any]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prof = profile.copy()
    with rasterio.open(out_path, "w", **prof) as dst:
        dst.write(arr.astype(prof["dtype"]), 1)
