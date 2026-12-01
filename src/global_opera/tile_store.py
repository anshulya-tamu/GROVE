"""Tile store: each raw OPERA granule stored once, indexed per reservoir.

Layout under ``paths.tile_store_root`` (default ``${data_dir}/opera/tiles``)::

    <root>/<product>/<MGRS tile>/<granule file name>      raw granules (e.g. ...B01_WTR.tif)
    <root>/<product>/index/<slug>.txt                     granule file names used by a reservoir

``product`` is ``dswx-hls`` or ``dswx-s1``. Neighbouring reservoirs that share a tile share
the stored files. The download step fills the store; preprocessing reads a reservoir's
granules with :func:`raw_paths_for_slug`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from .config import get_cfg

PRODUCTS = {"hls": "dswx-hls", "s1": "dswx-s1"}
TILE_RE = re.compile(r"_T(\d{2}[A-Z]{3})_")
GRANULE_RE = re.compile(r"OPERA_L3_DSWx-(HLS|S1)_(T\d{2}[A-Z]{3})_(\d{8}T\d{6})Z_(\d{8}T\d{6})Z_(\w+?)_30_v(\d+)\.(\d+)")


class TileStoreError(RuntimeError):
    pass


def tile_store_root(cfg: dict[str, Any]) -> Path:
    root = get_cfg(cfg, "paths.tile_store_root", None)
    if root is None:
        data_dir = get_cfg(cfg, "paths.data_dir", None)
        if data_dir is None:
            raise TileStoreError("Set paths.tile_store_root (or use ${data_dir} so paths.data_dir is known)")
        root = Path(data_dir) / "opera" / "tiles"
    return Path(root)


def tile_of(filename: str) -> str:
    match = TILE_RE.search(filename)
    if match is None:
        raise TileStoreError(f"No MGRS tile id in granule name: {filename}")
    return "T" + match.group(1)


def granule_info(filename: str) -> dict[str, Any] | None:
    """Tile, acquisition time, production time, sensor and product version from an OPERA DSWx file name."""
    m = GRANULE_RE.search(Path(filename).name)
    if m is None:
        return None
    return {"product": m.group(1), "tile": m.group(2), "acquired": m.group(3), "produced": m.group(4),
            "sensor": m.group(5), "version": (int(m.group(6)), int(m.group(7)))}


def latest_versions(files: list) -> list:
    """One granule per acquisition (tile, acquisition time, sensor): the highest product version, then the latest
    production time. OPERA reprocesses acquisitions, so a tile can hold several granules of the same observation;
    mosaicking all of them would let file-name order decide which one is used. Names that do not parse are kept."""
    best: dict[tuple, tuple] = {}
    unparsed = set()
    for i, f in enumerate(files):
        info = granule_info(str(f))
        if info is None:
            unparsed.add(i)
            continue
        key = (info["tile"], info["acquired"], info["sensor"])
        rank = (info["version"], info["produced"])
        if key not in best or rank > best[key][0]:
            best[key] = (rank, i)
    chosen = unparsed | {i for _, i in best.values()}
    return [f for i, f in enumerate(files) if i in chosen]


def granule_path(root: Path, product: str, filename: str) -> Path:
    return Path(root) / PRODUCTS[product] / tile_of(filename) / filename


def index_path(root: Path, product: str, slug: str) -> Path:
    return Path(root) / PRODUCTS[product] / "index" / f"{slug}.txt"


def write_index(root: Path, product: str, slug: str, names: list[str]) -> Path:
    path = index_path(root, product, slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text("".join(f"{n}\n" for n in sorted(names)), encoding="utf-8")
    tmp.replace(path)
    return path


def read_index(root: str | Path, product: str, slug: str) -> list[str]:
    path = index_path(Path(root), product, slug)
    if not path.exists():
        raise TileStoreError(f"No tile-store index for {slug} ({product}): {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def raw_paths_for_slug(root: str | Path, product: str, slug: str, *, check: bool = True) -> list[Path]:
    """Stored granule paths for a reservoir, ordered by file name (the order preprocessing expects)."""
    paths = [granule_path(Path(root), product, name) for name in read_index(root, product, slug)]
    paths.sort(key=lambda p: p.name)
    if check:
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise TileStoreError(f"{len(missing)} granule(s) listed for {slug} are not in the store, e.g. {missing[0]}")
    return paths
