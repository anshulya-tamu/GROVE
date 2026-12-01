"""Preprocessing: same-date OPERA tiles mosaicked, clipped and padded onto each reservoir's fixed 30 m grid."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import re
import shutil
import tempfile
import time
import zipfile

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.mask import mask
from rasterio.merge import merge
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, from_bounds
from rasterio.warp import reproject
from pyproj import Transformer
from shapely.geometry import mapping, shape
from shapely.ops import transform as shp_transform
from tqdm.auto import tqdm

from .config import get_cfg
from .tile_store import index_path, raw_paths_for_slug, tile_store_root


def opera_root(
    run_root: str | Path,
    product: str,
    kind: str = "work",
    *,
    archive_root: str | Path | None = None,
) -> Path:
    base = Path(run_root)
    product = product.lower().strip()
    if product not in {"hls", "s1"}:
        raise ValueError("product must be 'hls' or 's1'")
    if kind == "work":
        return base / "opera" / f"opera-dswx-{product}"
    if kind == "archive":
        if archive_root is not None:
            return Path(archive_root) / f"opera-dswx-{product}"
        return base / "opera_archives" / f"opera-dswx-{product}"
    raise ValueError("kind must be 'work' or 'archive'")


def slug_work_dir(run_root: str | Path, product: str, slug: str) -> Path:
    return opera_root(run_root, product, kind="work") / slug


def slug_archive_path(
    run_root: str | Path,
    product: str,
    slug: str,
    *,
    archive_root: str | Path | None = None,
) -> Path:
    return opera_root(run_root, product, kind="archive", archive_root=archive_root) / f"{slug}.zip"


def list_product_slugs(
    run_root: str | Path,
    product: str,
    *,
    archive_root: str | Path | None = None,
) -> list[str]:
    product = product.lower().strip()
    if product == "hls":
        arch = opera_root(run_root, product, kind="archive", archive_root=archive_root)
        return sorted([p.stem for p in arch.glob("*.zip")]) if arch.exists() else []

    work = opera_root(run_root, product, kind="work")
    arch = opera_root(run_root, product, kind="archive", archive_root=archive_root)
    slugs: set[str] = set()
    if work.exists():
        slugs |= {p.name for p in work.iterdir() if p.is_dir()}
    if arch.exists():
        slugs |= {p.stem for p in arch.glob("*.zip")}
    return sorted(slugs)


def parse_date(fname: str) -> str:
    match = re.search(r"_(\d{8})T", fname)
    if not match:
        raise ValueError(f"Cannot parse date from: {fname}")
    yyyymmdd = match.group(1)
    return f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:8]}"


def group_by_date(raw_dir: Path, *, suffix: str, paths: list[Path] | None = None,
                  latest_only: bool = False) -> dict[str, list[Path]]:
    """Group raw granules by sensing date, in file-name order (the order decides the template and mosaic).

    ``latest_only`` keeps one granule per acquisition (highest version, latest production time;
    tile_store.latest_versions) instead of mosaicking every reprocessed copy.
    """
    if paths is None:
        files = sorted(raw_dir.glob(f"*{suffix}*"))
    else:
        files = sorted((Path(p) for p in paths if suffix in Path(p).name), key=lambda p: p.name)
    if latest_only:
        from .tile_store import latest_versions

        files = latest_versions(files)
    if not files:
        raise RuntimeError(f"No files matched '*{suffix}*' in {raw_dir if paths is None else 'the given raw paths'}")
    out: dict[str, list[Path]] = {}
    for path in files:
        out.setdefault(parse_date(path.name), []).append(path)
    return out


def drop_nonoverlapping_tiles(date_groups: dict[str, list[Path]], geom, geom_crs: str) -> dict[str, list[Path]]:
    """Remove granules of MGRS tiles whose extent does not intersect the reservoir geometry.

    Searches by bounding box occasionally return granules with wrong footprints (e.g. zone-1 tiles
    T01KAA for reservoirs elsewhere). They add nothing to any mosaic, but they can win the template-date
    choice and then define a grid the reservoir does not overlap. One granule per tile is opened."""
    from rasterio.warp import transform_geom
    from shapely.geometry import box, shape

    from .tile_store import TILE_RE

    by_tile: dict[str, Path] = {}
    for paths in date_groups.values():
        for p in paths:
            m = TILE_RE.search(p.name)
            if m:
                by_tile.setdefault(m.group(1), p)
    keep_tile: dict[str, bool] = {}
    for tile, path in by_tile.items():
        with rasterio.open(path) as src:
            g = shape(transform_geom(geom_crs, src.crs, geom.__geo_interface__))
            keep_tile[tile] = box(*src.bounds).intersects(g)
    out = {}
    for d, paths in date_groups.items():
        kept = [p for p in paths if (m := TILE_RE.search(p.name)) is None or keep_tile.get(m.group(1), True)]
        if kept:
            out[d] = kept
    return out


def pick_template_date(date_groups: dict[str, list[Path]]) -> str:
    return max(date_groups.keys(), key=lambda key: len(date_groups[key]))


def is_all_nodata_raster(path: Path, nodata: int) -> bool:
    with rasterio.open(path) as src:
        for _, win in src.block_windows(1):
            arr = src.read(1, window=win)
            if np.any(arr != nodata):
                return False
    return True


def zip_mode_to_constant(zip_mode: str) -> int:
    zip_mode = zip_mode.lower().strip()
    if zip_mode == "stored":
        return zipfile.ZIP_STORED
    if zip_mode == "deflated":
        return zipfile.ZIP_DEFLATED
    raise ValueError("zip_mode must be 'stored' or 'deflated'")


def zip_slug_dir(
    src_dir: Path,
    zip_path: Path,
    *,
    zip_mode: str = "stored",
    compresslevel: int | None = None,
    overwrite: bool = True,
    include_dirs: list[str] | None = None,
) -> Path:
    if not src_dir.exists():
        raise FileNotFoundError(f"Source slug directory not found: {src_dir}")
    if zip_path.exists() and not overwrite:
        return zip_path

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.parent / f"{zip_path.stem}.tmp.zip"
    if tmp_zip.exists():
        tmp_zip.unlink()

    compression = zip_mode_to_constant(zip_mode)
    kwargs: dict[str, object] = {"compression": compression, "allowZip64": True}
    if compression == zipfile.ZIP_DEFLATED and compresslevel is not None:
        kwargs["compresslevel"] = compresslevel

    include_set = {str(item).strip().strip("/\\") for item in include_dirs or [] if str(item).strip()}
    roots = [src_dir / item for item in sorted(include_set)] if include_set else [src_dir]
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(f"Archive include directory not found: {root}")

    with zipfile.ZipFile(tmp_zip, mode="w", **kwargs) as zf:
        for root in roots:
            for fp in sorted(root.rglob("*")):
                if fp.is_file():
                    zf.write(fp, arcname=fp.relative_to(src_dir.parent))

    if zip_path.exists():
        zip_path.unlink()
    tmp_zip.replace(zip_path)
    return zip_path


def unzip_slug_archive(zip_path: Path, work_root: Path, *, overwrite: bool = False) -> Path:
    if not zip_path.exists():
        raise FileNotFoundError(f"Slug archive not found: {zip_path}")

    expected_slug = zip_path.stem
    expected_dir = work_root / expected_slug
    if expected_dir.exists():
        if overwrite:
            shutil.rmtree(expected_dir)
        else:
            return expected_dir

    work_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.namelist() if m and not m.endswith("/")]
        top_parts = {Path(m).parts[0] for m in members if Path(m).parts}
        zf.extractall(work_root)

    if expected_dir.exists():
        return expected_dir

    direct_stage_dirs = [
        work_root / name
        for name in ("dswx_raw", "dswx_clip", "dswx_pad", "dswx_agg")
        if (work_root / name).exists()
    ]
    if direct_stage_dirs:
        expected_dir.mkdir(parents=True, exist_ok=True)
        for stage_dir in direct_stage_dirs:
            shutil.move(str(stage_dir), str(expected_dir / stage_dir.name))
        return expected_dir

    if len(top_parts) == 1:
        candidate = work_root / list(top_parts)[0]
        if candidate.exists() and candidate.is_dir():
            return candidate

    raise RuntimeError(f"Could not determine extracted slug folder for archive: {zip_path}")


def add_supplement_raw(work_dir: Path, supplement_zip: Path) -> int:
    """Extract the dswx_raw granules of a supplement archive into work_dir/dswx_raw, skipping files already there.

    Supplement archives carry granules acquired after the main per-reservoir archive was made (same
    ``<slug>/dswx_raw/<granule>`` layout). Returns the number of files added."""
    raw = work_dir / "dswx_raw"
    raw.mkdir(parents=True, exist_ok=True)
    added = 0
    with zipfile.ZipFile(supplement_zip) as zf:
        for info in zf.infolist():
            parts = Path(info.filename).parts
            if info.is_dir() or "dswx_raw" not in parts:
                continue
            dest = raw / parts[-1]
            if dest.exists():
                continue
            with zf.open(info) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            added += 1
    return added


def stage_slug_for_processing(
    *,
    run_root: str | Path,
    product: str,
    slug: str,
    force_restage: bool = False,
    archive_root: str | Path | None = None,
    supplement_root: str | Path | None = None,
) -> Path:
    work_dir = slug_work_dir(run_root, product, slug)
    archive_path = slug_archive_path(run_root, product, slug, archive_root=archive_root)
    work_root = opera_root(run_root, product, kind="work")

    if work_dir.exists() and force_restage:
        shutil.rmtree(work_dir)
    if not work_dir.exists():
        if not archive_path.exists():
            raise FileNotFoundError(
                f"Could not stage slug '{slug}' for product '{product}'. "
                f"Expected one of: {work_dir} or {archive_path}"
            )
        work_dir = unzip_slug_archive(archive_path, work_root, overwrite=force_restage)
    if supplement_root is not None:
        supplement = Path(supplement_root) / f"opera-dswx-{product}" / f"{slug}.zip"
        if supplement.exists():
            add_supplement_raw(work_dir, supplement)
    return work_dir


def archive_and_cleanup_slug(
    *,
    run_root: str | Path,
    product: str,
    slug: str,
    zip_mode: str = "stored",
    compresslevel: int | None = None,
    remove_work_dir: bool = True,
    overwrite_archive: bool = True,
    archive_root: str | Path | None = None,
    include_dirs: list[str] | None = None,
) -> Path:
    work_dir = slug_work_dir(run_root, product, slug)
    archive_path = slug_archive_path(run_root, product, slug, archive_root=archive_root)
    if not work_dir.exists():
        raise FileNotFoundError(f"Cannot archive missing work dir: {work_dir}")

    zip_slug_dir(
        work_dir,
        archive_path,
        zip_mode=zip_mode,
        compresslevel=compresslevel,
        overwrite=overwrite_archive,
        include_dirs=include_dirs,
    )
    if remove_work_dir:
        shutil.rmtree(work_dir)
    return archive_path


def clip_to_geom_local(
    src_path: Path,
    dst_path: Path,
    *,
    geom,
    geom_crs: str,
    nodata: int = 255,
) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(src_path) as src:
        geom_use = geom
        if str(geom_crs) != str(src.crs):
            tfm = Transformer.from_crs(geom_crs, src.crs, always_xy=True).transform
            geom_use = shp_transform(tfm, geom)

        out_img, out_transform = mask(src, [mapping(geom_use)], crop=True, nodata=nodata, filled=True)
        out_meta = src.meta.copy()
        out_meta.update(
            height=out_img.shape[1],
            width=out_img.shape[2],
            transform=out_transform,
            nodata=nodata,
            compress="deflate",
            tiled=True,
        )
        with rasterio.open(dst_path, "w", **out_meta) as dst:
            dst.write(out_img)


# ----------------------------------------------------------------------------- reservoir grids
#
# Every product of a reservoir (HLS, S1, aligned JRC, masks) lives on one grid: the
# grid of its HLS template pad. It is saved once as <grid_root>/<slug>.json.


def grid_from_profile(profile: dict, *, source: str) -> dict:
    t = profile["transform"]
    return {
        "crs": profile["crs"].to_wkt() if hasattr(profile["crs"], "to_wkt") else str(profile["crs"]),
        "transform": [t.a, t.b, t.c, t.d, t.e, t.f],
        "width": int(profile["width"]),
        "height": int(profile["height"]),
        "source": source,
    }


def grid_path(grid_root: str | Path, slug: str) -> Path:
    return Path(grid_root) / f"{slug}.json"


def write_grid(path: str | Path, grid: dict) -> Path:
    import json, os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(grid, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path


def read_grid(path: str | Path) -> dict:
    import json

    return json.loads(Path(path).read_text(encoding="utf-8"))


def grid_matches_profile(grid: dict, profile: dict, atol: float = 1e-6) -> bool:
    other = grid_from_profile(profile, source="")
    same_crs = rasterio.crs.CRS.from_wkt(grid["crs"]) == rasterio.crs.CRS.from_wkt(other["crs"])
    return (
        same_crs
        and (grid["width"], grid["height"]) == (other["width"], other["height"])
        and np.allclose(grid["transform"], other["transform"], rtol=0, atol=atol)
    )


def _target(template, dtype_fallback: str = "uint8") -> dict:
    """Target grid from a template raster path or a saved grid dict."""
    from affine import Affine

    if isinstance(template, dict):
        return {
            "count": 1,
            "height": int(template["height"]),
            "width": int(template["width"]),
            "dtype": dtype_fallback,
            "transform": Affine(*template["transform"]),
            "crs": rasterio.crs.CRS.from_wkt(template["crs"]),
        }
    with rasterio.open(template) as ref:
        return {"count": ref.count, "height": ref.height, "width": ref.width, "dtype": ref.dtypes[0],
                "transform": ref.transform, "crs": ref.crs, "meta": ref.meta.copy()}


def pad_to_template_and_fill_cloud(
    template_path,
    src_path: Path,
    dst_path: Path,
    *,
    nodata: int = 255,
    cloud: int = 253,
    resampling: Resampling = Resampling.nearest,
) -> None:
    """Resample a clipped raster onto the template grid; uncovered pixels become cloud.

    ``template_path`` is a template raster or a saved reservoir grid (dict).
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    ref = _target(template_path)

    with rasterio.open(src_path) as src:
        dst_arr = np.full((ref["count"], ref["height"], ref["width"]), nodata, dtype=ref["dtype"])

        for band_idx in range(1, ref["count"] + 1):
            reproject(
                source=rasterio.band(src, min(band_idx, src.count)),
                destination=dst_arr[band_idx - 1],
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata if src.nodata is not None else nodata,
                dst_transform=ref["transform"],
                dst_crs=ref["crs"],
                dst_nodata=nodata,
                resampling=resampling,
            )

        dst_arr[dst_arr == nodata] = cloud
        out_meta = ref.get("meta") or {
            "driver": "GTiff", "dtype": ref["dtype"], "nodata": nodata, "width": ref["width"],
            "height": ref["height"], "count": ref["count"], "crs": ref["crs"], "transform": ref["transform"],
        }
        out_meta.update(nodata=nodata, compress="deflate", tiled=True)
        with rasterio.open(dst_path, "w", **out_meta) as dst:
            dst.write(dst_arr)


class NoOverlapWindowError(RuntimeError):
    """Raised when no source raster overlaps the requested window."""


def _clamped_window_from_bounds(
    bounds,
    transform,
    width: int,
    height: int,
    *,
    pad_pixels: int = 1,
) -> Window | None:
    win = from_bounds(*bounds, transform=transform)
    col0 = int(np.floor(win.col_off)) - pad_pixels
    row0 = int(np.floor(win.row_off)) - pad_pixels
    col1 = int(np.ceil(win.col_off + win.width)) + pad_pixels
    row1 = int(np.ceil(win.row_off + win.height)) + pad_pixels

    col0 = max(0, col0)
    row0 = max(0, row0)
    col1 = min(width, col1)
    row1 = min(height, row1)

    if col1 <= col0 or row1 <= row0:
        return None
    return Window(col_off=col0, row_off=row0, width=col1 - col0, height=row1 - row0)


def mosaic_rasters_local_windowed(
    raster_paths: list[Path],
    *,
    geom,
    geom_crs: str,
    dst_crs=None,
    dst_res=None,
    nodata: int = 255,
    resampling: Resampling = Resampling.nearest,
    pad_pixels: int = 1,
):
    if not raster_paths:
        raise ValueError("raster_paths is empty")

    with rasterio.open(raster_paths[0]) as first:
        if dst_crs is None:
            dst_crs = first.crs
        if dst_res is None:
            dst_res = (abs(first.transform.a), abs(first.transform.e))
        dtype = first.dtypes[0]

    geom_dst = geom
    if str(geom_crs) != str(dst_crs):
        tfm = Transformer.from_crs(geom_crs, dst_crs, always_xy=True).transform
        geom_dst = shp_transform(tfm, geom)
    bounds_dst = geom_dst.bounds

    mem_items = []
    src_vrts = []
    try:
        for fp in raster_paths:
            src = rasterio.open(fp)
            vrt = WarpedVRT(
                src,
                crs=dst_crs,
                resolution=dst_res,
                resampling=resampling,
                nodata=nodata,
            )
            src_vrts.append((src, vrt))

            win = _clamped_window_from_bounds(
                bounds_dst,
                vrt.transform,
                vrt.width,
                vrt.height,
                pad_pixels=pad_pixels,
            )
            if win is None:
                continue

            arr = vrt.read(window=win, boundless=False)
            if arr.size == 0:
                continue

            arr_transform = vrt.window_transform(win)
            mem = MemoryFile()
            profile = {
                "driver": "GTiff",
                "height": arr.shape[1],
                "width": arr.shape[2],
                "count": arr.shape[0],
                "dtype": arr.dtype,
                "crs": dst_crs,
                "transform": arr_transform,
                "nodata": nodata,
            }
            with mem.open(**profile) as ds:
                ds.write(arr)
            ds = mem.open()
            mem_items.append((mem, ds))

        if not mem_items:
            raise NoOverlapWindowError("No overlapping raster windows found")

        mosaic, transform = merge([ds for (_, ds) in mem_items], nodata=nodata)
        meta = {
            "driver": "GTiff",
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "count": mosaic.shape[0],
            "dtype": dtype,
            "crs": dst_crs,
            "transform": transform,
            "nodata": nodata,
            "compress": "deflate",
            "tiled": True,
        }
        return mosaic, meta
    finally:
        for mem, ds in mem_items:
            try:
                ds.close()
            except Exception:
                pass
            try:
                mem.close()
            except Exception:
                pass
        for src, vrt in src_vrts:
            try:
                vrt.close()
            except Exception:
                pass
            try:
                src.close()
            except Exception:
                pass


def build_buffered_geom_lookup(
    reservoirs_gdf: gpd.GeoDataFrame,
    *,
    buffer_deg: float = 0.01,
) -> tuple[dict[str, dict], str]:
    if reservoirs_gdf.crs is None:
        raise ValueError("reservoirs_gdf.crs is None")
    if "slug" not in reservoirs_gdf.columns:
        raise ValueError("reservoirs_gdf must contain a 'slug' column")

    lakes_crs = reservoirs_gdf.crs.to_string()
    geom_lookup: dict[str, dict] = {}
    for slug, geom in zip(tqdm(reservoirs_gdf["slug"], desc="Buffer geoms"), reservoirs_gdf.geometry):
        geom_lookup[str(slug)] = geom.buffer(buffer_deg).__geo_interface__
    return geom_lookup, lakes_crs


def _worker_one_date(args):
    (
        date,
        rasters,
        template_clip,
        out_clip,
        out_pad,
        lake_geom_json,
        lake_crs,
        dst_crs_wkt,
        dst_res,
        nodata,
        cloud,
        overwrite,
        write_clip,
        pad_grid,
    ) = args

    t_all0 = time.perf_counter()
    timings = {
        "total": 0.0,
        "mosaic": 0.0,
        "clip": 0.0,
        "write_clip": 0.0,
        "nodata_check": 0.0,
        "pad": 0.0,
        "single_tile_dates": 0.0,
        "multi_tile_dates": 0.0,
    }

    try:
        out_clip = Path(out_clip)
        out_pad = Path(out_pad)
        template_clip = Path(template_clip)

        if out_pad.exists() and not overwrite:
            timings["total"] = time.perf_counter() - t_all0
            return date, "skipped_exists", timings

        lake_geom = shape(lake_geom_json)
        rasters = [Path(path) for path in rasters]
        dst_crs = rasterio.crs.CRS.from_wkt(dst_crs_wkt)

        with tempfile.TemporaryDirectory() as tdir_name:
            tdir = Path(tdir_name)
            local_clip = tdir / f"{date}_clip.tif"

            if len(rasters) == 1:
                timings["single_tile_dates"] = 1.0
                t0 = time.perf_counter()
                clip_to_geom_local(rasters[0], local_clip, geom=lake_geom, geom_crs=lake_crs, nodata=nodata)
                timings["clip"] += time.perf_counter() - t0
            else:
                timings["multi_tile_dates"] = 1.0
                local_mosaic = tdir / f"{date}_mosaic.tif"

                t0 = time.perf_counter()
                try:
                    mosaic, meta = mosaic_rasters_local_windowed(
                        rasters,
                        geom=lake_geom,
                        geom_crs=lake_crs,
                        dst_crs=dst_crs,
                        dst_res=dst_res,
                        nodata=nodata,
                        resampling=Resampling.nearest,
                        pad_pixels=1,
                    )
                except NoOverlapWindowError:
                    timings["total"] = time.perf_counter() - t_all0
                    return date, "skipped_all_nodata_clip", timings

                with rasterio.open(local_mosaic, "w", **meta) as dst:
                    dst.write(mosaic)
                timings["mosaic"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                clip_to_geom_local(local_mosaic, local_clip, geom=lake_geom, geom_crs=lake_crs, nodata=nodata)
                timings["clip"] += time.perf_counter() - t0

            if write_clip:
                t0 = time.perf_counter()
                out_clip.parent.mkdir(parents=True, exist_ok=True)
                if (not out_clip.exists()) or overwrite:
                    shutil.copy2(local_clip, out_clip)
                timings["write_clip"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            all_nodata = is_all_nodata_raster(local_clip, nodata=nodata)
            timings["nodata_check"] += time.perf_counter() - t0
            if all_nodata:
                timings["total"] = time.perf_counter() - t_all0
                return date, "skipped_all_nodata_clip", timings

            t0 = time.perf_counter()
            pad_to_template_and_fill_cloud(
                pad_grid if pad_grid is not None else template_clip,
                local_clip,
                out_pad,
                nodata=nodata,
                cloud=cloud,
                resampling=Resampling.nearest,
            )
            timings["pad"] += time.perf_counter() - t0

        timings["total"] = time.perf_counter() - t_all0
        return date, "ok", timings
    except Exception as exc:
        timings["total"] = time.perf_counter() - t_all0
        return date, f"error: {exc}", timings


def preprocess_slug_mosaic_pad(
    *,
    run_root: str | Path,
    product: str,
    slug: str,
    reservoirs_gdf: gpd.GeoDataFrame,
    n_workers: int = 8,
    suffix: str = "B01_WTR.tif",
    buffer_deg: float = 0.01,
    nodata: int = 255,
    cloud: int = 253,
    overwrite: bool = False,
    verbose: bool = True,
    write_clip: bool = False,
    manage_archives: bool = True,
    force_restage: bool = False,
    archive_after: bool = False,
    cleanup_work_dir: bool = False,
    zip_mode: str = "stored",
    zip_compresslevel: int | None = None,
    overwrite_archive: bool = True,
    input_archive_root: str | Path | None = None,
    input_supplement_root: str | Path | None = None,
    output_archive_root: str | Path | None = None,
    archive_include_dirs: list[str] | None = None,
    geom_lookup: dict[str, dict] | None = None,
    lakes_crs: str | None = None,
    raw_paths: list[Path] | None = None,
    pad_grid: dict | None = None,
    write_grid_to: str | Path | None = None,
    latest_granule_version: bool = False,
    drop_nonoverlapping: bool = False,
) -> dict[str, object]:
    """Mosaic, clip and pad one reservoir's raw granules.

    ``pad_grid``: pad every date onto this saved reservoir grid (used for S1, so it
    shares the HLS/JRC grid) instead of the product's own template clip.
    ``write_grid_to``: save the template pad's grid there if no grid file exists yet
    (used for HLS, whose template defines the reservoir grid).

    Raw granules come from ``raw_paths`` (e.g. the tile store) when given; otherwise
    from ``<work>/<slug>/dswx_raw`` after staging the per-reservoir raw archive.
    """
    product = product.lower().strip()
    t_slug0 = time.perf_counter()
    stage_times: dict[str, float] = {}

    t0 = time.perf_counter()
    if manage_archives and raw_paths is None:
        slug_dir = stage_slug_for_processing(
            run_root=run_root,
            product=product,
            slug=slug,
            force_restage=force_restage,
            archive_root=input_archive_root,
            supplement_root=input_supplement_root,
        )
    else:
        slug_dir = slug_work_dir(run_root, product, slug)
        slug_dir.mkdir(parents=True, exist_ok=True)
    stage_times["stage"] = time.perf_counter() - t0

    raw_dir = slug_dir / "dswx_raw"
    clip_dir = slug_dir / "dswx_clip"
    pad_dir = slug_dir / "dswx_pad"
    clip_dir.mkdir(parents=True, exist_ok=True)
    pad_dir.mkdir(parents=True, exist_ok=True)

    if lakes_crs is None:
        if reservoirs_gdf.crs is None:
            raise ValueError("reservoirs_gdf.crs is None and lakes_crs was not provided")
        lakes_crs = reservoirs_gdf.crs.to_string()

    t0 = time.perf_counter()
    if geom_lookup is not None:
        if slug not in geom_lookup:
            raise ValueError(f"slug '{slug}' not found in geom_lookup")
        lake_geom_json = geom_lookup[slug]
    else:
        row = reservoirs_gdf.loc[reservoirs_gdf["slug"] == slug]
        if row.empty:
            raise ValueError(f"slug '{slug}' not found in reservoirs_gdf['slug']")
        lake_geom_json = row.iloc[0].geometry.buffer(buffer_deg).__geo_interface__
    stage_times["geometry"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    date_groups = group_by_date(raw_dir, suffix=suffix, paths=raw_paths, latest_only=latest_granule_version)
    if drop_nonoverlapping:
        date_groups = drop_nonoverlapping_tiles(date_groups, shape(lake_geom_json), lakes_crs)
        if not date_groups:
            raise NoOverlapWindowError("No granule tile overlaps the reservoir")
    dates = sorted(date_groups.keys())
    template_date = pick_template_date(date_groups)
    stage_times["group_dates"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    with rasterio.open(date_groups[template_date][0]) as first:
        dst_crs = first.crs
        dst_res = (abs(first.transform.a), abs(first.transform.e))
    stage_times["infer_grid"] = time.perf_counter() - t0

    template_clip = clip_dir / f"{template_date}_clip.tif"
    template_pad = pad_dir / f"{template_date}_pad.tif"

    t0 = time.perf_counter()
    template_rasters = date_groups[template_date]
    if (not template_clip.exists()) or overwrite:
        if len(template_rasters) == 1:
            clip_to_geom_local(
                template_rasters[0],
                template_clip,
                geom=shape(lake_geom_json),
                geom_crs=lakes_crs,
                nodata=nodata,
            )
        else:
            with tempfile.TemporaryDirectory() as tdir_name:
                tdir = Path(tdir_name)
                local_mosaic = tdir / "template_mosaic.tif"
                mosaic, meta = mosaic_rasters_local_windowed(
                    template_rasters,
                    geom=shape(lake_geom_json),
                    geom_crs=lakes_crs,
                    dst_crs=dst_crs,
                    dst_res=dst_res,
                    nodata=nodata,
                    resampling=Resampling.nearest,
                    pad_pixels=1,
                )
                with rasterio.open(local_mosaic, "w", **meta) as dst:
                    dst.write(mosaic)
                clip_to_geom_local(
                    local_mosaic,
                    template_clip,
                    geom=shape(lake_geom_json),
                    geom_crs=lakes_crs,
                    nodata=nodata,
                )
    stage_times["template_clip"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if (not template_pad.exists()) or overwrite:
        pad_to_template_and_fill_cloud(
            pad_grid if pad_grid is not None else template_clip,
            template_clip,
            template_pad,
            nodata=nodata,
            cloud=cloud,
            resampling=Resampling.nearest,
        )
    stage_times["template_pad"] = time.perf_counter() - t0
    if write_grid_to is not None and not Path(write_grid_to).exists():
        with rasterio.open(template_pad) as src:
            write_grid(write_grid_to, grid_from_profile(src.profile, source=f"{product} template pad {template_date}"))

    t0 = time.perf_counter()
    dst_crs_wkt = dst_crs.to_wkt()
    args_list = []
    for date in dates:
        args_list.append(
            (
                date,
                [str(path) for path in date_groups[date]],
                str(template_clip),
                str(clip_dir / f"{date}_clip.tif"),
                str(pad_dir / f"{date}_pad.tif"),
                lake_geom_json,
                lakes_crs,
                dst_crs_wkt,
                dst_res,
                nodata,
                cloud,
                overwrite,
                write_clip,
                pad_grid,
            )
        )
    stage_times["build_args"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    results: dict[str, str] = {}
    worker_time_sum = defaultdict(float)

    with ProcessPoolExecutor(max_workers=max(1, int(n_workers))) as ex:
        futures = [ex.submit(_worker_one_date, args) for args in args_list]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"{slug} {product}"):
            date, status, timings = fut.result()
            results[date] = status
            for key, value in timings.items():
                worker_time_sum[key] += value
    stage_times["parallel_total_wall"] = time.perf_counter() - t0

    failed = {date: status for date, status in results.items() if str(status).startswith("error")}
    skipped_all = [date for date, status in results.items() if status == "skipped_all_nodata_clip"]
    skipped_exists = [date for date, status in results.items() if status == "skipped_exists"]
    ok = [date for date, status in results.items() if status == "ok"]

    archive_path = None
    archive_error = None
    t0 = time.perf_counter()
    if manage_archives and archive_after:
        try:
            archive_path = archive_and_cleanup_slug(
                run_root=run_root,
                product=product,
                slug=slug,
                zip_mode=zip_mode,
                compresslevel=zip_compresslevel,
                remove_work_dir=cleanup_work_dir,
                overwrite_archive=overwrite_archive,
                archive_root=output_archive_root,
                include_dirs=archive_include_dirs,
            )
        except Exception as exc:
            archive_error = str(exc)
    stage_times["archive"] = time.perf_counter() - t0
    stage_times["slug_total_wall"] = time.perf_counter() - t_slug0

    if verbose:
        print(f"[{product}] {slug}: ok={len(ok)} skipped_exists={len(skipped_exists)} skipped_nodata={len(skipped_all)} failed={len(failed)}")

    return {
        "slug": slug,
        "product": product,
        "template_date": template_date,
        "template_clip": str(template_clip),
        "template_pad": str(template_pad),
        "clip_dir": str(clip_dir),
        "pad_dir": str(pad_dir),
        "results": results,
        "failed": failed,
        "skipped_all_nodata": skipped_all,
        "skipped_exists": skipped_exists,
        "archive_path": str(archive_path) if archive_path is not None else None,
        "archive_error": archive_error,
        "profile_stage_times": dict(stage_times),
        "profile_worker_time_sum": dict(worker_time_sum),
    }


RAW_SOURCES = ("slug_archives", "tile_store")


def reservoir_grid_root(cfg: dict[str, object]) -> Path:
    root = get_cfg(cfg, "paths.reservoir_grid_root", None)
    if root is None:
        root = Path(get_cfg(cfg, "paths.mask_cache_root")).parent / "reservoir_grids"
    return Path(root)


def raw_source(cfg: dict[str, object]) -> str:
    value = str(get_cfg(cfg, "preprocess.raw_source", "slug_archives"))
    if value not in RAW_SOURCES:
        raise ValueError(f"preprocess.raw_source must be one of {RAW_SOURCES}, not {value!r}")
    return value


def raw_available(cfg: dict[str, object], row, *, run_root: str | Path, product: str, slug: str) -> bool:
    """Whether a reservoir has raw input for preprocessing in the configured raw source."""
    if raw_source(cfg) == "tile_store":
        return index_path(tile_store_root(cfg), product, slug).exists()
    return bool(row[f"has_{product}_archive"]) or slug_work_dir(run_root, product, slug).exists()


def preprocess_slug_from_cfg(
    cfg: dict[str, object],
    *,
    run_root: str | Path,
    product: str,
    slug: str,
    reservoirs_gdf: gpd.GeoDataFrame,
    geom_lookup: dict[str, dict] | None = None,
    lakes_crs: str | None = None,
    archive_after: bool = False,
    cleanup_work_dir: bool = False,
) -> dict[str, object]:
    archive_include_dirs = get_cfg(cfg, "preprocess.archive_include_dirs", None)
    if archive_include_dirs is not None:
        archive_include_dirs = [str(item) for item in archive_include_dirs]
    raw_paths = None
    if raw_source(cfg) == "tile_store":
        raw_paths = raw_paths_for_slug(tile_store_root(cfg), product, slug)
    pad_grid, write_grid_to = None, None
    if bool(get_cfg(cfg, "preprocess.s1_on_reservoir_grid", False)):
        gpath = grid_path(reservoir_grid_root(cfg), slug)
        if product == "hls":
            write_grid_to = gpath
        else:
            if not gpath.exists():
                raise FileNotFoundError(
                    f"No reservoir grid for {slug} ({gpath}); preprocess HLS first or run `prepare --steps grids`"
                )
            pad_grid = read_grid(gpath)
    return preprocess_slug_mosaic_pad(
        raw_paths=raw_paths,
        pad_grid=pad_grid,
        write_grid_to=write_grid_to,
        latest_granule_version=bool(get_cfg(cfg, "preprocess.latest_granule_version", False)),
        drop_nonoverlapping=bool(get_cfg(cfg, "preprocess.drop_nonoverlapping_tiles", False)),
        run_root=run_root,
        product=product,
        slug=slug,
        reservoirs_gdf=reservoirs_gdf,
        n_workers=int(get_cfg(cfg, "preprocess.n_workers", 8)),
        suffix=str(get_cfg(cfg, "preprocess.suffix", "B01_WTR.tif")),
        buffer_deg=float(get_cfg(cfg, "preprocess.buffer_deg", 0.01)),
        nodata=int(get_cfg(cfg, "preprocess.nodata", 255)),
        cloud=int(get_cfg(cfg, "preprocess.cloud", 253)),
        overwrite=bool(get_cfg(cfg, "preprocess.overwrite", False)),
        verbose=bool(get_cfg(cfg, "preprocess.verbose", True)),
        write_clip=bool(get_cfg(cfg, "preprocess.write_clip", False)),
        manage_archives=bool(get_cfg(cfg, "preprocess.manage_archives", True)),
        force_restage=bool(get_cfg(cfg, "preprocess.force_restage", False)),
        archive_after=archive_after,
        cleanup_work_dir=cleanup_work_dir,
        zip_mode=str(get_cfg(cfg, "preprocess.zip_mode", "stored")),
        zip_compresslevel=get_cfg(cfg, "preprocess.zip_compresslevel", None),
        overwrite_archive=bool(get_cfg(cfg, "preprocess.overwrite_archive", True)),
        input_archive_root=get_cfg(cfg, "paths.opera_archives_root", None),
        input_supplement_root=get_cfg(cfg, "paths.opera_supplement_root", None),
        output_archive_root=get_cfg(cfg, "paths.padded_archives_root", None),
        archive_include_dirs=archive_include_dirs,
        geom_lookup=geom_lookup,
        lakes_crs=lakes_crs,
    )
