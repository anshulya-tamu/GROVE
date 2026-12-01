"""Inputs prepared once per reservoir catalog, before the daily runs.

Steps, in order:

    grids          save each reservoir's grid (its HLS template pad grid)      -> <grid_root>/<slug>.json

    align-jrc      clip the source JRC occurrence raster and reproject it onto the
                   reservoir's padded OPERA grid  -> <jrc_root>/<slug>/jrc_occurrence_clipped_same_grid.tif
    audit          compare raw dates with padded dates per product   -> <cache>/<prefix>_padded_archive_audit_<p>.csv
    status         reservoir status flags (what the daily run reads)  -> <cache>/<prefix>_reservoir_status_flags.csv
    masks          area/match masks on the aligned JRC grid            -> <mask_cache_root>/<slug>/reservoir_masks.npz
    ice-prescreen  ERA5 ice proxy per reservoir and candidate list     -> <cache>/<prefix>_era5_ice_prescreen.csv, <prefix>_era5_ice_candidate_slugs.txt
    manifests      selected slugs and job chunks                       -> <manifest_dir>/<prefix>_slugs_chunk_NNN.txt, ...

Settings come from the ``prepare`` config section (see PrepareSettings).
"""

from __future__ import annotations

import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import get_cfg, settings_from_cfg

RAW_DATE_RE = re.compile(r"_(\d{8})T")
PAD_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_pad\.tif$")
JRC_ALIGNED_NAME = "jrc_occurrence_clipped_same_grid.tif"


@dataclass
class PrepareSettings:
    manifest_prefix: str = "grove"
    chunk_size: int = 1000
    include_products: list[str] = field(default_factory=lambda: ["hls"])
    audit_products: list[str] = field(default_factory=lambda: ["hls", "s1"])
    ready_statuses: list[str] = field(default_factory=lambda: ["preprocessed", "partial"])
    smoke_test_n: int = 2
    jrc_buffer_deg: float = 0.01
    jrc_template_products: list[str] = field(default_factory=lambda: ["hls", "s1"])
    # Ice candidates: "lake_ice_days" (ERA5-Land lake-ice days in the median complete ice year >= ice_min_lake_ice_days)
    # or "proxy" (the original rule: max normalized ERA5 thermal proxy >= ice.auto_era5_proxy_threshold).
    ice_rule: str = "lake_ice_days"
    ice_min_lake_ice_days: int = 7
    n_workers: int = 8

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> "PrepareSettings":
        return settings_from_cfg(cls, cfg, "prepare")


def manifest_dir(cfg: dict[str, Any]) -> Path:
    return Path(get_cfg(cfg, "paths.manifest_dir", Path(get_cfg(cfg, "paths.data_dir")) / "manifests"))


def cache_dir(cfg: dict[str, Any]) -> Path:
    return manifest_dir(cfg) / "cache"


# ----------------------------------------------------------------------------- audit


def _read_zip_names(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as zf:
        return [name.replace("\\", "/") for name in zf.namelist()]


def _raw_dates_from_names(names: list[str], *, need_raw_dir: bool = True) -> set[str]:
    dates = set()
    for name in names:
        fname = Path(name).name
        if (need_raw_dir and "dswx_raw/" not in name) or not fname.lower().endswith((".tif", ".tiff")):
            continue
        match = RAW_DATE_RE.search(fname)
        if match:
            ymd = match.group(1)
            dates.add(f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}")
    return dates


def _pad_dates_from_names(names: list[str]) -> set[str]:
    dates = set()
    for name in names:
        fname = Path(name).name
        if "dswx_pad/" not in name or not fname.endswith("_pad.tif"):
            continue
        match = PAD_DATE_RE.search(fname)
        if match:
            dates.add(match.group(1))
    return dates


def audit_padded_archive_status(
    slug: str,
    product: str,
    *,
    raw_archives_root: Path,
    padded_archives_root: Path,
    tile_root: Path | None = None,
) -> dict[str, Any]:
    """Raw dates vs padded dates for one reservoir and product ."""
    raw_zip = raw_archives_root / f"opera-dswx-{product}" / f"{slug}.zip"
    out_zip = padded_archives_root / f"opera-dswx-{product}" / f"{slug}.zip"

    try:
        if tile_root is not None:
            from .tile_store import read_index

            raw_dates = _raw_dates_from_names(read_index(tile_root, product, slug), need_raw_dir=False)
        else:
            raw_dates = _raw_dates_from_names(_read_zip_names(raw_zip))
    except Exception as exc:
        return {
            "slug": slug, "product": product,
            "raw_archive": str(raw_zip), "output_archive": str(out_zip),
            "status": "bad_raw_zip" if raw_zip.exists() else "missing_raw",
            "n_raw_dates": 0, "n_pad_dates": 0, "n_missing_pad_dates": np.nan,
            "error": str(exc),
        }

    if not raw_dates:
        return {
            "slug": slug, "product": product,
            "raw_archive": str(raw_zip), "output_archive": str(out_zip),
            "status": "no_raw",
            "n_raw_dates": 0, "n_pad_dates": 0, "n_missing_pad_dates": 0,
            "error": None,
        }

    if not out_zip.exists():
        return {
            "slug": slug, "product": product,
            "raw_archive": str(raw_zip), "output_archive": str(out_zip),
            "status": "missing_output",
            "n_raw_dates": len(raw_dates), "n_pad_dates": 0,
            "n_missing_pad_dates": len(raw_dates),
            "missing_pad_dates": "|".join(sorted(raw_dates)[:100]),
            "error": None,
        }

    try:
        pad_dates = _pad_dates_from_names(_read_zip_names(out_zip))
    except Exception as exc:
        return {
            "slug": slug, "product": product,
            "raw_archive": str(raw_zip), "output_archive": str(out_zip),
            "status": "bad_output_zip",
            "n_raw_dates": len(raw_dates), "n_pad_dates": 0,
            "n_missing_pad_dates": len(raw_dates),
            "error": str(exc),
        }

    missing_pad_dates = sorted(raw_dates - pad_dates)
    extra_pad_dates = sorted(pad_dates - raw_dates)
    if not pad_dates:
        status = "no_pad"
    elif missing_pad_dates:
        status = "partial"
    else:
        status = "preprocessed"

    return {
        "slug": slug, "product": product,
        "raw_archive": str(raw_zip), "output_archive": str(out_zip),
        "status": status,
        "n_raw_dates": len(raw_dates),
        "n_pad_dates": len(pad_dates),
        "n_missing_pad_dates": len(missing_pad_dates),
        "missing_pad_dates": "|".join(missing_pad_dates[:100]),
        "n_extra_pad_dates": len(extra_pad_dates),
        "extra_pad_dates": "|".join(extra_pad_dates[:100]),
        "error": None,
    }


# ----------------------------------------------------------------------------- catalog + status flags


def planning_catalog(cfg: dict[str, Any], settings: PrepareSettings) -> pd.DataFrame:
    """Reservoir table with archive/JRC existence and eligibility."""
    from .reservoirs import load_grand_reservoirs

    cfg_cat = _without_run_filters(cfg)
    lakes = load_grand_reservoirs(cfg_cat)
    from .preprocess import raw_source
    from .tile_store import index_path, tile_store_root

    if raw_source(cfg) == "tile_store":  # raw granules are in the tile store: a reservoir has them when it has an index
        root = tile_store_root(cfg)
        for product in ("hls", "s1"):
            lakes[f"has_{product}_archive"] = [index_path(root, product, slug).exists() for slug in lakes["slug"].astype(str)]

    catalog_cols = [
        col for col in [
            "GRAND_ID", "RES_NAME", "DAM_NAME", "AREA_SKM", "slug",
            "has_hls_archive", "has_s1_archive", "has_jrc",
            "hls_archive_path", "s1_archive_path", "jrc_path",
        ]
        if col in lakes.columns
    ]
    catalog = lakes[catalog_cols].copy()
    catalog = catalog.rename(columns={"has_hls_archive": "has_raw_hls_archive", "has_s1_archive": "has_raw_s1_archive"})

    has_any_raw = pd.Series(False, index=catalog.index)
    for product in settings.include_products:
        has_any_raw |= catalog[f"has_raw_{product}_archive"].fillna(False).astype(bool)
    catalog["has_any_selected_raw_archive"] = has_any_raw
    catalog["eligible_for_timeseries_audit"] = (
        catalog["has_jrc"].fillna(False).astype(bool)
        & catalog["has_any_selected_raw_archive"].fillna(False).astype(bool)
    )
    return catalog.sort_values("slug").reset_index(drop=True)


def _without_run_filters(cfg: dict[str, Any]) -> dict[str, Any]:
    """Planning must not drop reservoirs: no status cache, no mask requirement, no JRC filter."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    out.setdefault("paths", {})
    out["paths"]["reservoir_status_cache"] = None
    out["paths"]["require_mask_cache"] = False
    out.setdefault("selection", {})["require_jrc"] = False
    return out


def run_audit(cfg: dict[str, Any], settings: PrepareSettings, slugs: list[str]) -> pd.DataFrame:
    from .preprocess import raw_source
    from .tile_store import tile_store_root

    raw_root = Path(get_cfg(cfg, "paths.opera_archives_root"))
    padded_root = Path(get_cfg(cfg, "paths.padded_archives_root"))
    tile_root = tile_store_root(cfg) if raw_source(cfg) == "tile_store" else None
    frames = []
    for product in settings.audit_products:
        rows = [
            audit_padded_archive_status(
                slug, product, raw_archives_root=raw_root, padded_archives_root=padded_root, tile_root=tile_root
            )
            for slug in slugs
        ]
        if rows:
            frames.append(pd.DataFrame(rows).sort_values(["status", "slug"]).reset_index(drop=True))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["slug", "product", "status"])


STATUS_COLUMNS = [
    "slug", "GRAND_ID", "RES_NAME", "DAM_NAME", "AREA_SKM",
    "hls_archive_path", "has_raw_hls_archive",
    "s1_archive_path", "has_raw_s1_archive",
    "jrc_path", "has_jrc",
    "hls_padded_archive_path", "hls_preprocess_status", "has_hls_preprocessed",
    "hls_n_raw_dates", "hls_n_pad_dates", "hls_n_missing_pad_dates",
    "s1_padded_archive_path", "s1_preprocess_status", "has_s1_preprocessed",
    "s1_n_raw_dates", "s1_n_pad_dates", "s1_n_missing_pad_dates",
    "has_any_selected_raw_archive", "eligible_for_timeseries_audit", "timeseries_ready",
]


def build_reservoir_status_flags(
    catalog: pd.DataFrame, audit_df: pd.DataFrame, settings: PrepareSettings, padded_archives_root: Path
) -> pd.DataFrame:
    """One row per reservoir: what exists (raw granules, aligned JRC, padded rasters) and whether it is ready."""
    status = catalog.copy()
    for col in ["has_raw_hls_archive", "has_raw_s1_archive", "has_jrc"]:
        if col in status.columns:
            status[col] = status[col].fillna(False).astype(bool)

    for product in ["hls", "s1"]:
        product_audit = pd.DataFrame()
        if not audit_df.empty and "product" in audit_df.columns:
            product_audit = audit_df[audit_df["product"].astype(str).eq(product)].drop_duplicates("slug", keep="last")

        if not product_audit.empty:
            by_slug = product_audit.set_index("slug")
            status[f"{product}_padded_archive_path"] = status["slug"].map(by_slug["output_archive"])
            status[f"{product}_preprocess_status"] = status["slug"].map(by_slug["status"]).fillna("not_audited")
            status[f"{product}_n_raw_dates"] = status["slug"].map(by_slug["n_raw_dates"])
            status[f"{product}_n_pad_dates"] = status["slug"].map(by_slug["n_pad_dates"])
            status[f"{product}_n_missing_pad_dates"] = status["slug"].map(by_slug["n_missing_pad_dates"])
        else:
            status[f"{product}_padded_archive_path"] = status["slug"].map(
                lambda slug: str(padded_archives_root / f"opera-dswx-{product}" / f"{slug}.zip")
            )
            status[f"{product}_preprocess_status"] = "not_audited"
            status[f"{product}_n_raw_dates"] = np.nan
            status[f"{product}_n_pad_dates"] = np.nan
            status[f"{product}_n_missing_pad_dates"] = np.nan

        status[f"has_{product}_preprocessed"] = status[f"{product}_preprocess_status"].isin(set(settings.ready_statuses))

    ready_mask = status["has_jrc"].copy()
    for product in settings.include_products:
        ready_mask = ready_mask & status[f"has_{product}_preprocessed"].fillna(False).astype(bool)
    status["timeseries_ready"] = ready_mask

    ordered_cols = [col for col in STATUS_COLUMNS if col in status.columns]
    return status[ordered_cols].sort_values("slug").reset_index(drop=True)


def selected_slugs(status_df: pd.DataFrame) -> list[str]:
    """Reservoirs ready for the daily run."""
    return sorted(
        status_df.loc[status_df["timeseries_ready"].fillna(False).astype(bool), "slug"].dropna().astype(str).unique().tolist()
    )


# ----------------------------------------------------------------------------- masks


def build_mask_for_slug(slug: str, geometry, jrc_path: Path, mask_cache_root: Path, buffer_deg: float) -> dict[str, Any]:
    """Area and matching masks on the aligned JRC grid, written as reservoir_masks.npz."""
    import rasterio

    from .core.grid import build_reservoir_masks
    from .shoreline_timeseries import write_reservoir_mask_cache

    out_path = mask_cache_root / slug / "reservoir_masks.npz"
    with rasterio.open(jrc_path) as src:
        profile = src.profile.copy()
    area_mask, match_mask = build_reservoir_masks(geometry, profile, buffer_deg)
    write_reservoir_mask_cache(mask_cache_root, slug, area_mask, match_mask, profile, buffer_deg)
    return {
        "slug": slug,
        "mask_cache_path": str(out_path),
        "status": "written",
        "area_mask_pixels": int(area_mask.sum()),
        "match_mask_pixels": int(match_mask.sum()),
        "error": None,
    }


def _mask_matches_jrc(mask_path: Path, jrc_path) -> bool:
    """True when the cached masks are on the aligned JRC grid (the daily stage requires it); unknown JRC -> True."""
    if jrc_path is None or (isinstance(jrc_path, float) and np.isnan(jrc_path)) or not Path(jrc_path).exists():
        return True
    import rasterio

    from .shoreline_timeseries import _profile_transform6

    with rasterio.open(jrc_path) as src, np.load(mask_path, allow_pickle=False) as m:
        return ((int(m["height"]), int(m["width"])) == (src.height, src.width) and str(m["crs"]) == str(src.crs)
                and np.allclose(np.asarray(m["transform"], float), _profile_transform6(src.profile), rtol=0, atol=1e-9))


def build_masks(cfg: dict[str, Any], slugs: list[str], *, rebuild: bool = False) -> pd.DataFrame:
    from .reservoirs import load_grand_reservoirs

    mask_cache_root = Path(get_cfg(cfg, "paths.mask_cache_root"))
    buffer_deg = float(get_cfg(cfg, "algorithm.match_buffer_deg", 0.01))
    lakes = load_grand_reservoirs(_without_run_filters(cfg), selected_reservoirs=slugs).set_index("slug")
    rows = []
    for slug in slugs:
        out_path = mask_cache_root / slug / "reservoir_masks.npz"
        jrc_path = lakes.loc[slug, "jrc_path"] if slug in lakes.index else None
        if out_path.exists() and not rebuild and _mask_matches_jrc(out_path, jrc_path):
            rows.append({"slug": slug, "mask_cache_path": str(out_path), "status": "cached", "error": None})
            continue
        if slug not in lakes.index:
            rows.append({"slug": slug, "mask_cache_path": str(out_path), "status": "missing_geometry", "error": None})
            continue
        jrc_path = lakes.loc[slug, "jrc_path"]
        if jrc_path is None or (isinstance(jrc_path, float) and np.isnan(jrc_path)) or not Path(jrc_path).exists():
            rows.append({"slug": slug, "mask_cache_path": str(out_path), "status": "missing_jrc", "error": str(jrc_path)})
            continue
        try:
            rows.append(build_mask_for_slug(slug, lakes.loc[slug, "geometry"], Path(jrc_path), mask_cache_root, buffer_deg))
        except Exception as exc:  # noqa: BLE001
            rows.append({"slug": slug, "mask_cache_path": str(out_path), "status": "error", "error": str(exc)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- ERA5 ice prescreen


def ice_prescreen_lake_ice_days(cfg: dict[str, Any], slugs: list[str], settings: PrepareSettings) -> pd.DataFrame:
    """Candidates = ERA5-Land lake-ice days (median complete ice year) >= settings.ice_min_lake_ice_days.

    The daily run then also requires OPERA winter ice evidence (ice.opera_winter_ice_p90_min).
    """
    from .ice_correction import IceSettings, era5_lake_ice_days_table
    from .reservoirs import load_grand_reservoirs

    table = era5_lake_ice_days_table(IceSettings.from_cfg(cfg).era5_root)
    lakes = load_grand_reservoirs(_without_run_filters(cfg), selected_reservoirs=slugs).set_index("slug")
    rows = []
    for slug in slugs:
        gid = int(lakes.loc[slug, "source_id"]) if slug in lakes.index else None
        if gid is None or gid not in table.index:
            rows.append({"slug": slug, "era5_lake_ice_days": np.nan, "era5_fdd": np.nan, "era5_ice_years": 0,
                         "era5_prescreen_active": False, "reason": "era5_unavailable", "error": None})
            continue
        r = table.loc[gid]
        active = bool(r["ice_days"] >= settings.ice_min_lake_ice_days)
        rows.append({"slug": slug, "era5_lake_ice_days": float(r["ice_days"]), "era5_fdd": float(r["fdd"]),
                     "era5_ice_years": int(r["n_ice_years"]), "era5_prescreen_active": active,
                     "reason": f"lake_ice_days={r['ice_days']:.0f}" if active else "below_lake_ice_days", "error": None})
    return pd.DataFrame(rows).sort_values(["era5_prescreen_active", "slug"], ascending=[False, True])


def ice_prescreen(cfg: dict[str, Any], slugs: list[str]) -> pd.DataFrame:
    """The "proxy" rule: ERA5 thermal ice proxy per reservoir, ignoring any existing candidate list."""
    from .ice_correction import IceSettings, load_era5_ice_proxy_for_slug, should_activate_ice
    from .reservoirs import load_grand_reservoirs

    ice_settings = replace(
        IceSettings.from_cfg(cfg),
        candidate_slugs=(),
        candidate_slugs_file=None,
        candidate_slugs_file_is_exclusive=False,
    )
    lakes = load_grand_reservoirs(_without_run_filters(cfg), selected_reservoirs=slugs).set_index("slug")
    rows = []
    for slug in slugs:
        source_id = lakes.loc[slug, "source_id"] if slug in lakes.index else None
        try:
            df_ice = load_era5_ice_proxy_for_slug(slug, ice_settings, source_id=source_id)
            max_proxy = pd.to_numeric(df_ice.get("ice_extent_proxy"), errors="coerce").max(skipna=True)
            active, reason = should_activate_ice(slug, df_ice, ice_settings)
            rows.append({
                "slug": slug,
                "ice_enabled": ice_settings.enabled,
                "ice_mode": ice_settings.mode,
                "era5_rows": len(df_ice),
                "max_era5_ice_extent_proxy": max_proxy,
                "era5_prescreen_active": bool(active),
                "reason": reason,
                "error": None,
            })
        except Exception as exc:  # noqa: BLE001
            rows.append({
                "slug": slug,
                "ice_enabled": ice_settings.enabled,
                "ice_mode": ice_settings.mode,
                "era5_rows": 0,
                "max_era5_ice_extent_proxy": np.nan,
                "era5_prescreen_active": False,
                "reason": "era5_unavailable",
                "error": str(exc),
            })
    return pd.DataFrame(rows).sort_values(["era5_prescreen_active", "slug"], ascending=[False, True])


def ice_candidates(prescreen: pd.DataFrame) -> list[str]:
    return prescreen.loc[prescreen["era5_prescreen_active"].fillna(False).astype(bool), "slug"].astype(str).tolist()


# ----------------------------------------------------------------------------- manifests


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_manifests(out_dir: Path, slugs: list[str], settings: PrepareSettings) -> dict[str, Any]:
    """Selected reservoirs, a short test list, chunk files for batch jobs and their index."""
    if not slugs:
        raise RuntimeError("No slugs selected; check the raw archive flags, JRC flags and archive audit statuses.")
    prefix = settings.manifest_prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"slug": slugs}).to_csv(out_dir / f"{prefix}_selected_slugs.csv", index=False)

    test_slug_path = out_dir / f"{prefix}_test_slugs.txt"
    write_lines(test_slug_path, slugs[: settings.smoke_test_n])
    write_lines(out_dir / f"{prefix}_test_manifest_files.txt", [str(test_slug_path)])

    for old in out_dir.glob(f"{prefix}_slugs_chunk_*.txt"):
        old.unlink()
    size = settings.chunk_size
    chunks = [slugs[i:i + size] for i in range(0, len(slugs), size)]
    paths, rows = [], []
    for idx, chunk in enumerate(chunks):
        path = out_dir / f"{prefix}_slugs_chunk_{idx:03d}.txt"
        path.write_text("\n".join(chunk) + "\n", encoding="utf-8")
        paths.append(path)
        rows.append({"chunk_id": idx, "manifest_path": str(path), "slug_count": len(chunk), "first_slug": chunk[0], "last_slug": chunk[-1]})
    write_lines(out_dir / f"{prefix}_manifest_files.txt", [str(p) for p in paths])
    pd.DataFrame(rows).to_csv(out_dir / f"{prefix}_manifest_summary.csv", index=False)
    return {"n_slugs": len(slugs), "n_chunks": len(chunks), "manifest_list": str(out_dir / f"{prefix}_manifest_files.txt")}


# ----------------------------------------------------------------------------- reservoir grids


def _grid_task(task: tuple) -> dict[str, Any]:
    slug, padded_root, jrc_path, grid_file, overwrite = task
    from .preprocess import grid_from_profile, grid_matches_profile, read_grid, write_grid

    import rasterio

    try:
        if Path(grid_file).exists() and not overwrite:
            grid = read_grid(grid_file)
            status = "exists"
        else:
            template = pick_template_pad(Path(padded_root), slug, ["hls"])
            if template is None:
                return {"slug": slug, "status": "missing_hls_padded"}
            with rasterio.open(template["path"]) as src:
                grid = grid_from_profile(src.profile, source=f"hls padded {Path(template['member']).name}")
            write_grid(grid_file, grid)
            status = "written"
        jrc_ok = None
        if jrc_path and Path(jrc_path).exists():
            with rasterio.open(jrc_path) as src:
                jrc_ok = grid_matches_profile(grid, src.profile)
        return {"slug": slug, "status": status, "jrc_on_grid": jrc_ok, "grid_path": str(grid_file)}
    except Exception as exc:  # noqa: BLE001
        return {"slug": slug, "status": f"error: {exc}"}


def build_grids(cfg: dict[str, Any], settings: PrepareSettings, slugs: list[str], *, overwrite: bool = False) -> pd.DataFrame:
    """Save each reservoir's grid from its HLS padded archive and check the aligned JRC is on it."""
    from .preprocess import grid_path, reservoir_grid_root

    root = reservoir_grid_root(cfg)
    jrc_root = Path(get_cfg(cfg, "paths.jrc_root"))
    padded = str(get_cfg(cfg, "paths.padded_archives_root"))
    tasks = [(s, padded, str(jrc_root / s / JRC_ALIGNED_NAME), str(grid_path(root, s)), overwrite) for s in slugs]
    if settings.n_workers > 1:
        with ProcessPoolExecutor(max_workers=settings.n_workers) as ex:
            return pd.DataFrame(list(ex.map(_grid_task, tasks, chunksize=16)))
    return pd.DataFrame([_grid_task(t) for t in tasks])


# ----------------------------------------------------------------------------- JRC alignment


def jrc_source_candidates(source_root: Path, slug: str, gid: Any = None) -> list[Path]:
    """Where a reservoir's source JRC raster may be."""
    candidates = [source_root / f"{slug}.tif", source_root / slug / "jrc_occurrence.tif", source_root / slug / "occurrence.tif"]
    if gid is None:
        gid = str(slug).split("_", 1)[0]
    if gid is not None and str(gid) != "nan":
        candidates.extend(sorted(source_root.glob(f"{int(gid)}_*.tif")))
        candidates.extend(sorted(source_root.glob(f"{int(gid)}_*/*.tif")))
    return candidates


def find_jrc_source(source_root: Path, slug: str, gid: Any = None) -> Path | None:
    seen: set[Path] = set()
    for path in jrc_source_candidates(source_root, slug, gid):
        if path in seen:
            continue
        seen.add(path)
        if path.exists():
            return path
    return None


def pick_template_pad(padded_archives_root: Path, slug: str, products: list[str]) -> dict[str, Any] | None:
    """The first padded raster (file-name order) of the first product that has one; read via /vsizip/."""
    for product in products:
        zip_path = padded_archives_root / f"opera-dswx-{product}" / f"{slug}.zip"
        if not zip_path.exists():
            continue
        with zipfile.ZipFile(zip_path) as z:
            members = sorted(n for n in z.namelist() if "dswx_pad/" in n.replace("\\", "/") and n.endswith("_pad.tif"))
        if members:
            return {"product": product, "zip_path": zip_path, "member": members[0], "path": f"/vsizip/{zip_path}/{members[0]}"}
    return None


def clip_align_jrc_to_template(source_jrc: Path, template_raster, out_path: Path, geom_4326, buffer_deg: float) -> Path:
    """Clip the source JRC raster and resample it (nearest neighbour) onto the reservoir grid.

    ``template_raster`` may also be a saved reservoir grid (dict)."""
    import rasterio
    from pyproj import Transformer
    from rasterio.mask import mask
    from rasterio.warp import Resampling, reproject
    from shapely.ops import transform as shp_transform

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(source_jrc) as src:
        src_crs = src.crs
        src_nodata = src.nodata if src.nodata is not None else 255
        geom_use = geom_4326.buffer(buffer_deg)
        if src_crs is not None and str(src_crs) != "EPSG:4326":
            tfm = Transformer.from_crs("EPSG:4326", src_crs, always_xy=True).transform
            geom_use = shp_transform(tfm, geom_use)
        clipped_arr, clipped_transform = mask(src, [geom_use.__geo_interface__], crop=True, nodata=src_nodata, filled=True)
        clipped_arr = clipped_arr[0]

    from .preprocess import _target

    ref = _target(template_raster)
    dst_arr = np.full((ref["height"], ref["width"]), src_nodata, dtype=clipped_arr.dtype)
    reproject(
        source=clipped_arr,
        destination=dst_arr,
        src_transform=clipped_transform,
        src_crs=src_crs,
        src_nodata=src_nodata,
        dst_transform=ref["transform"],
        dst_crs=ref["crs"],
        dst_nodata=src_nodata,
        resampling=Resampling.nearest,
    )
    out_meta = ref.get("meta") or {"crs": ref["crs"], "transform": ref["transform"], "width": ref["width"], "height": ref["height"]}
    out_meta.update(driver="GTiff", count=1, dtype=dst_arr.dtype, nodata=src_nodata, compress="deflate", tiled=True)

    with rasterio.open(out_path, "w", **out_meta) as dst:
        dst.write(dst_arr, 1)
    return out_path


def _align_task(task: tuple) -> dict[str, Any]:
    slug, gid, geom_wkb, source_root, padded_root, jrc_root, products, buffer_deg, overwrite, grid_file = task
    from shapely import wkb

    from .preprocess import read_grid

    try:
        source = find_jrc_source(Path(source_root), slug, gid)
        if source is None:
            return {"slug": slug, "status": "missing_jrc_source"}
        if grid_file and Path(grid_file).exists():  # the reservoir grid wins when it exists
            template = {"product": "grid", "path": read_grid(grid_file)}
        else:
            template = pick_template_pad(Path(padded_root), slug, products)
        if template is None:
            return {"slug": slug, "status": "missing_template", "source_jrc": str(source)}
        out_path = Path(jrc_root) / slug / JRC_ALIGNED_NAME
        if out_path.exists() and not overwrite and template["product"] == "grid":
            import rasterio

            from .preprocess import grid_matches_profile

            with rasterio.open(out_path) as src:
                on_grid = grid_matches_profile(template["path"], src.profile)
            if not on_grid:  # the reservoir grid changed since the JRC was aligned: realign
                clip_align_jrc_to_template(source, template["path"], out_path, wkb.loads(geom_wkb), buffer_deg)
                return {"slug": slug, "status": "realigned_new_grid", "source_jrc": str(source), "template_product": "grid",
                        "template_path": grid_file, "output_path": str(out_path)}
        if out_path.exists() and not overwrite:
            return {"slug": slug, "status": "exists", "source_jrc": str(source), "template_product": template["product"],
                    "template_path": template["path"], "output_path": str(out_path)}
        clip_align_jrc_to_template(source, template["path"], out_path, wkb.loads(geom_wkb), buffer_deg)
        return {"slug": slug, "status": "ok", "source_jrc": str(source), "template_product": template["product"],
                "template_path": grid_file if template["product"] == "grid" else template["path"], "output_path": str(out_path)}
    except Exception as exc:  # noqa: BLE001
        return {"slug": slug, "status": f"error: {exc}"}


def align_jrc(cfg: dict[str, Any], settings: PrepareSettings, slugs: list[str], *, overwrite: bool = False) -> pd.DataFrame:
    from .reservoirs import load_grand_reservoirs

    from .preprocess import grid_path, reservoir_grid_root

    lakes = load_grand_reservoirs(_without_run_filters(cfg), selected_reservoirs=slugs).set_index("slug")
    source_root = Path(get_cfg(cfg, "paths.jrc_source_root"))
    grid_root = reservoir_grid_root(cfg)
    tasks = [
        (slug, lakes.loc[slug, "source_id"], lakes.loc[slug, "geometry"].wkb, str(source_root),
         str(get_cfg(cfg, "paths.padded_archives_root")), str(get_cfg(cfg, "paths.jrc_root")),
         list(settings.jrc_template_products), settings.jrc_buffer_deg, overwrite, str(grid_path(grid_root, slug)))
        for slug in slugs if slug in lakes.index
    ]
    if settings.n_workers > 1:
        with ProcessPoolExecutor(max_workers=settings.n_workers) as ex:
            rows = list(ex.map(_align_task, tasks))
    else:
        rows = [_align_task(t) for t in tasks]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- command line

STEPS = ["grids", "align-jrc", "audit", "status", "masks", "ice-prescreen", "manifests"]


def run_prepare(cfg: dict[str, Any], args) -> int:
    settings = PrepareSettings.from_cfg(cfg)
    if args.workers:
        settings.n_workers = int(args.workers)
    steps = STEPS if args.steps == ["all"] else args.steps
    out_dir = Path(args.output_dir) if args.output_dir else manifest_dir(cfg)
    cache = out_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    prefix = settings.manifest_prefix
    padded_root = Path(get_cfg(cfg, "paths.padded_archives_root"))

    wanted = list(args.slug or [])

    def reservoir_table() -> pd.DataFrame:
        table = planning_catalog(cfg, settings)
        return table[table["slug"].isin(wanted)].reset_index(drop=True) if wanted else table

    catalog = reservoir_table()
    slugs_all = catalog["slug"].astype(str).tolist()
    print(f"reservoirs: {len(catalog)}; steps: {steps}", flush=True)

    status_path = cache / f"{prefix}_reservoir_status_flags.csv"
    if "grids" in steps:
        df = build_grids(cfg, settings, slugs_all, overwrite=args.overwrite)
        df.to_csv(cache / f"{prefix}_reservoir_grids_summary.csv", index=False)
        print("grids:", df["status"].value_counts().to_dict(), "| aligned JRC on grid:", df.get("jrc_on_grid", pd.Series(dtype=object)).value_counts(dropna=False).to_dict(), flush=True)
    if "align-jrc" in steps:
        df = align_jrc(cfg, settings, slugs_all, overwrite=args.overwrite)
        df.to_csv(cache / f"{prefix}_jrc_alignment_summary.csv", index=False)
        print("align-jrc:", df["status"].value_counts().to_dict(), flush=True)
        catalog = reservoir_table()  # the aligned rasters now exist
    eligible = sorted(catalog.loc[catalog["eligible_for_timeseries_audit"], "slug"].astype(str))
    print(f"with raw granules and aligned JRC: {len(eligible)}", flush=True)
    audit_df = pd.DataFrame()
    if "audit" in steps or "status" in steps:
        audit_df = run_audit(cfg, settings, eligible)
        for product in settings.audit_products:
            audit_df[audit_df["product"] == product].to_csv(cache / f"{prefix}_padded_archive_audit_{product}.csv", index=False)
        audit_df.to_csv(cache / f"{prefix}_padded_archive_audit_all_products.csv", index=False)
        print("audit:", audit_df.groupby("product")["status"].value_counts().to_dict(), flush=True)
    if "status" in steps:
        status_df = build_reservoir_status_flags(catalog, audit_df, settings, padded_root)
        status_df.to_csv(status_path, index=False)
        print(f"status: {int(status_df['timeseries_ready'].sum())} timeseries_ready -> {status_path}", flush=True)
    status_df = pd.read_csv(status_path) if status_path.exists() else None
    selected = selected_slugs(status_df) if status_df is not None else eligible
    if wanted:
        selected = [s for s in selected if s in set(wanted)]
    if "masks" in steps:
        df = build_masks(cfg, selected, rebuild=args.overwrite)
        df.to_csv(cache / f"{prefix}_mask_cache_summary.csv", index=False)
        print("masks:", df["status"].value_counts().to_dict(), flush=True)
    if "ice-prescreen" in steps:
        df = ice_prescreen_lake_ice_days(cfg, selected, settings) if settings.ice_rule == "lake_ice_days" else ice_prescreen(cfg, selected)
        df.to_csv(cache / f"{prefix}_era5_ice_prescreen.csv", index=False)
        write_lines(out_dir / f"{prefix}_era5_ice_candidate_slugs.txt", ice_candidates(df))
        print(f"ice-prescreen: {int(df['era5_prescreen_active'].sum())} candidate(s)", flush=True)
    if "manifests" in steps:
        print("manifests:", write_manifests(out_dir, selected, settings), flush=True)
    return 0
