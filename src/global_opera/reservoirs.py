"""Reservoir table for a run: catalog rows plus where each reservoir's archives and JRC raster are."""

from __future__ import annotations

import difflib
from pathlib import Path
import re
import time
from typing import Any

import geopandas as gpd
import pandas as pd
from tqdm.auto import tqdm

from .catalog import CatalogSpec, load_catalog, slugify_name
from .config import get_cfg


def slugify_grand_name(text: Any) -> str:
    return slugify_name(text)


def _default_jrc_root(run_root: Path) -> Path:
    return run_root / "jrc_data"


def _default_archives_root(run_root: Path) -> Path:
    return run_root / "opera_archives"


def _iter_progress(iterable, *, enabled: bool, desc: str, total: int | None = None):
    if enabled:
        return tqdm(iterable, desc=desc, total=total)
    return iterable


def _log_progress(enabled: bool, message: str) -> None:
    if enabled:
        print(message, flush=True)


def _discover_jrc_files(jrc_root: Path, *, progress: bool = False) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not jrc_root.exists():
        return out

    for tif in _iter_progress(jrc_root.glob("*.tif"), enabled=progress, desc="Discover JRC root TIFFs"):
        out[tif.stem] = tif

    for subdir in _iter_progress(jrc_root.iterdir(), enabled=progress, desc="Discover nested JRC dirs"):
        if not subdir.is_dir():
            continue
        nested = subdir / "jrc_occurrence_clipped_same_grid.tif"
        if nested.exists():
            out[subdir.name] = nested

    return out


def _best_reservoir_name(row: pd.Series) -> str:
    if "RES_NAME" in row and pd.notna(row["RES_NAME"]) and str(row["RES_NAME"]).strip():
        return str(row["RES_NAME"])
    if "DAM_NAME" in row and pd.notna(row["DAM_NAME"]) and str(row["DAM_NAME"]).strip():
        return str(row["DAM_NAME"])
    if "GRAND_ID" in row and pd.notna(row["GRAND_ID"]):
        return str(row["GRAND_ID"])
    raise ValueError("Could not determine reservoir name for GRanD row.")


def build_grand_slug(row: pd.Series) -> str:
    if "GRAND_ID" not in row or pd.isna(row["GRAND_ID"]):
        raise ValueError("Expected GRAND_ID in GRanD reservoir row.")
    name_slug = slugify_grand_name(_best_reservoir_name(row))
    return f"{int(row['GRAND_ID'])}_{name_slug}"


def resolve_slug(lakes: gpd.GeoDataFrame, slug: str) -> str:
    """Resolve a user-provided slug/name variant to the canonical GRanD slug."""
    raw = str(slug).strip()
    slugs = lakes["slug"].dropna().astype(str).tolist()
    slug_set = set(slugs)
    if raw in slug_set:
        return raw

    normalized = slugify_grand_name(raw)
    if normalized in slug_set:
        return normalized

    matches: list[str] = []
    id_only_match = re.fullmatch(r"\d+", normalized)
    if id_only_match:
        id_matches = [item for item in slugs if item.startswith(f"{normalized}_")]
        if len(id_matches) == 1:
            return id_matches[0]
        matches = id_matches
    elif (id_name_match := re.match(r"^(\d+)[_-]+(.+)$", normalized)):
        grand_id, name_part = id_name_match.groups()
        id_matches = [item for item in slugs if item.startswith(f"{grand_id}_")]
        name_matches = [item for item in id_matches if item.split("_", 1)[-1] == name_part]
        if len(name_matches) == 1:
            return name_matches[0]
        if len(id_matches) == 1:
            return id_matches[0]
        matches = name_matches or id_matches
    else:
        name_matches = [item for item in slugs if item.split("_", 1)[-1] == normalized]
        if len(name_matches) == 1:
            return name_matches[0]
        contains_matches = [item for item in slugs if normalized and normalized in item.split("_", 1)[-1]]
        if len(contains_matches) == 1:
            return contains_matches[0]
        matches = name_matches or contains_matches

    suggestions = matches[:5] or difflib.get_close_matches(normalized, slugs, n=5, cutoff=0.45)
    suffix = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
    raise KeyError(f"Reservoir slug not found: {raw}.{suffix}")


def _jrc_candidate_paths(jrc_root: Path, slug: str) -> list[Path]:
    return [
        jrc_root / f"{slug}.tif",
        jrc_root / slug / "jrc_occurrence_clipped_same_grid.tif",
    ]


def _jrc_path_for_slug(jrc_root: Path, slug: str) -> Path | None:
    for path in _jrc_candidate_paths(jrc_root, slug):
        if path.exists():
            return path
    return None


def _bool_from_cache(value: Any) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y"}


def _bool_cache_series(series: pd.Series) -> pd.Series:
    return series.map(_bool_from_cache).fillna(False).astype(bool)


def _nonempty_text_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series("", index=df.index, dtype="string")
    return df[column].fillna("").astype(str).str.strip()


def _add_slug_columns(lakes: gpd.GeoDataFrame, *, progress: bool = False) -> gpd.GeoDataFrame:
    grand_ids = pd.to_numeric(lakes["GRAND_ID"], errors="raise").astype(int)
    res_names = _nonempty_text_series(lakes, "RES_NAME")
    dam_names = _nonempty_text_series(lakes, "DAM_NAME")
    best_names = res_names.where(res_names.ne(""), dam_names.where(dam_names.ne(""), grand_ids.astype(str)))

    name_iter = _iter_progress(best_names.tolist(), enabled=progress, desc="Slugify reservoir names", total=len(best_names))
    name_slugs = [slugify_grand_name(name) for name in name_iter]
    slug_iter = _iter_progress(
        zip(grand_ids.tolist(), name_slugs),
        enabled=progress,
        desc="Build reservoir slugs",
        total=len(name_slugs),
    )

    lakes["res_name_slug"] = name_slugs
    lakes["slug"] = [f"{grand_id}_{name_slug}" for grand_id, name_slug in slug_iter]
    return lakes


def _path_exists_list(paths: pd.Series, *, progress: bool, desc: str) -> list[bool]:
    path_iter = _iter_progress(paths.tolist(), enabled=progress, desc=desc, total=len(paths))
    out: list[bool] = []
    for path in path_iter:
        if path is None or pd.isna(path):
            out.append(False)
        else:
            out.append(Path(path).exists())
    return out


def _load_reservoir_status_cache(path: str | Path) -> pd.DataFrame:
    cache_path = Path(path)
    if not cache_path.exists():
        raise FileNotFoundError(f"Configured reservoir status cache does not exist: {cache_path}")
    cache = pd.read_csv(cache_path)
    if "slug" not in cache.columns:
        raise ValueError(f"Reservoir status cache must contain a 'slug' column: {cache_path}")
    cache["slug"] = cache["slug"].astype(str)

    rename_map = {
        "has_raw_hls_archive": "has_hls_archive",
        "has_raw_s1_archive": "has_s1_archive",
        "raw_hls_archive_path": "hls_archive_path",
        "raw_s1_archive_path": "s1_archive_path",
        "hls_preprocessed": "has_hls_preprocessed",
        "s1_preprocessed": "has_s1_preprocessed",
    }
    cache = cache.rename(columns={k: v for k, v in rename_map.items() if k in cache.columns and v not in cache.columns})
    return cache.drop_duplicates("slug", keep="last")


def _apply_reservoir_status_cache(
    lakes: gpd.GeoDataFrame,
    cache: pd.DataFrame,
    *,
    jrc_root: Path | None = None,
) -> gpd.GeoDataFrame:
    out = lakes.copy()
    by_slug = cache.set_index("slug", drop=False)

    path_cols = [
        "hls_archive_path",
        "s1_archive_path",
        "jrc_path",
        "hls_padded_archive_path",
        "s1_padded_archive_path",
    ]
    bool_cols = [
        "has_hls_archive",
        "has_s1_archive",
        "has_jrc",
        "has_hls_preprocessed",
        "has_s1_preprocessed",
    ]
    extra_cols = [
        "hls_preprocess_status",
        "s1_preprocess_status",
        "hls_n_raw_dates",
        "hls_n_pad_dates",
        "hls_n_missing_pad_dates",
        "s1_n_raw_dates",
        "s1_n_pad_dates",
        "s1_n_missing_pad_dates",
        "timeseries_ready",
    ]

    for col in path_cols + extra_cols:
        if col in cache.columns:
            mapped = out["slug"].map(by_slug[col])
            if col in out.columns:
                out[col] = mapped.combine_first(out[col])
            else:
                out[col] = mapped

    for col in bool_cols:
        if col in cache.columns:
            out[col] = _bool_cache_series(out["slug"].map(by_slug[col]))
        elif col not in out.columns:
            out[col] = False

    # The configured root is authoritative. Status caches contain absolute paths,
    # which otherwise become stale whenever the aligned JRC directory is moved.
    if jrc_root is not None:
        out["jrc_path"] = out["slug"].map(
            lambda slug: jrc_root / str(slug) / "jrc_occurrence_clipped_same_grid.tif"
        )

    return out


def load_grand_reservoirs(
    cfg: dict[str, Any],
    *,
    selected_reservoirs: list[str] | tuple[str, ...] | None = None,
    verbose: bool | None = None,
    progress: bool | None = None,
) -> gpd.GeoDataFrame:
    base_dir = Path(get_cfg(cfg, "paths.base_dir", "."))
    run_root = Path(get_cfg(cfg, "paths.run_root", base_dir / "data" / "global-opera_run1"))
    spec = CatalogSpec.from_cfg(cfg)
    jrc_root = Path(get_cfg(cfg, "paths.jrc_root", _default_jrc_root(run_root)))
    archives_root = Path(get_cfg(cfg, "paths.opera_archives_root", _default_archives_root(run_root)))
    status_cache_path = get_cfg(cfg, "paths.reservoir_status_cache", None)
    verbose = bool(get_cfg(cfg, "runtime.verbose", False)) if verbose is None else bool(verbose)
    progress = bool(get_cfg(cfg, "runtime.progress", verbose)) if progress is None else bool(progress)
    show_steps = verbose or progress

    t0 = time.perf_counter()
    stage_t0 = time.perf_counter()
    _log_progress(show_steps, f"Loading reservoir catalog [{spec.dataset}]: {spec.path}")
    lakes = load_catalog(spec)
    _log_progress(
        show_steps,
        f"Loaded reservoir catalog: {len(lakes)} reservoir(s) with slugs, took {time.perf_counter() - stage_t0:.1f}s",
    )

    selected = list(selected_reservoirs or get_cfg(cfg, "selection.reservoirs", []) or [])
    if selected:
        stage_t0 = time.perf_counter()
        slugs = lakes["slug"].dropna().astype(str)
        slug_set = set(slugs.tolist())
        raw_selected = [str(item).strip() for item in selected]
        wanted = {item for item in raw_selected if item in slug_set}
        unresolved = [item for item in raw_selected if item not in slug_set]
        unresolved_iter = _iter_progress(
            unresolved,
            enabled=progress,
            desc="Resolve non-exact reservoir selectors",
            total=len(unresolved),
        )
        wanted.update(resolve_slug(lakes, item) for item in unresolved_iter)
        lakes = lakes[lakes["slug"].isin(wanted)].copy()
        _log_progress(
            show_steps,
            f"Filtered reservoir table to {len(lakes)} requested slug(s), took {time.perf_counter() - stage_t0:.1f}s",
        )

    stage_t0 = time.perf_counter()
    b = lakes.geometry.bounds
    lakes["bbox"] = list(b.itertuples(index=False, name=None))
    _log_progress(show_steps, f"Built reservoir bounding boxes, took {time.perf_counter() - stage_t0:.1f}s")

    hls_root = archives_root / "opera-dswx-hls"
    s1_root = archives_root / "opera-dswx-s1"

    lakes["hls_archive_path"] = lakes["slug"].map(lambda slug: hls_root / f"{slug}.zip")
    lakes["s1_archive_path"] = lakes["slug"].map(lambda slug: s1_root / f"{slug}.zip")

    if status_cache_path:
        stage_t0 = time.perf_counter()
        _log_progress(show_steps, f"Loading reservoir status cache: {status_cache_path}")
        lakes = _apply_reservoir_status_cache(
            lakes,
            _load_reservoir_status_cache(status_cache_path),
            jrc_root=jrc_root,
        )
        _log_progress(show_steps, f"Applied reservoir status cache, took {time.perf_counter() - stage_t0:.1f}s")
    else:
        if selected:
            stage_t0 = time.perf_counter()
            _log_progress(show_steps, f"Checking selected JRC rasters under: {jrc_root}")
            slug_iter = _iter_progress(
                lakes["slug"].astype(str).tolist(),
                enabled=progress,
                desc="Check selected JRC rasters",
                total=len(lakes),
            )
            lakes["jrc_path"] = [_jrc_path_for_slug(jrc_root, slug) for slug in slug_iter]
            _log_progress(show_steps, f"Checked selected JRC rasters, took {time.perf_counter() - stage_t0:.1f}s")
        else:
            stage_t0 = time.perf_counter()
            _log_progress(show_steps, f"Discovering JRC rasters under: {jrc_root}")
            jrc_map = _discover_jrc_files(jrc_root, progress=progress)
            lakes["jrc_path"] = lakes["slug"].map(lambda slug: jrc_map.get(str(slug)))
            _log_progress(show_steps, f"Discovered {len(jrc_map)} JRC raster(s), took {time.perf_counter() - stage_t0:.1f}s")

        stage_t0 = time.perf_counter()
        lakes["has_hls_archive"] = _path_exists_list(
            lakes["hls_archive_path"],
            progress=progress,
            desc="Check raw HLS archives",
        )
        lakes["has_s1_archive"] = _path_exists_list(
            lakes["s1_archive_path"],
            progress=progress,
            desc="Check raw S1 archives",
        )
        lakes["has_jrc"] = _path_exists_list(lakes["jrc_path"], progress=progress, desc="Check JRC paths")
        lakes["has_hls_preprocessed"] = False
        lakes["has_s1_preprocessed"] = False
        _log_progress(show_steps, f"Built raw archive/JRC existence flags, took {time.perf_counter() - stage_t0:.1f}s")

    require_jrc = bool(get_cfg(cfg, "selection.require_jrc", True))
    if require_jrc:
        stage_t0 = time.perf_counter()
        missing_jrc = lakes[~lakes["has_jrc"]].copy()
        if selected and not missing_jrc.empty:
            details = []
            for slug in missing_jrc["slug"].dropna().astype(str).tolist():
                candidates = ", ".join(str(path) for path in _jrc_candidate_paths(jrc_root, slug))
                details.append(f"  - {slug}: checked {candidates}")
            raise FileNotFoundError(
                "Missing required aligned JRC raster(s) for requested reservoir(s).\n"
                f"Configured jrc_root: {jrc_root}\n"
                + "\n".join(details)
                + "\nRun the JRC alignment step for these slug(s), or set selection.require_jrc=false only for diagnostics."
            )
        lakes = lakes[lakes["has_jrc"]].copy()
        _log_progress(show_steps, f"Applied require_jrc filter, took {time.perf_counter() - stage_t0:.1f}s")

    if show_steps:
        elapsed = time.perf_counter() - t0
        print(f"Loaded reservoir table: {len(lakes)} row(s) after filters in {elapsed:.1f}s", flush=True)

    return lakes.reset_index(drop=True)


def get_reservoir_row(lakes: gpd.GeoDataFrame, slug: str) -> pd.Series:
    canonical_slug = resolve_slug(lakes, slug)
    sel = lakes[lakes["slug"] == canonical_slug]
    if sel.empty:
        raise KeyError(f"Reservoir slug not found: {slug}")
    return sel.iloc[0]
