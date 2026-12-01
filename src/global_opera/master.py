"""Per-reservoir driver: preprocessing (mosaic, clip, pad) and the scene-by-scene area time series."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import time
from typing import Any

import pandas as pd

from .config import get_cfg
from .io_utils import write_json
from .preprocess import (
    archive_and_cleanup_slug,
    build_buffered_geom_lookup,
    preprocess_slug_from_cfg,
    raw_available,
    slug_work_dir,
    stage_slug_for_processing,
)
from .reservoirs import get_reservoir_row, load_grand_reservoirs, resolve_slug
from .shoreline_timeseries import run_slug_timeseries


def _log_message(log_path: Path, message: str, *, verbose: bool = False) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = f"{pd.Timestamp.now().isoformat()} | {message}"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    if verbose:
        print(message, flush=True)


@contextmanager
def _timed_step(label: str, *, verbose: bool = False, log_path: Path | None = None):
    t0 = time.perf_counter()
    if log_path is not None:
        _log_message(log_path, f"{label} starting", verbose=verbose)
    elif verbose:
        print(f"{label} starting", flush=True)
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        if log_path is not None:
            _log_message(log_path, f"{label} ended, took {elapsed:.1f}s", verbose=verbose)
        elif verbose:
            print(f"{label} ended, took {elapsed:.1f}s", flush=True)


def _parse_slug_file(path: str | None) -> list[str]:
    if not path:
        return []
    slug_path = Path(path)
    return [line.strip() for line in slug_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _requested_slugs(args: argparse.Namespace) -> list[str]:
    selected: list[str] = []
    if args.slug:
        selected.extend(args.slug)
    selected.extend(_parse_slug_file(args.slug_file))
    return selected


def _has_input(cfg: dict[str, Any], row: pd.Series, slug: str, run_root: Path) -> bool:
    """Raw granules (tile store index or raw archive) or an already padded archive exist for this reservoir."""
    padded_root = get_cfg(cfg, "paths.padded_archives_root", None)
    for product in ("hls", "s1"):
        if not _product_enabled(cfg, product):
            continue
        if raw_available(cfg, row, run_root=run_root, product=product, slug=slug):
            return True
        if padded_root is not None and (Path(padded_root) / f"opera-dswx-{product}" / f"{slug}.zip").exists():
            return True
    return False


def _select_slugs(args: argparse.Namespace, lakes, cfg: dict[str, Any], run_root: Path) -> list[str]:
    """Reservoirs named on the command line, else selection.reservoirs, else every reservoir with input data."""
    selected = _requested_slugs(args)
    if selected:
        return [resolve_slug(lakes, slug) for slug in selected]
    slugs = lakes["slug"].dropna().astype(str).tolist()
    if get_cfg(cfg, "selection.reservoirs", None):
        return slugs  # the table is already limited to them
    by_slug = lakes.set_index("slug", drop=False)
    return [slug for slug in slugs if _has_input(cfg, by_slug.loc[slug], slug, run_root)]


def _product_enabled(cfg: dict[str, Any], product: str) -> bool:
    if product == "hls":
        return bool(get_cfg(cfg, "datasets.hls.enabled", True))
    if product == "s1":
        return bool(get_cfg(cfg, "datasets.s1.enabled", True))
    raise ValueError(product)


def _row_bool(row: pd.Series, column: str, default: bool = False) -> bool:
    if column not in row or pd.isna(row[column]):
        return default
    value = row[column]
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y"}


def _has_product_for_timeseries(row: pd.Series, product: str) -> bool:
    preprocessed_col = f"has_{product}_preprocessed"
    archive_col = f"has_{product}_archive"
    if preprocessed_col in row.index:
        return _row_bool(row, preprocessed_col)
    return _row_bool(row, archive_col)


def _archive_after_master(cfg: dict[str, Any], args: argparse.Namespace) -> bool:
    if args.keep_staged:
        return False
    return bool(get_cfg(cfg, "preprocess.archive_after_master", True))


def _archive_include_dirs_for_product(
    cfg: dict[str, Any],
    *,
    work_dir: Path,
    product: str,
) -> list[str] | None:
    configured = get_cfg(cfg, "preprocess.archive_include_dirs", None)
    if configured is None:
        return None
    names = [str(item) for item in configured]
    if product == "s1":
        names.append(str(get_cfg(cfg, "algorithm.s1_scene_dir", "dswx_agg")))
    names = list(dict.fromkeys(name.strip("/\\") for name in names if name))
    existing = [name for name in names if (work_dir / name).exists()]
    return existing or None


def _stage_existing_padded_data_for_timeseries(
    cfg: dict[str, Any],
    *,
    run_root: Path,
    slug: str,
    product: str,
) -> bool:
    work_dir = slug_work_dir(run_root, product, slug)
    if work_dir.exists():
        return False

    stage_slug_for_processing(
        run_root=run_root,
        product=product,
        slug=slug,
        force_restage=bool(get_cfg(cfg, "preprocess.force_restage", False)),
        archive_root=get_cfg(cfg, "paths.padded_archives_root", get_cfg(cfg, "paths.opera_archives_root", None)),
    )
    return True


def run_master(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Path]:
    if args.preprocess_only and args.timeseries_only:
        raise ValueError("Choose at most one of --preprocess-only or --timeseries-only.")

    cfg.setdefault("runtime", {})
    cfg["runtime"]["verbose"] = bool(args.verbose)
    cfg["runtime"]["debug"] = bool(args.debug) or bool(cfg["runtime"].get("debug", False))
    if "algorithm" not in cfg:
        cfg["algorithm"] = {}
    # --debug can switch the debug rasters on; it must not switch off what the config asks for
    cfg["algorithm"]["save_temporal_debug_rasters"] = bool(args.debug) or bool(cfg["algorithm"].get("save_temporal_debug_rasters", False))

    run_root = Path(get_cfg(cfg, "paths.run_root"))
    results_root = Path(get_cfg(cfg, "paths.results_root"))
    results_root.mkdir(parents=True, exist_ok=True)
    verbose = bool(get_cfg(cfg, "runtime.verbose", False))

    requested_slugs = _requested_slugs(args)
    with _timed_step("Reservoir table loading", verbose=verbose):
        lakes = load_grand_reservoirs(cfg, selected_reservoirs=requested_slugs or None, verbose=verbose)
    if verbose:
        print(f"Loaded {len(lakes)} reservoir row(s) with JRC support", flush=True)

    geom_lookup = None
    lakes_crs = lakes.crs.to_string() if lakes.crs is not None else None
    if not args.timeseries_only:
        with _timed_step("Reservoir buffer geometry lookup", verbose=verbose):
            geom_lookup, lakes_crs = build_buffered_geom_lookup(
                lakes,
                buffer_deg=float(get_cfg(cfg, "preprocess.buffer_deg", 0.01)),
            )
    elif verbose:
        print("Reservoir buffer geometry lookup skipped for --timeseries-only", flush=True)

    slugs = _select_slugs(args, lakes, cfg, run_root)
    if args.limit and args.limit > 0:
        slugs = slugs[: args.limit]
    if verbose:
        print(f"Selected {len(slugs)} reservoir(s) for this run: {', '.join(slugs[:10])}", flush=True)

    summary_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []

    for slug in slugs:
        slug_dir = results_root / slug
        slug_dir.mkdir(parents=True, exist_ok=True)
        log_path = slug_dir / "run.log"
        row = get_reservoir_row(lakes, slug)
        preprocess_outputs: list[dict[str, Any]] = []
        did_preprocess_hls = False
        did_preprocess_s1 = False
        staged_hls_for_timeseries = False
        staged_s1_for_timeseries = False
        _log_message(
            log_path,
            f"Starting slug={slug} preprocess_only={bool(args.preprocess_only)} timeseries_only={bool(args.timeseries_only)}",
            verbose=verbose,
        )
        slug_t0 = time.perf_counter()
        try:
            if not args.timeseries_only:
                if _product_enabled(cfg, "hls") and raw_available(cfg, row, run_root=run_root, product="hls", slug=slug):
                    with _timed_step("Preprocessing HLS rasters", verbose=verbose, log_path=log_path):
                        out = preprocess_slug_from_cfg(
                            cfg,
                            run_root=run_root,
                            product="hls",
                            slug=slug,
                            reservoirs_gdf=lakes,
                            geom_lookup=geom_lookup,
                            lakes_crs=lakes_crs,
                            archive_after=False,
                            cleanup_work_dir=False,
                        )
                    preprocess_outputs.append(out)
                    did_preprocess_hls = True

                if _product_enabled(cfg, "s1") and raw_available(cfg, row, run_root=run_root, product="s1", slug=slug):
                    with _timed_step("Preprocessing S1 rasters", verbose=verbose, log_path=log_path):
                        out = preprocess_slug_from_cfg(
                            cfg,
                            run_root=run_root,
                            product="s1",
                            slug=slug,
                            reservoirs_gdf=lakes,
                            geom_lookup=geom_lookup,
                            lakes_crs=lakes_crs,
                            archive_after=False,
                            cleanup_work_dir=False,
                        )
                    preprocess_outputs.append(out)
                    did_preprocess_s1 = True
            else:
                if _product_enabled(cfg, "hls") and _has_product_for_timeseries(row, "hls"):
                    with _timed_step("Staging HLS archive for timeseries-only run", verbose=verbose, log_path=log_path):
                        staged_hls_for_timeseries = _stage_existing_padded_data_for_timeseries(
                            cfg,
                            run_root=run_root,
                            slug=slug,
                            product="hls",
                        )
                if _product_enabled(cfg, "s1") and _has_product_for_timeseries(row, "s1"):
                    with _timed_step("Staging S1 archive for timeseries-only run", verbose=verbose, log_path=log_path):
                        staged_s1_for_timeseries = _stage_existing_padded_data_for_timeseries(
                            cfg,
                            run_root=run_root,
                            slug=slug,
                            product="s1",
                        )

            out_df = None
            reservoir_name = str(row.get("reservoir_name") or row.get("RES_NAME") or row.get("DAM_NAME") or slug)
            if not args.preprocess_only:
                with _timed_step("Running shoreline-matching timeseries pipeline", verbose=verbose, log_path=log_path):
                    out_df, reservoir_name = run_slug_timeseries(
                        cfg,
                        slug=slug,
                        lakes_gdf=lakes,
                        run_root=run_root,
                        results_root=results_root,
                    )
                scene_error_count = int(out_df["error"].notna().sum()) if ("error" in out_df.columns) else 0
                _log_message(
                    log_path,
                    f"Timeseries complete: n_rows={len(out_df)} scene_error_count={scene_error_count}",
                    verbose=verbose,
                )
            else:
                scene_error_count = 0

            archive_paths: list[str] = []
            if _archive_after_master(cfg, args):
                output_archive_root = get_cfg(cfg, "paths.padded_archives_root", None)
                if (did_preprocess_hls or staged_hls_for_timeseries) and slug_work_dir(run_root, "hls", slug).exists():
                    hls_work_dir = slug_work_dir(run_root, "hls", slug)
                    with _timed_step("Archiving HLS work directory", verbose=verbose, log_path=log_path):
                        arch = archive_and_cleanup_slug(
                            run_root=run_root,
                            product="hls",
                            slug=slug,
                            zip_mode=str(get_cfg(cfg, "preprocess.zip_mode", "stored")),
                            compresslevel=get_cfg(cfg, "preprocess.zip_compresslevel", None),
                            remove_work_dir=bool(get_cfg(cfg, "preprocess.cleanup_work_dir", True)),
                            overwrite_archive=bool(get_cfg(cfg, "preprocess.overwrite_archive", True)),
                            archive_root=output_archive_root,
                            include_dirs=_archive_include_dirs_for_product(
                                cfg,
                                work_dir=hls_work_dir,
                                product="hls",
                            ),
                        )
                    archive_paths.append(str(arch))
                if (did_preprocess_s1 or staged_s1_for_timeseries) and slug_work_dir(run_root, "s1", slug).exists():
                    s1_work_dir = slug_work_dir(run_root, "s1", slug)
                    with _timed_step("Archiving S1 work directory", verbose=verbose, log_path=log_path):
                        arch = archive_and_cleanup_slug(
                            run_root=run_root,
                            product="s1",
                            slug=slug,
                            zip_mode=str(get_cfg(cfg, "preprocess.zip_mode", "stored")),
                            compresslevel=get_cfg(cfg, "preprocess.zip_compresslevel", None),
                            remove_work_dir=bool(get_cfg(cfg, "preprocess.cleanup_work_dir", True)),
                            overwrite_archive=bool(get_cfg(cfg, "preprocess.overwrite_archive", True)),
                            archive_root=output_archive_root,
                            include_dirs=_archive_include_dirs_for_product(
                                cfg,
                                work_dir=s1_work_dir,
                                product="s1",
                            ),
                        )
                    archive_paths.append(str(arch))

            write_json(
                slug_dir / "run_metadata.json",
                {
                    "slug": slug,
                    "reservoir_name": reservoir_name,
                    "preprocess_only": bool(args.preprocess_only),
                    "timeseries_only": bool(args.timeseries_only),
                    "archives_written": archive_paths,
                    "staged_hls_for_timeseries": staged_hls_for_timeseries,
                    "staged_s1_for_timeseries": staged_s1_for_timeseries,
                    "preprocess_outputs": preprocess_outputs,
                },
            )

            summary_rows.append(
                {
                    "slug": slug,
                    "reservoir_name": reservoir_name,
                    "n_scenes": int(len(out_df)) if out_df is not None else None,
                    "n_hls": int((out_df["product"] == "dswx-hls").sum()) if out_df is not None else None,
                    "n_s1": int((out_df["product"] == "dswx-s1").sum()) if out_df is not None else None,
                    "scene_error_count": scene_error_count,
                    "preprocessed_hls": did_preprocess_hls,
                    "preprocessed_s1": did_preprocess_s1,
                    "staged_hls_for_timeseries": staged_hls_for_timeseries,
                    "staged_s1_for_timeseries": staged_s1_for_timeseries,
                    "status": "ok_with_scene_errors" if scene_error_count > 0 else "ok",
                    "error": None,
                }
            )
            _log_message(log_path, f"Finished slug={slug}, total took {time.perf_counter() - slug_t0:.1f}s", verbose=verbose)
            _log_message(log_path, f"Slug finished successfully with status={summary_rows[-1]['status']}", verbose=verbose)
        except Exception as exc:
            _log_message(log_path, f"Slug failed with error: {exc}", verbose=verbose)
            failure_rows.append({"slug": slug, "error": str(exc)})
            summary_rows.append(
                {
                    "slug": slug,
                    "reservoir_name": None,
                    "n_scenes": None,
                    "n_hls": None,
                    "n_s1": None,
                    "scene_error_count": None,
                    "preprocessed_hls": did_preprocess_hls,
                    "preprocessed_s1": did_preprocess_s1,
                    "staged_hls_for_timeseries": staged_hls_for_timeseries,
                    "staged_s1_for_timeseries": staged_s1_for_timeseries,
                    "status": "failed",
                    "error": str(exc),
                }
            )
            if not bool(get_cfg(cfg, "batch.continue_on_error", True)):
                raise

    summary_df_path = results_root / "master_summary.csv"
    failure_df_path = results_root / "master_failures.csv"
    pd.DataFrame(summary_rows).to_csv(summary_df_path, index=False)
    pd.DataFrame(failure_rows).to_csv(failure_df_path, index=False)
    return {"summary_csv": summary_df_path, "failures_csv": failure_df_path}
