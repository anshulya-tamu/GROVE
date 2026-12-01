"""One command for the whole chain: ``python -m global_opera run --config C --stages ...``.

Stages, always run in this order (pick any subset):

    download     CMR search + download of the catalog's granules into the tile store
    preprocess   mosaic / clip / pad raw granules -> padded archives;
                 HLS defines and saves each reservoir's grid, S1 is padded onto it
    prepare      grids, align-jrc, audit, status, masks, ice-prescreen, manifests (``--prepare-steps``);
                 needs the padded archives (JRC alignment, masks and the ice prescreen use them)
    daily-hls    daily run on HLS only -> paths.hls_results_root               (ice target for S1)
    s1-agg       S1 dswx_agg rasters from padded S1 + HLS daily table + JRC
    daily        daily run with the config's products -> paths.results_root

Earth Engine exports (JRC source, ERA5) are submitted separately with
``python -m global_opera earth-engine`` because they finish asynchronously on Google Drive.
Each run writes ``<results_root>/_runs/<time>.json`` with the stages, timings and resolved config.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import get_cfg

STAGES = ["download", "preprocess", "prepare", "daily-hls", "s1-agg", "daily"]


def hls_only_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """The daily config restricted to HLS, writing to paths.hls_results_root."""
    out = copy.deepcopy(cfg)
    out.setdefault("algorithm", {})["include_s1"] = False
    out.setdefault("datasets", {}).setdefault("s1", {})["enabled"] = False
    hls_root = get_cfg(cfg, "paths.hls_results_root", None)
    if hls_root is None:
        raise ValueError("Stage daily-hls needs paths.hls_results_root (where S1 aggregation reads the HLS daily table)")
    out["paths"]["results_root"] = hls_root
    return out


def _master_args(args: argparse.Namespace, *, preprocess_only: bool = False, timeseries_only: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        config=args.config,
        slug=list(args.slug or []),
        slug_file=args.slug_file,
        limit=args.limit,
        preprocess_only=preprocess_only,
        timeseries_only=timeseries_only,
        keep_staged=args.keep_staged,
        verbose=args.verbose,
        debug=bool(getattr(args, "debug", False)),
    )


def _failed_reservoirs(summary_csv: Path) -> list[dict[str, Any]]:
    """Reservoirs a stage could not process (status 'failed' in its summary table)."""
    import pandas as pd

    if not summary_csv.exists() or summary_csv.stat().st_size == 0:
        return []
    try:
        table = pd.read_csv(summary_csv)
    except pd.errors.EmptyDataError:  # no reservoir was processed
        return []
    if "status" not in table.columns:
        return []
    failed = table[table["status"].astype(str).eq("failed")]
    return failed[["slug", "error"]].to_dict("records") if "error" in failed else failed[["slug"]].to_dict("records")


def run_pipeline(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    from .master import run_master

    stages = STAGES if args.stages == ["all"] else [s for s in STAGES if s in set(args.stages)]
    unknown = sorted(set(args.stages) - set(STAGES) - {"all"})
    if unknown:
        raise ValueError(f"Unknown stage(s) {unknown}; choose from {STAGES}")
    record: dict[str, Any] = {"started": datetime.now().isoformat(timespec="seconds"), "stages": [], "config": cfg}
    print(f"stages: {' -> '.join(stages)}", flush=True)

    for stage in stages:
        t0 = time.perf_counter()
        print(f"\n=== {stage} ===", flush=True)
        if stage == "download":
            from .download import run_download

            code = run_download(cfg, argparse.Namespace(product="all", slug=args.slug, search_only=False, workers=0))
        elif stage == "prepare":
            from .prepare_inputs import run_prepare

            code = run_prepare(
                cfg,
                argparse.Namespace(steps=args.prepare_steps, slug=args.slug, output_dir=None, overwrite=False, workers=0),
            )
        elif stage == "preprocess":
            # preprocessing comes before `prepare`, so it must not need what `prepare` writes
            # (status table, masks, aligned JRC)
            from .prepare_inputs import _without_run_filters

            outputs = run_master(_without_run_filters(copy.deepcopy(cfg)), _master_args(args, preprocess_only=True))
            code = 0
        elif stage == "daily-hls":
            outputs = run_master(hls_only_config(cfg), _master_args(args, timeseries_only=True))
            code = 0
        elif stage == "s1-agg":
            from .s1_aggregation import run_s1_aggregation

            outputs = run_s1_aggregation(
                copy.deepcopy(cfg),
                argparse.Namespace(slug=args.slug, slug_file=args.slug_file, limit=args.limit, max_scenes=0,
                                   overwrite=args.overwrite, no_archive=False, keep_work=False, verbose=args.verbose),
            )
            code = 0
        else:  # daily
            outputs = run_master(copy.deepcopy(cfg), _master_args(args, timeseries_only=True))
            code = 0
        failed = _failed_reservoirs(Path(outputs["summary_csv"])) if stage in {"preprocess", "daily-hls", "s1-agg", "daily"} else []
        elapsed = time.perf_counter() - t0
        record["stages"].append({"stage": stage, "seconds": round(elapsed, 1), "exit_code": code,
                                 "n_failed_reservoirs": len(failed), "failed": failed[:50]})
        print(f"=== {stage} done in {elapsed:.0f}s (exit {code}) ===", flush=True)
        if failed:
            print(f"WARNING: {stage} failed for {len(failed)} reservoir(s): "
                  + "; ".join(f"{f['slug']}: {str(f.get('error'))[:80]}" for f in failed[:5])
                  + (" ..." if len(failed) > 5 else "") + f"\n         details: {outputs['summary_csv']}", flush=True)
        if code:
            break

    record["finished"] = datetime.now().isoformat(timespec="seconds")
    runs = Path(get_cfg(cfg, "paths.results_root")) / "_runs"
    runs.mkdir(parents=True, exist_ok=True)
    out = runs / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    print(f"\nrun record: {out}")
    n_failed = sum(s.get("n_failed_reservoirs", 0) for s in record["stages"])
    if n_failed:
        print(f"{n_failed} reservoir-stage failure(s); see the WARNING lines above and the run record.")
    if any(s["exit_code"] for s in record["stages"]):
        return max(s["exit_code"] for s in record["stages"])
    return 3 if (n_failed and args.strict) else 0
