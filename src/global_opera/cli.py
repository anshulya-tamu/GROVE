"""Command line: ``python -m global_opera <command> --config config.json``."""

from __future__ import annotations

import argparse

from .config import load_config

DEFAULT_CONFIG = "config.json"
PREPARE_STEPS = ["all", "grids", "align-jrc", "audit", "status", "masks", "ice-prescreen", "manifests"]


def cmd_catalog(args: argparse.Namespace) -> None:
    from .catalog import CatalogSpec, build_corrected_grand, load_catalog

    if args.catalog_cmd == "build":
        out = build_corrected_grand(args.grand, args.glrsed, args.out_geojson, args.out_fgb)
        print(f"wrote {len(out)} reservoirs to {args.out_fgb}")
        return
    cat = load_catalog(CatalogSpec.from_cfg(load_config(args.config)))
    cols = ["slug", "dataset", "source_id", "reservoir_name"]
    if args.output:
        cat[cols].to_csv(args.output, index=False)
    print(f"{len(cat)} reservoirs; e.g.\n{cat[cols].head().to_string(index=False)}")


def cmd_download(args: argparse.Namespace) -> None:
    from .download import run_download

    raise SystemExit(run_download(load_config(args.config), args))


def cmd_earth_engine(args: argparse.Namespace) -> None:
    from .earth_engine import run_earth_engine

    raise SystemExit(run_earth_engine(load_config(args.config), args))


def cmd_run(args: argparse.Namespace) -> None:
    from .runner import run_pipeline

    raise SystemExit(run_pipeline(load_config(args.config), args))


def cmd_analysis(args: argparse.Namespace) -> None:
    from .analysis.commands import run_analysis

    raise SystemExit(run_analysis(load_config(args.config), args))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m global_opera", description="GROVE: cloud-corrected OPERA reservoir area and storage change")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_cat = sub.add_parser("catalog", help="Reservoir polygons: list the configured reservoirs, or build the analysis boundaries")
    cat_sub = p_cat.add_subparsers(dest="catalog_cmd", required=True)
    p_cl = cat_sub.add_parser("list", help="Load the configured reservoir file and print (or write) its reservoir IDs")
    p_cl.add_argument("--config", default=DEFAULT_CONFIG)
    p_cl.add_argument("--output", default=None)
    p_cl.set_defaults(func=cmd_catalog)
    p_cb = cat_sub.add_parser("build", help="Union of the GRanD v1.3 and GLRSED v1.2 polygons, with GRanD identifiers and attributes")
    p_cb.add_argument("--grand", required=True, help="GRanD v1.3 reservoir polygons")
    p_cb.add_argument("--glrsed", required=True, help="GLRSED v1.2 polygons")
    p_cb.add_argument("--out-geojson", required=True)
    p_cb.add_argument("--out-fgb", required=True, help="The file to name in reservoirs.path")
    p_cb.set_defaults(func=cmd_catalog)

    p_dl = sub.add_parser("download", help="Search NASA CMR for OPERA DSWx granules over the reservoirs and download them")
    p_dl.add_argument("--config", default=DEFAULT_CONFIG)
    p_dl.add_argument("--product", choices=["hls", "s1", "all"], default="all")
    p_dl.add_argument("--slug", action="append", default=[], help="Reservoir ID (repeatable; default: selection.reservoirs)")
    p_dl.add_argument("--search-only", action="store_true", help="Write the granule lists, download nothing")
    p_dl.add_argument("--workers", type=int, default=0)
    p_dl.set_defaults(func=cmd_download)

    p_ee = sub.add_parser("earth-engine", help="Earth Engine exports to Google Drive: JRC water occurrence, ERA5-Land daily")
    ee_sub = p_ee.add_subparsers(dest="ee_cmd", required=True)
    for name, text in [("check", "Initialize Earth Engine with the configured project"),
                       ("jrc", "Submit one JRC occurrence export per reservoir"),
                       ("era5", "Submit ERA5-Land exports in chunks of reservoirs")]:
        p_e = ee_sub.add_parser(name, help=text)
        p_e.add_argument("--config", default=DEFAULT_CONFIG)
        p_e.add_argument("--slug", action="append", default=[], help="Reservoir ID (repeatable; default: selection.reservoirs)")
        if name == "era5":
            p_e.add_argument("--start", default=None, help="YYYY-MM-DD (inclusive)")
            p_e.add_argument("--end", default=None, help="YYYY-MM-DD (exclusive)")
            p_e.add_argument("--points", choices=["existing", "catalog"], default="catalog",
                             help="catalog: sample points from the reservoir polygons (default); "
                                  "existing: reuse the points of the files already in ice.era5_root")
        p_e.set_defaults(func=cmd_earth_engine)

    p_run = sub.add_parser("run", help="Run pipeline stages in order: download, preprocess, prepare, daily-hls, s1-agg, daily")
    p_run.add_argument("--config", default=DEFAULT_CONFIG)
    p_run.add_argument("--stages", nargs="+", required=True,
                       choices=["all", "download", "preprocess", "prepare", "daily-hls", "s1-agg", "daily"])
    p_run.add_argument("--prepare-steps", nargs="+", default=["all"], choices=PREPARE_STEPS)
    p_run.add_argument("--slug", action="append", default=[], help="Reservoir ID (repeatable; default: selection.reservoirs)")
    p_run.add_argument("--slug-file", default=None, help="Text file with one reservoir ID per line")
    p_run.add_argument("--limit", type=int, default=0)
    p_run.add_argument("--keep-staged", action="store_true", help="Keep the unzipped working rasters after a stage")
    p_run.add_argument("--overwrite", action="store_true", help="Rebuild prepared DSWx-S1 rasters that already exist")
    p_run.add_argument("--debug", action="store_true", help="Also save the temporally filled rasters")
    p_run.add_argument("--verbose", action="store_true")
    p_run.add_argument("--strict", action="store_true", help="Exit with code 3 if any reservoir failed in any stage")
    p_run.set_defaults(func=cmd_run)

    p_an = sub.add_parser("analysis", help="Validation against in situ records, scene quality, SWOT download")
    an_sub = p_an.add_subparsers(dest="analysis_cmd", required=True)
    for name, text in [("swot-download", "Download SWOT LakeSP time series from Hydrocron for the reservoirs in analysis.swot_lake_ids_csv"),
                       ("validate", "Same-day OPERA and in situ pairs and accuracy tables (-> <output_dir>/<label>/)"),
                       ("u90", "Fit and cross-validate the U90 model on reservoirs with reported area (-> <output_dir>/<label>/)"),
                       ("area-uncertainty", "Fit the scene-level area uncertainty model for Q0-Q2 scenes (-> <output_dir>/<label>/)")]:
        p_a = an_sub.add_parser(name, help=text)
        p_a.add_argument("--config", default=DEFAULT_CONFIG)
        if name == "swot-download":
            p_a.add_argument("--slug", action="append", default=[], help="Reservoir ID (repeatable; default: every row of the table)")
            p_a.add_argument("--workers", type=int, default=4)
            p_a.add_argument("--overwrite", action="store_true", help="Refetch lakes already downloaded")
        else:
            p_a.add_argument("--label", required=True, help="Output folder name under analysis.output_dir")
        if name == "validate":
            p_a.add_argument("--results-root", default=None, help="Scene tables (default: paths.results_root)")
            p_a.add_argument("--workers", type=int, default=8)
        if name == "u90":
            p_a.add_argument("--features", default=None, help="Comma-separated predictors (default: cloud_raw_pct, cloud_corr_pct, "
                                                                "shoreline_chamfer_px)")
        p_a.set_defaults(func=cmd_analysis)

    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
