"""``python -m global_opera analysis <step>``: each step reads the config and writes one documented output.

    swot-download     SWOT LakeSP time series for the reservoirs in ``analysis.swot_lake_ids_csv``
    validate          same-day OPERA / in situ pairs and per-reservoir accuracy   -> <output_dir>/<label>/
    u90               the U90 model (90th percentile of the error correction adds) -> <output_dir>/<label>/u90_model.pkl
    area-uncertainty  the scene-level area uncertainty models (sigma, d90)         -> <output_dir>/<label>/area_uncertainty/

``validate``, ``u90`` and ``area-uncertainty`` run in that order and need in situ records for many
reservoirs (``analysis.insitu_dir``); the fitted models used in the paper are in ``models/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .settings import AnalysisSettings


def run_analysis(cfg: dict[str, Any], args) -> int:
    s = AnalysisSettings.from_cfg(cfg)
    Path(s.output_dir).mkdir(parents=True, exist_ok=True)
    if args.analysis_cmd == "swot-download":
        return run_swot_download(cfg, s, args)
    if args.analysis_cmd == "validate":
        return run_validate(cfg, s, args)
    if args.analysis_cmd == "u90":
        return run_u90(s, args)
    if args.analysis_cmd == "area-uncertainty":
        return run_area_uncertainty(s, args)
    raise ValueError(args.analysis_cmd)


def run_swot_download(cfg: dict[str, Any], s: AnalysisSettings, args) -> int:
    """LakeSP time series of the listed reservoirs -> <swot_dir>/raw/g<reservoir_id>_p<pld_id>.csv."""
    from ..catalog import requested_slugs
    from .swot import download, lake_ids

    targets = lake_ids(s.swot_lake_ids_csv)
    slugs = requested_slugs(cfg, args.slug)
    if slugs:  # reservoir IDs are the leading number of the GRanD-style identifiers
        wanted = {int(str(x).split("_", 1)[0]) for x in slugs if str(x).split("_", 1)[0].isdigit()}
        targets = targets[targets["GRAND_ID"].isin(wanted)]
    if targets.empty:
        print(f"No reservoir to download: check {s.swot_lake_ids_csv} and the selected reservoirs.")
        return 1
    log = download(targets, s.swot_dir, s.swot_start, s.swot_end, s.swot_collection, workers=args.workers, overwrite=args.overwrite)
    print(log["status"].value_counts().to_string())
    failed = log[log["status"] == "failed"]
    if len(failed):
        print(failed.head(10).to_string(index=False))
    return 1 if len(failed) else 0


def label_dir(s: AnalysisSettings, label: str) -> Path:
    d = Path(s.output_dir) / label
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_validate(cfg: dict[str, Any], s: AnalysisSettings, args) -> int:
    """In situ index, same-day scene x in situ pairs, per-reservoir area and correlation tables -> <output_dir>/<label>/."""
    import json

    from ..config import get_cfg
    from .insitu import collated_index
    from .validation import build_pairs, reservoir_area_table, reservoir_correlation_table

    out = label_dir(s, args.label)
    results_root = Path(args.results_root or get_cfg(cfg, "paths.results_root"))
    index = collated_index(s.insitu_dir, s.period_start, s.period_end)
    index.to_csv(out / "insitu_index.csv", index=False)
    slug_by_gid = {int(p.name.split("_", 1)[0]): p.name for p in results_root.iterdir()
                   if p.name.split("_", 1)[0].isdigit() and (p / "scene_timeseries.csv").exists()}
    pairs = build_pairs(results_root, index, slug_by_gid, window_days=0, workers=args.workers)
    pairs = pairs[(pairs["date"] >= s.period_start) & (pairs["date"] <= s.period_end)]
    pairs.to_parquet(out / "pairs_sameday.parquet", index=False)
    area = reservoir_area_table(pairs[pairs["product"] == "dswx-hls"])
    area.to_csv(out / "area_metrics_by_reservoir.csv", index=False)
    corr = reservoir_correlation_table(pairs[(pairs["product"] == "dswx-hls") & (pairs["area_type"] == "none")])
    corr.to_csv(out / "correlation_by_reservoir.csv", index=False)
    (out / "validate_run.json").write_text(json.dumps({
        "results_root": str(results_root), "insitu": s.insitu_dir, "period": [s.period_start, s.period_end],
        "reservoirs_with_results": len(slug_by_gid), "pairs": len(pairs), "run_at": pd.Timestamp.now().isoformat()}, indent=2))
    print(f"{out}: {len(index)} in situ reservoirs, {pairs['slug'].nunique()} with pairs, {len(pairs):,} pairs")
    print(index["area_type"].value_counts().to_string())
    return 0


def run_u90(s: AnalysisSettings, args) -> int:
    """Fit U90 on reservoirs with reported area (reservoir-blocked cross-validation for every reported number),
    test it on reservoirs with derived area, and write the model and the scene classes."""
    import json
    import pickle

    import numpy as np

    from .quality import QualitySettings, classify, coverage_table, excess_error_targets, fit_u90, out_of_fold_u90, scene_features

    out = label_dir(s, args.label)
    pairs = pd.read_parquet(out / "pairs_sameday.parquet")
    pairs = pairs[pairs["product"] == "dswx-hls"].copy()
    features = [f.strip() for f in args.features.split(",")] if args.features else None
    if features is None:  # the chamfer distance in pixels when the run recorded it, else the penalized score
        chamfer = pd.to_numeric(pairs.get("shoreline_chamfer_px"), errors="coerce") if "shoreline_chamfer_px" in pairs else None
        shore = "shoreline_chamfer_px" if chamfer is not None and chamfer.notna().mean() > 0.3 else "match_metric_value"
        features = ["cloud_raw_pct", "cloud_corr_pct", shore]
    qs = QualitySettings(features=features)

    published = excess_error_targets(pairs[pairs["area_type"] == "published"], qs)
    published["u90_oof"] = out_of_fold_u90(published, qs)
    cov = coverage_table(published, published["u90_oof"])
    model = fit_u90(published, qs)
    with open(out / "u90_model.pkl", "wb") as f:
        pickle.dump(model, f)
    published.to_parquet(out / "u90_calibration_rows.parquet", index=False)

    derived = excess_error_targets(pairs[pairs["area_type"] == "derived"], qs)
    derived["u90"] = np.clip(model.predict(scene_features(derived, qs)), 0, None)
    cov_derived = coverage_table(derived, derived["u90"])

    # scenes at the calibration reservoirs with cross-validated U90 and classes
    pub = pairs[pairs["area_type"] == "published"].merge(
        published[["slug", "date", "filename", "u90_oof"]], on=["slug", "date", "filename"], how="left")
    pub["u90_oof"] = pub["u90_oof"].where(pub["u90_oof"].notna(), np.clip(model.predict(scene_features(pub, qs)), 0, None))
    pub["q"] = classify(pub, pub["u90_oof"], qs)
    pub.to_parquet(out / "published_scenes_with_q.parquet", index=False)

    cov.to_csv(out / "u90_coverage_published_oof.csv")
    cov_derived.to_csv(out / "u90_coverage_derived_independent.csv")
    summary = {"features": features, "calibration_scenes": len(published), "calibration_reservoirs": int(published["slug"].nunique()),
               "coverage_oof": float(cov.loc["all", "coverage"]), "coverage_derived": float(cov_derived.loc["all", "coverage"]),
               "derived_scenes": len(derived), "derived_reservoirs": int(derived["slug"].nunique())}
    (out / "u90_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(cov.round(3).to_string())
    return 0


def run_area_uncertainty(s: AnalysisSettings, args) -> int:
    """Fit the per-scene area uncertainty model -> <output_dir>/<label>/area_uncertainty/."""
    import json
    import pickle

    from .area_uncertainty import AreaUncertaintySettings, coverage, fit, out_of_fold, precision_targets, predict

    base = label_dir(s, args.label)
    out = base / "area_uncertainty"
    out.mkdir(exist_ok=True)
    pairs = pd.read_parquet(base / "pairs_sameday.parquet")
    with open(base / "u90_model.pkl", "rb") as f:
        u90 = pickle.load(f)
    st = AreaUncertaintySettings()
    pub = precision_targets(pairs[pairs["area_type"] == "published"], u90, st)
    der = precision_targets(pairs[pairs["area_type"] == "derived"], u90, st)
    pub_oof = out_of_fold(pub, st)
    models = fit(pub, st)
    with open(out / "area_sigma_models.pkl", "wb") as f:
        pickle.dump(models, f)
    der_pred = predict(models, der, st)
    cov_pub, cov_der = coverage(pub, pub_oof), coverage(der, der_pred)
    cov_pub.to_csv(out / "coverage_published_oof.csv")
    cov_der.to_csv(out / "coverage_derived_independent.csv")
    cols = ["slug", "date", "area_type", "q", "cloud_raw_pct", "cloud_corr_pct", "shoreline_chamfer_px", "opera_area_km2",
            "area_skm", "rel_err", "clear_bias", "precision_err_pct"]
    calib = pd.concat([pub[cols].join(pub_oof), der[cols].join(der_pred)], ignore_index=True)
    calib["cloud_bin"] = pd.cut(calib["cloud_raw_pct"], [-0.1, 10, 25, 50, 75, 95, 100.01]).astype(str)
    calib.to_parquet(out / "calibration_rows.parquet", index=False)
    bins = calib.assign(in_sigma=calib["precision_err_pct"] <= calib["sigma_pct"], in_d90=calib["precision_err_pct"] <= calib["d90_pct"]) \
        .groupby(["area_type", "q", "cloud_bin"]).agg(scenes=("in_sigma", "size"), coverage_sigma=("in_sigma", "mean"),
                                                       coverage_d90=("in_d90", "mean"), median_sigma_pct=("sigma_pct", "median"),
                                                       median_precision_err_pct=("precision_err_pct", "median")).reset_index()
    bins.to_csv(out / "coverage_by_class_and_cloud.csv", index=False)
    summary = {"features": st.features, "calibration_scenes": len(pub), "calibration_reservoirs": int(pub["slug"].nunique()),
               "coverage_sigma_oof": float(cov_pub.loc["all", "coverage_sigma"]), "coverage_d90_oof": float(cov_pub.loc["all", "coverage_d90"]),
               "coverage_sigma_derived": float(cov_der.loc["all", "coverage_sigma"]), "coverage_d90_derived": float(cov_der.loc["all", "coverage_d90"])}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 10):
        print(json.dumps(summary, indent=2))
        print(cov_pub.round(3).to_string())
        print(cov_der.round(3).to_string())
    return 0
