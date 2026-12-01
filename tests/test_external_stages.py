"""Download / Earth Engine stages without network: specs, manifests and tile-store indexes."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

from global_opera import download
from global_opera.download import DownloadSettings, build_manifest, padded_bbox
from global_opera.earth_engine import EarthEngineSettings, era5_sample_table, jrc_export_spec
from global_opera.tile_store import read_index, write_index

GRANULE = "OPERA_L3_DSWx-HLS_T13SCD_{d}T175409Z_20251113T032354Z_S2A_30_v1.1_B01_WTR.tif"


def catalog() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"slug": ["541_blue-mesa", "1_x"], "source_id": [541, 1], "RES_NAME": ["Blue Mesa", None], "DAM_NAME": [None, "X"]},
        geometry=[box(-107.3, 38.44, -107.0, 38.5), box(-106.0, 38.0, -105.9, 38.1)],
        crs="EPSG:4326",
    )


def test_jrc_export_region_and_projection() -> None:
    spec = jrc_export_spec(catalog().iloc[0], EarthEngineSettings())
    assert spec["utm_epsg"] == "EPSG:32613"  # UTM zone 13 north
    assert spec["bounds"] == padded_bbox(catalog().geometry.iloc[0], 0.01)
    assert spec["description"] == "JRC_GSW_541_blue-mesa"


def test_era5_points_keep_catalog_order() -> None:
    table = era5_sample_table(catalog())
    assert table["slug"].tolist() == ["541_blue-mesa", "1_x"]
    assert all(catalog().geometry.iloc[i].contains(table["sample_point"].iloc[i]) for i in range(2))
    assert table["GRAND_ID"].tolist() == [541, 1] and table["res_name"].tolist() == ["Blue Mesa", "X"]


def test_manifest_dedups_granules_and_feeds_tile_index(monkeypatch, tmp_path: Path) -> None:
    calls = []

    def fake_search(**kw):
        calls.append(kw["bbox"])
        base = "https://example/OPERA_L3_DSWX-HLS_V1/"
        return [base + GRANULE.format(d="20230102"), base + GRANULE.format(d="20230101")]

    monkeypatch.setattr(download, "cmr_search_urls", fake_search)
    files, links = build_manifest(catalog(), "hls", DownloadSettings())
    assert len(calls) == 2 and len(files) == 2 and len(links) == 4
    assert set(files["tile_id"]) == {"T13SCD"} and set(files["n_reservoirs_ref"]) == {2}
    for slug, group in links.groupby("reservoir_slug"):
        write_index(tmp_path, "hls", slug, sorted(files.set_index("file_id").loc[group["file_id"], "fname"]))
    assert read_index(tmp_path, "hls", "541_blue-mesa") == sorted(GRANULE.format(d=d) for d in ("20230101", "20230102"))


def test_cli_subcommands_parse() -> None:
    from global_opera.cli import build_parser

    parser = build_parser()
    for argv, cmd in [
        (["catalog", "list"], "catalog"),
        (["catalog", "build", "--grand", "g.shp", "--glrsed", "l.shp", "--out-geojson", "o.geojson", "--out-fgb", "o.fgb"], "catalog"),
        (["earth-engine", "check"], "earth-engine"),
        (["earth-engine", "era5", "--start", "2024-01-01"], "earth-engine"),
        (["download", "--search-only", "--slug", "x"], "download"),
        (["run", "--stages", "preprocess", "prepare", "daily-hls", "s1-agg", "daily"], "run"),
        (["analysis", "swot-download", "--slug", "1_a"], "analysis"),
        (["analysis", "validate", "--label", "run1"], "analysis"),
    ]:
        assert parser.parse_args(argv).cmd == cmd


def test_era5_new_period_reuses_points_and_reads_all_periods(tmp_path: Path) -> None:
    import pandas as pd

    from global_opera.earth_engine import catalog_chunks, era5_points_from_files, period_suffix
    from global_opera.ice_correction import era5_id_index, era5_lake_ice_days_table, load_era5_for_reservoir

    def rows(gid, dates, ice):
        return pd.DataFrame({"GRAND_ID": gid, "slug": f"{gid}_x", "res_name": "X", "sample_lat": 45.0 + gid / 1000,
                             "sample_lon": -100.0, "date": dates.strftime("%Y-%m-%d"), "t2m_c": -5.0, "t2m_min_c": -8.0,
                             "t2m_max_c": -2.0, "lake_ice_depth_m": ice, "lake_ice_depth_min_m": ice, "lake_ice_depth_max_m": ice})

    old = pd.date_range("2024-09-01", "2025-04-30")
    new = pd.date_range("2025-05-01", "2025-08-31")
    pd.concat([rows(7, old, 0.2), rows(8, old, 0.0)]).to_csv(tmp_path / "era5_temp_00000_00001.csv", index=False)
    points = era5_points_from_files(tmp_path)
    assert points["GRAND_ID"].tolist() == [7, 8] and set(points["chunk"]) == {"era5_temp_00000_00001"}

    suffix = period_suffix("2025-05-01", "2025-09-01")
    assert suffix == "__2025-05-01_2025-08-31"
    pd.concat([rows(7, new, 0.2), rows(8, new, 0.0)]).to_csv(tmp_path / f"era5_temp_00000_00001{suffix}.csv", index=False)
    assert era5_points_from_files(tmp_path).equals(points)  # later periods never redefine the points
    assert era5_id_index(tmp_path)[7] == ["era5_temp_00000_00001.csv", f"era5_temp_00000_00001{suffix}.csv"]

    era5 = load_era5_for_reservoir(7, tmp_path)
    assert era5["date"].min() == old[0] and era5["date"].max() == new[-1] and era5["date"].is_unique
    ice = era5_lake_ice_days_table(tmp_path)  # the 2024-25 ice year is complete only with both files
    assert ice.loc[7, "ice_days"] == len(old) + len(new) and ice.loc[8, "ice_days"] == 0

    assert catalog_chunks(pd.DataFrame(index=range(5)), 2).tolist() == [
        "era5_temp_00000_00001", "era5_temp_00000_00001", "era5_temp_00002_00003", "era5_temp_00002_00003", "era5_temp_00004_00004"]
