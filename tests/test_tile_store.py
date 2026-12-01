"""Tile store layout and granule selection (no data needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from global_opera.preprocess import group_by_date
from global_opera.tile_store import TileStoreError, granule_path, raw_paths_for_slug, read_index, write_index

A = "OPERA_L3_DSWx-HLS_T14RNU_20230102T170719Z_20251113T185722Z_S2B_30_v1.1_B01_WTR.tif"
B = "OPERA_L3_DSWx-HLS_T14RNV_20230101T170719Z_20251113T185722Z_S2B_30_v1.1_B01_WTR.tif"
C = "OPERA_L3_DSWx-HLS_T14RNU_20230101T170719Z_20251113T185722Z_S2B_30_v1.1_B01_WTR.tif"


def store(root: Path, slug: str, names: list[str]) -> None:
    for name in names:
        path = granule_path(root, "hls", name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    write_index(root, "hls", slug, names)


def test_granules_are_stored_by_tile_and_indexed_per_reservoir(tmp_path: Path) -> None:
    root = tmp_path / "tiles"
    store(root, "1_a", [A, C])
    store(root, "2_b", [C, B])  # C is shared: one file, two indexes
    assert granule_path(root, "hls", C) == root / "dswx-hls" / "T14RNU" / C
    assert read_index(root, "hls", "2_b") == sorted([B, C])
    assert len(list((root / "dswx-hls").glob("T*/*.tif"))) == 3


def test_paths_are_in_file_name_order_and_grouped_by_date(tmp_path: Path) -> None:
    root = tmp_path / "tiles"
    store(root, "1_a", [A, B, C])
    paths = raw_paths_for_slug(root, "hls", "1_a")
    assert [p.name for p in paths] == sorted([A, B, C])
    groups = group_by_date(Path("unused"), suffix="B01_WTR.tif", paths=paths)
    assert {d: [p.name for p in ps] for d, ps in groups.items()} == {"2023-01-01": sorted([B, C]), "2023-01-02": [A]}


def test_a_missing_granule_is_an_error(tmp_path: Path) -> None:
    root = tmp_path / "tiles"
    store(root, "1_a", [A])
    granule_path(root, "hls", A).unlink()
    with pytest.raises(TileStoreError, match="not in the store"):
        raw_paths_for_slug(root, "hls", "1_a")


def test_latest_versions_keeps_one_granule_per_acquisition() -> None:
    from global_opera.tile_store import granule_info, latest_versions

    old = "OPERA_L3_DSWx-HLS_T14RNU_20230101T170719Z_20251113T185722Z_S2B_30_v1.0_B01_WTR.tif"
    newer = "OPERA_L3_DSWx-HLS_T14RNU_20230101T170719Z_20251201T000000Z_S2B_30_v1.0_B01_WTR.tif"
    v11 = "OPERA_L3_DSWx-HLS_T14RNU_20230101T170719Z_20251101T000000Z_S2B_30_v1.1_B01_WTR.tif"
    other_tile = "OPERA_L3_DSWx-HLS_T14RNV_20230101T170719Z_20251113T185722Z_S2B_30_v1.0_B01_WTR.tif"
    assert granule_info(v11)["version"] == (1, 1) and granule_info("x.tif") is None
    assert latest_versions([old, newer, other_tile]) == [newer, other_tile]  # same version: latest production
    assert latest_versions([old, newer, v11, "notes.txt"]) == [v11, "notes.txt"]  # higher version wins; unparsed kept
    assert latest_versions([Path(old), Path(newer)]) == [Path(newer)]


def test_group_by_date_latest_only(tmp_path: Path) -> None:
    a = "OPERA_L3_DSWx-HLS_T14RNU_20230101T170719Z_20251113T185722Z_S2B_30_v1.0_B01_WTR.tif"
    b = "OPERA_L3_DSWx-HLS_T14RNU_20230101T170719Z_20251201T000000Z_S2B_30_v1.0_B01_WTR.tif"
    paths = [tmp_path / a, tmp_path / b]
    assert len(group_by_date(tmp_path, suffix="B01_WTR.tif", paths=paths)["2023-01-01"]) == 2
    assert [p.name for p in group_by_date(tmp_path, suffix="B01_WTR.tif", paths=paths, latest_only=True)["2023-01-01"]] == [b]


def test_drop_nonoverlapping_tiles(tmp_path: Path) -> None:
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import box

    from global_opera.preprocess import drop_nonoverlapping_tiles, pick_template_date

    def tif(name: str, crs: str, x0: float, y0: float) -> Path:
        p = tmp_path / name
        with rasterio.open(p, "w", driver="GTiff", height=10, width=10, count=1, dtype="uint8", crs=crs,
                           transform=from_origin(x0, y0, 3000, 3000)) as dst:
            dst.write(np.ones((1, 10, 10), dtype="uint8"))
        return p

    # reservoir near 44.5 W, 17.9 S (UTM 23S); a stray zone-1 tile (T01KAA) on the other side of the planet
    good = tif("OPERA_L3_DSWx-HLS_T23KNA_20230413T130000Z_20230415T000000Z_S2A_30_v1.0_B01_WTR.tif", "EPSG:32723", 540000, 8040000)
    stray1 = tif("OPERA_L3_DSWx-HLS_T01KAA_20230413T220000Z_20230415T000000Z_S2A_30_v1.0_B01_WTR.tif", "EPSG:32701", 300000, 8100000)
    stray2 = tif("OPERA_L3_DSWx-HLS_T01KAA_20230414T220000Z_20230415T000000Z_S2A_30_v1.0_B01_WTR.tif", "EPSG:32701", 300000, 8100000)
    groups = {"2023-04-13": [stray1, good], "2023-04-14": [stray2], "2023-04-20": [good]}
    lake = box(-44.6, -18.0, -44.5, -17.9)
    assert pick_template_date(groups) == "2023-04-13" and groups["2023-04-13"][0] == stray1  # the failure mode
    kept = drop_nonoverlapping_tiles(groups, lake, "EPSG:4326")
    assert kept == {"2023-04-13": [good], "2023-04-20": [good]}
