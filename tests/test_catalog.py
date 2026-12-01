"""Reservoir polygon files: identifiers, filters and metadata (synthetic polygons; no data needed)."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

from global_opera.catalog import CatalogSpec, add_slug_columns, catalog_metadata, load_catalog, requested_slugs, reservoir_metadata


def test_reservoir_file_is_required_and_grand_fields_are_the_default(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reservoirs.path"):
        CatalogSpec.from_cfg({"paths": {"data_dir": str(tmp_path)}})
    spec = CatalogSpec.from_cfg({"reservoirs": {"path": "/x/reservoirs.fgb"}})
    assert (spec.dataset, spec.id_field, spec.slug_template, spec.path) == ("grand", "GRAND_ID", "{id}_{name}", "/x/reservoirs.fgb")


def test_grand_style_identifiers(tmp_path: Path) -> None:
    gdf = gpd.GeoDataFrame({"GRAND_ID": [1280, 7], "RES_NAME": ["Lake Buchanan", None], "DAM_NAME": ["Buchanan Dam", "Some Dam"]},
                           geometry=[box(0, 0, 1, 1), box(2, 2, 3, 3)], crs="EPSG:4326")
    path = tmp_path / "reservoirs.gpkg"
    gdf.to_file(path)
    cat = load_catalog(CatalogSpec(path=str(path)))
    assert cat["slug"].tolist() == ["1280_lake-buchanan", "7_some-dam"]  # reservoir name first, then dam name
    assert cat["source_id"].tolist() == [1280, 7]


def test_requested_reservoirs_come_from_the_command_line_then_the_config() -> None:
    cfg = {"selection": {"reservoirs": ["1_a", "2_b"]}}
    assert requested_slugs(cfg, ["3_c"]) == ["3_c"]
    assert requested_slugs(cfg, []) == ["1_a", "2_b"]
    assert requested_slugs({}, None) == []


def other_dataset(tmp_path: Path) -> Path:
    gdf = gpd.GeoDataFrame(
        {
            "Hylak_id": [12, 7, 99],
            "Lake_name": ["Big Lake", None, "Big Lake"],
            "Lake_type": [2, 1, 3],
            "Lake_area": [5.0, 50.0, 0.5],
        },
        geometry=[box(0, 0, 1, 1), box(2, 2, 3, 3), box(4, 4, 5, 5)],
        crs="EPSG:4326",
    )
    path = tmp_path / "lakes.gpkg"
    gdf.to_file(path)
    return path


def test_any_dataset_by_config(tmp_path: Path) -> None:
    spec = CatalogSpec(
        dataset="hydrolakes",
        path=str(other_dataset(tmp_path)),
        id_field="Hylak_id",
        name_fields=["Lake_name"],
        slug_template="hl{id}",
        filter="Lake_type in (2, 3)",
    )
    cat = load_catalog(spec)
    assert cat["slug"].tolist() == ["hl12", "hl99"]
    assert cat["reservoir_name"].tolist() == ["Big Lake", "Big Lake"]
    assert set(cat["dataset"]) == {"hydrolakes"}

    meta = reservoir_metadata(cat.iloc[0])
    assert meta["slug"] == "hl12" and meta["attributes"]["Lake_area"] == 5.0 and meta["bounds_lonlat"] == [0, 0, 1, 1]
    dmeta = catalog_metadata(spec)
    assert dmeta["dataset"] == "hydrolakes" and len(dmeta["file_sha256"]) == 64
    assert dmeta["fields"] == ["Hylak_id", "Lake_name", "Lake_type", "Lake_area"]
    row = cat.iloc[0].copy()
    row["has_jrc"] = True  # pipeline bookkeeping column, not a dataset attribute
    assert set(reservoir_metadata(row, fields=dmeta["fields"])["attributes"]) == set(dmeta["fields"])


def test_name_fallback_and_duplicate_slugs(tmp_path: Path) -> None:
    path = other_dataset(tmp_path)
    cat = load_catalog(CatalogSpec(dataset="x", path=str(path), id_field="Hylak_id", name_fields=["Lake_name"]))
    assert cat["slug"].tolist() == ["12_big-lake", "7_7", "99_big-lake"]  # no name -> the id, as for GRanD
    gdf = gpd.read_file(path)
    with pytest.raises(ValueError, match="not unique"):
        add_slug_columns(gdf, CatalogSpec(dataset="x", path=str(path), id_field="Hylak_id", name_fields=["Lake_name"], slug_template="{name}"))
    with pytest.raises(ValueError, match="no id field"):
        add_slug_columns(gdf, CatalogSpec(dataset="x", path=str(path), id_field="GRAND_ID"))
