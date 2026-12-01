"""Raster grid helpers and reservoir polygon rasterization."""

from __future__ import annotations

from typing import Any

import geopandas as gpd
from rasterio.features import geometry_mask
from shapely.geometry import mapping


def assert_same_grid(prof_a: dict[str, Any], prof_b: dict[str, Any], name_a: str = "A", name_b: str = "B") -> None:
    for key in ["crs", "transform", "width", "height"]:
        if prof_a.get(key) != prof_b.get(key):
            raise ValueError(f"Grid mismatch: {name_a}.{key} != {name_b}.{key}")


def pixel_area_m2(profile: dict[str, Any]) -> float:
    transform = profile["transform"]
    return float(abs(transform.a * transform.e))


def pixel_size_m(profile: dict[str, Any]) -> float:
    transform = profile["transform"]
    return float((abs(transform.a) + abs(transform.e)) / 2.0)


def build_reservoir_masks(res_geom_4326, raster_profile: dict[str, Any], buffer_deg: float):
    height, width = raster_profile["height"], raster_profile["width"]
    transform = raster_profile["transform"]
    raster_crs = raster_profile["crs"]

    gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[res_geom_4326], crs="EPSG:4326")
    geom_raster = gdf.to_crs(raster_crs).geometry.iloc[0]
    geom_buf_4326 = gdf.geometry.iloc[0].buffer(buffer_deg)
    geom_buf_raster = gpd.GeoDataFrame({"id": [1]}, geometry=[geom_buf_4326], crs="EPSG:4326").to_crs(raster_crs).geometry.iloc[0]

    area_mask = geometry_mask(
        [mapping(geom_raster)],
        out_shape=(height, width),
        transform=transform,
        invert=True,
        all_touched=False,
    )
    match_mask = geometry_mask(
        [mapping(geom_buf_raster)],
        out_shape=(height, width),
        transform=transform,
        invert=True,
        all_touched=False,
    )
    return area_mask, match_mask
