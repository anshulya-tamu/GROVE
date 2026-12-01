"""Reservoir catalogs: read any polygon dataset into one standard table.

The ``reservoirs`` config section describes the dataset::

    "reservoirs": {
      "dataset": "grand",
      "path": "${data_dir}/gis/corrected-grand-min.fgb",
      "id_field": "GRAND_ID",
      "name_fields": ["RES_NAME", "DAM_NAME"],
      "slug_template": "{id}_{name}",
      "filter": null
    }

``path`` is required; the other keys default to the GRanD values above. For another
dataset, prefer an ID-only template with a dataset prefix, e.g. ``"slug_template": "hl{id}"``,
so slugs never change when names are edited.

Every catalog gets these columns (source columns are kept as they are):
``slug``, ``dataset``, ``source_id``, ``reservoir_name``, ``res_name_slug``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from .config import get_cfg, settings_from_cfg

SLUG_FIELDS = ["slug", "dataset", "source_id", "reservoir_name", "res_name_slug"]


def slugify_name(text: Any) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", str(text).lower()).strip("-")


@dataclass
class CatalogSpec:
    dataset: str = "grand"
    path: str | None = None
    id_field: str = "GRAND_ID"
    name_fields: list[str] = field(default_factory=lambda: ["RES_NAME", "DAM_NAME"])
    slug_template: str = "{id}_{name}"
    filter: str | None = None

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> "CatalogSpec":
        path = get_cfg(cfg, "reservoirs.path", None)
        if not path:
            raise ValueError("Set reservoirs.path in the config: the polygon file of the reservoirs to process.")
        return settings_from_cfg(cls, cfg, "reservoirs", special={"path": str(path)})


def _source_ids(values: pd.Series, id_field: str) -> pd.Series:
    """Integer IDs when the column is integral (GRanD, HydroLAKES), otherwise trimmed strings."""
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all() and np.all(np.mod(numeric.to_numpy(dtype=float), 1) == 0):
        return numeric.astype(int)
    if values.isna().any():
        raise ValueError(f"Catalog id field '{id_field}' has missing values")
    return values.astype(str).str.strip()


def _best_names(df: pd.DataFrame, name_fields: list[str], ids: pd.Series) -> pd.Series:
    names = pd.Series("", index=df.index, dtype="object")
    for col in reversed(name_fields):
        if col not in df.columns:
            continue
        text = df[col].fillna("").astype(str).str.strip()
        names = text.where(text.ne(""), names)
    return names.where(names.ne(""), ids.astype(str))


def add_slug_columns(df: gpd.GeoDataFrame, spec: CatalogSpec) -> gpd.GeoDataFrame:
    """Add the standard identity columns. GRanD defaults reproduce the legacy slugs exactly."""
    if spec.id_field not in df.columns:
        raise ValueError(f"Catalog {spec.path} has no id field '{spec.id_field}'")
    ids = _source_ids(df[spec.id_field], spec.id_field)
    names = _best_names(df, list(spec.name_fields), ids)
    name_slugs = [slugify_name(n) for n in names.tolist()]
    out = df.copy()
    out["dataset"] = spec.dataset
    out["source_id"] = ids.to_numpy()
    out["reservoir_name"] = names.to_numpy()
    out["res_name_slug"] = name_slugs
    out["slug"] = [
        spec.slug_template.format(id=i, name=n, dataset=spec.dataset) for i, n in zip(ids.tolist(), name_slugs)
    ]
    dup = out["slug"][out["slug"].duplicated(keep=False)]
    if not dup.empty:
        raise ValueError(f"Catalog slugs are not unique, e.g. {sorted(set(dup))[:5]}; include {{id}} in slug_template")
    return out


def load_catalog(spec: CatalogSpec) -> gpd.GeoDataFrame:
    """Read the dataset in EPSG:4326, drop empty geometries, apply the filter, add identity columns."""
    gdf = gpd.read_file(spec.path).to_crs(epsg=4326)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if spec.filter:
        gdf = gdf.query(spec.filter).copy()
    return add_slug_columns(gdf, spec)


def requested_slugs(cfg: dict[str, Any], cli_slugs: list[str] | None = None) -> list[str]:
    """Reservoir IDs given on the command line, otherwise ``selection.reservoirs``; empty means the whole file."""
    return [str(s) for s in (cli_slugs or get_cfg(cfg, "selection.reservoirs", []) or [])]


# ----------------------------------------------------------------------------- provenance


@lru_cache(maxsize=8)
def _file_fingerprint(path: str, size: int, mtime: float) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=8)
def _source_fields(path: str, size: int, mtime: float) -> list[str]:
    import pyogrio

    return [str(f) for f in pyogrio.read_info(path)["fields"]]


def catalog_metadata(spec: CatalogSpec) -> dict[str, Any]:
    """Dataset-level metadata: which file, which version (sha256), and how it was read."""
    path = Path(spec.path)
    stat = path.stat()
    return {
        **asdict(spec),
        "fields": _source_fields(str(path.resolve()), stat.st_size, stat.st_mtime),
        "file_name": path.name,
        "file_bytes": stat.st_size,
        "file_modified": pd.Timestamp(stat.st_mtime, unit="s").isoformat(),
        "file_sha256": _file_fingerprint(str(path.resolve()), stat.st_size, stat.st_mtime),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def reservoir_metadata(row: pd.Series, fields: list[str] | None = None) -> dict[str, Any]:
    """Per-reservoir metadata: identity, the dataset's own attributes, and the polygon's extent.

    ``fields`` limits attributes to the dataset file's columns (pipeline bookkeeping
    columns added later are left out); None keeps every non-geometry column.
    """
    geom = row.geometry
    keep = set(fields) if fields is not None else None
    attrs = {
        str(k): _json_safe(v)
        for k, v in row.items()
        if k != "geometry" and k not in SLUG_FIELDS and (keep is None or k in keep)
    }
    out = {k: _json_safe(row.get(k)) for k in SLUG_FIELDS}
    out["attributes"] = attrs
    if geom is not None and not geom.is_empty:
        centroid = geom.representative_point()
        out["bounds_lonlat"] = [round(float(v), 6) for v in geom.bounds]
        out["point_lonlat"] = [round(float(centroid.x), 6), round(float(centroid.y), 6)]
    return out


# ----------------------------------------------------------------------------- corrected GRanD


GRAND_V13_ATTRIBUTES = [
    "GRAND_ID", "RES_NAME", "DAM_NAME", "ALT_NAME", "RIVER", "ALT_RIVER", "MAIN_BASIN", "SUB_BASIN", "NEAR_CITY",
    "ALT_CITY", "ADMIN_UNIT", "SEC_ADMIN", "COUNTRY", "SEC_CNTRY", "YEAR", "ALT_YEAR", "REM_YEAR", "DAM_HGT_M",
    "ALT_HGT_M", "DAM_LEN_M", "ALT_LEN_M", "AREA_SKM", "AREA_POLY", "AREA_REP", "AREA_MAX", "AREA_MIN", "CAP_MCM",
    "CAP_MAX", "CAP_REP", "CAP_MIN", "DEPTH_M", "DIS_AVG_LS", "DOR_PC", "ELEV_MASL", "CATCH_SKM", "CATCH_REP",
    "DATA_INFO", "USE_IRRI", "USE_ELEC", "USE_SUPP", "USE_FCON", "USE_RECR", "USE_NAVI", "USE_FISH", "USE_PCON",
    "USE_LIVE", "USE_OTHR", "MAIN_USE", "LAKE_CTRL", "MULTI_DAMS", "TIMELINE", "COMMENTS", "URL", "QUALITY",
    "EDITOR", "LONG_DD", "LAT_DD", "POLY_SRC",
]
GRAND_MIN_COLUMNS = ["GRAND_ID", "RES_NAME", "DAM_NAME", "AREA_SKM"]


def build_corrected_grand(grand_path: str | Path, glrsed_path: str | Path, out_geojson: str | Path, out_fgb: str | Path) -> gpd.GeoDataFrame:
    """GRanD v1.3 attributes on the union of the GRanD v1.3 and GLRSED v1.2 polygons.

    Each GLRSED polygon with a GRAND_ID is joined (inner) to that reservoir's GRanD
    attributes, and its geometry becomes the union of both polygons. AREA_SKM stays
    the GRanD value. Writes the full GeoJSON and the "-min" FlatGeobuf (GRAND_ID,
    RES_NAME, DAM_NAME, AREA_SKM, geometry; EPSG:4326).
    """
    grand = gpd.read_file(grand_path)
    glrsed = gpd.read_file(glrsed_path)
    glrsed = glrsed[~glrsed["GRAND_ID"].isna()].copy()
    glrsed["GRAND_ID"] = glrsed["GRAND_ID"].astype("int32")
    grand_geom = grand[["GRAND_ID", "geometry"]].to_crs(glrsed.crs).rename(columns={"geometry": "grand_geometry"})
    merged = pd.merge(glrsed, grand[GRAND_V13_ATTRIBUTES], on="GRAND_ID").merge(grand_geom, on="GRAND_ID")
    union = gpd.GeoSeries(merged.geometry, crs=glrsed.crs).make_valid().union(
        gpd.GeoSeries(merged["grand_geometry"], crs=glrsed.crs).make_valid(), align=False
    )
    merged = gpd.GeoDataFrame(merged.drop(columns=["grand_geometry", "geometry"]), geometry=union.values, crs=glrsed.crs)
    merged.to_file(out_geojson, driver="GeoJSON")

    lakes = gpd.read_file(out_geojson).to_crs(epsg=4326)
    keep = [c for c in GRAND_MIN_COLUMNS if c in lakes.columns]
    lakes_min = lakes[keep + ["geometry"]].copy()
    lakes_min.to_file(out_fgb, driver="FlatGeobuf")
    return lakes_min
