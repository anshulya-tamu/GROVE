"""Google Earth Engine exports: JRC occurrence per reservoir, and ERA5-Land daily temperature / lake ice.

Both submit Earth Engine batch tasks that write to Google Drive; copy the results
into the data directory afterwards:

    JRC   Drive/<folder>/<slug>.tif            -> paths.jrc_source_root/<slug>.tif   (then `prepare --steps align-jrc`)
    ERA5  Drive/<folder>/era5_temp_SSSSS_EEEEE__<start>_<end>.csv -> ${data_dir}/forcing/era5_reservoir_temperature/

ERA5 chunk numbers are row positions in the reservoir table used for the export
(not reservoir IDs); ice_correction.era5_id_index() maps IDs to files. With
``--points existing`` a new period reuses the sample points and chunks of the files
already in ice.era5_root, so every period of a reservoir is sampled at the same location.

Requires the ``earthengine-api`` package and credentials (``earthengine authenticate``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd
from shapely.geometry import box

from .config import settings_from_cfg


@dataclass
class EarthEngineSettings:
    project: str | None = None  # your Earth Engine cloud project (config: earth_engine.project)
    jrc_image: str = "JRC/GSW1_4/GlobalSurfaceWater"
    jrc_band: str = "occurrence"
    jrc_buffer_deg: float = 0.01
    jrc_scale_m: int = 30
    jrc_drive_folder: str = "grove_jrc_occurrence"
    era5_dataset: str = "ECMWF/ERA5_LAND/DAILY_AGGR"
    era5_scale_m: int = 11132
    era5_chunk_size: int = 200
    era5_date_start: str = "2022-09-01"
    era5_date_end: str = "2026-06-01"  # exclusive
    era5_drive_folder: str = "grove_era5_reservoir_temperature"

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> "EarthEngineSettings":
        return settings_from_cfg(cls, cfg, "earth_engine")


def initialize(project: str | None):
    import ee

    if not project or str(project).startswith("your-"):
        raise ValueError("Set earth_engine.project in the config to your Earth Engine cloud project.")

    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project)
    return ee


def safe_task_name(s: str, maxlen: int = 100) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(s))
    return s[:maxlen]


# ----------------------------------------------------------------------------- JRC


def jrc_export_spec(row, settings: EarthEngineSettings) -> dict[str, Any]:
    """Region and UTM CRS for one reservoir's JRC export (no Earth Engine call)."""
    geom_buf = row.geometry.buffer(settings.jrc_buffer_deg)
    minx, miny, maxx, maxy = geom_buf.bounds
    centroid = box(minx, miny, maxx, maxy).centroid
    utm_zone = int((centroid.x + 180) // 6) + 1
    utm_epsg = f"EPSG:{326 if centroid.y >= 0 else 327}{utm_zone:02d}"
    return {"slug": row["slug"], "bounds": (minx, miny, maxx, maxy), "utm_epsg": utm_epsg, "description": safe_task_name(f"JRC_GSW_{row['slug']}")}


def submit_jrc_export(ee, row, settings: EarthEngineSettings) -> dict[str, Any]:
    spec = jrc_export_spec(row, settings)
    minx, miny, maxx, maxy = spec["bounds"]
    roi_bbox = ee.Geometry.Rectangle([minx, miny, maxx, maxy], proj="EPSG:4326", geodesic=False)
    # Unmask before clipping; export parameters define CRS, scale and region.
    jrc_img = ee.Image(settings.jrc_image).select(settings.jrc_band).unmask(0, False).toUint8().clip(roi_bbox)
    task = ee.batch.Export.image.toDrive(
        image=jrc_img,
        description=spec["description"],
        folder=settings.jrc_drive_folder,
        fileNamePrefix=spec["slug"],
        region=roi_bbox,
        scale=settings.jrc_scale_m,
        crs=spec["utm_epsg"],
        maxPixels=1e13,
        fileFormat="GeoTIFF",
        formatOptions={"cloudOptimized": True},
    )
    task.start()
    return {**spec, "task_id": task.id}


# ----------------------------------------------------------------------------- ERA5


def era5_sample_table(catalog) -> pd.DataFrame:
    """Reservoir sample points: shapely representative_point in EPSG:4326, in catalog row order, 200 per chunk."""
    lakes = catalog.reset_index(drop=True).copy()
    lakes["sample_point"] = lakes.geometry.representative_point()
    lakes["sample_lon"] = lakes["sample_point"].x
    lakes["sample_lat"] = lakes["sample_point"].y
    lakes["GRAND_ID"] = lakes["source_id"].astype(int)
    lakes["res_name"] = [str(r or d or s) for r, d, s in zip(lakes.get("RES_NAME", [None] * len(lakes)),
                                                            lakes.get("DAM_NAME", [None] * len(lakes)), lakes["slug"])]
    return lakes


def catalog_chunks(lakes: pd.DataFrame, chunk_size: int) -> pd.Series:
    pos = pd.Series(range(len(lakes)), index=lakes.index)
    start = (pos // chunk_size) * chunk_size
    stop = (start + chunk_size).clip(upper=len(lakes)) - 1
    return "era5_temp_" + start.map("{:05d}".format) + "_" + stop.map("{:05d}".format)


def era5_points_from_files(era5_root) -> pd.DataFrame:
    """Sample points of an earlier export, read back from its files: one row per reservoir, with its chunk name."""
    from pathlib import Path

    from .ice_correction import list_era5_files

    cols = ["GRAND_ID", "slug", "res_name", "sample_lat", "sample_lon"]
    frames = []
    for path in list_era5_files(era5_root):
        chunk = path.stem.split("__", 1)[0]
        if path.suffix.lower() != ".csv" or chunk != path.stem:  # the original files define the chunks
            continue
        d = pd.read_csv(path, usecols=lambda c: c in cols).drop_duplicates("GRAND_ID")
        frames.append(d.assign(chunk=chunk))
    if not frames:
        raise FileNotFoundError(f"No ERA5 files with sample points under {Path(era5_root)}")
    return pd.concat(frames, ignore_index=True).drop_duplicates("GRAND_ID")


def _points_fc(ee, chunk):
    features = []
    for row in chunk.itertuples(index=False):
        features.append(
            ee.Feature(
                ee.Geometry.Point([float(row.sample_lon), float(row.sample_lat)]),
                {
                    "slug": str(row.slug),
                    "GRAND_ID": int(row.GRAND_ID),
                    "res_name": str(row.res_name),
                    "sample_lat": float(row.sample_lat),
                    "sample_lon": float(row.sample_lon),
                },
            )
        )
    return ee.FeatureCollection(features)


def period_suffix(date_start: str, date_end: str) -> str:
    """'__2026-05-01_2026-05-31' for start 2026-05-01 and (exclusive) end 2026-06-01."""
    last = (pd.Timestamp(date_end) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return f"__{pd.Timestamp(date_start):%Y-%m-%d}_{last}"


def _era5_samples(ee, points_fc, settings: EarthEngineSettings, date_start: str, date_end: str):
    ic = ee.ImageCollection(settings.era5_dataset).filterDate(date_start, date_end)

    def prep(img):
        img = ee.Image(img)
        out = ee.Image.cat([
            img.select("temperature_2m").subtract(273.15).rename("t2m_c"),
            img.select("temperature_2m_min").subtract(273.15).rename("t2m_min_c"),
            img.select("temperature_2m_max").subtract(273.15).rename("t2m_max_c"),
            img.select("lake_ice_depth").rename("lake_ice_depth_m"),
            img.select("lake_ice_depth_min").rename("lake_ice_depth_min_m"),
            img.select("lake_ice_depth_max").rename("lake_ice_depth_max_m"),
        ])
        return out.copyProperties(img, img.propertyNames())

    def sample_one_image(img):
        img = ee.Image(img)
        sampled = img.sampleRegions(collection=points_fc, scale=settings.era5_scale_m, geometries=False)
        return sampled.map(lambda f: f.set({"date": img.date().format("YYYY-MM-dd"), "image_id": img.get("system:index")}))

    return ee.FeatureCollection(ic.map(prep).map(sample_one_image)).flatten()


def submit_era5_exports(ee, points: pd.DataFrame, settings: EarthEngineSettings, date_start: str, date_end: str) -> pd.DataFrame:
    """One Drive export per chunk of ``points`` (columns GRAND_ID, slug, res_name, sample_lat, sample_lon, chunk)."""
    suffix = period_suffix(date_start, date_end)
    tasks = []
    for chunk_name, chunk in points.groupby("chunk", sort=True):
        desc = f"{chunk_name}{suffix}"
        task = ee.batch.Export.table.toDrive(
            collection=_era5_samples(ee, _points_fc(ee, chunk), settings, date_start, date_end),
            description=desc,
            folder=settings.era5_drive_folder,
            fileNamePrefix=desc,
            fileFormat="CSV",
        )
        task.start()
        tasks.append({"description": desc, "n_reservoirs": len(chunk),
                      "first_slug": chunk.iloc[0]["slug"], "last_slug": chunk.iloc[-1]["slug"], "task_id": task.id})
    return pd.DataFrame(tasks)


def run_earth_engine(cfg: dict[str, Any], args) -> int:
    """``python -m global_opera earth-engine {check,jrc,era5}``."""
    from .catalog import CatalogSpec, load_catalog
    from .config import get_cfg

    settings = EarthEngineSettings.from_cfg(cfg)
    ee = initialize(settings.project)
    if args.ee_cmd == "check":
        print("Earth Engine OK:", ee.Image(settings.jrc_image).bandNames().getInfo())
        return 0
    if args.ee_cmd == "era5" and getattr(args, "points", "catalog") == "existing":
        points = era5_points_from_files(get_cfg(cfg, "ice.era5_root"))
    else:
        catalog = load_catalog(CatalogSpec.from_cfg(cfg))
        points = era5_sample_table(catalog)
        points["chunk"] = catalog_chunks(points, settings.era5_chunk_size)
    from .catalog import requested_slugs

    slugs = requested_slugs(cfg, args.slug)
    if slugs:
        points = points[points["slug"].isin(set(slugs))]
    if args.ee_cmd == "jrc":
        rows = [submit_jrc_export(ee, row, settings) for _, row in points.iterrows()]
        print(pd.DataFrame(rows).to_string(index=False))
    else:
        df = submit_era5_exports(ee, points, settings, args.start or settings.era5_date_start, args.end or settings.era5_date_end)
        print(df.to_string(index=False))
    return 0
