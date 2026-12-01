"""SWOT LakeSP (Prior Lake) time series from the PO.DAAC Hydrocron service, and their screening.

Which lakes to fetch comes from a small table (``analysis.swot_lake_ids_csv``) with one row per
reservoir: ``reservoir_id`` (the reservoir's ID in the polygon file) and ``pld_id`` (its lake ID
in the SWOT Prior Lake Database).

One CSV per lake is cached as ``<swot_dir>/raw/g<reservoir_id>_p<pld_id>.csv`` exactly as
Hydrocron returned it (placeholder "no_data" rows removed); a rerun skips files already present.

:func:`screen` accepts a pass when it has a valid WSE with positive uncertainty, ``quality_f = 0``,
``xovr_cal_q`` in {0, 1} and no ice flag. :func:`usable_area` marks the accepted passes whose
LakeSP area is also considered usable (``partial_f = 0``, ``dark_frac <= 0.1`` and an absolute
cross-track distance of 10-60 km).
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HYDROCRON_URL = "https://soto.podaac.earthdatacloud.nasa.gov/hydrocron/v1/timeseries"
FIELDS = ("lake_id,time_str,time,wse,wse_u,wse_r_u,wse_std,area_total,area_tot_u,quality_f,partial_f,dark_frac,"
          "ice_clim_f,ice_dyn_f,xovr_cal_q,xtrk_dist,layovr_val,cycle_id,pass_id,continent_id,p_ref_wse,p_ref_area,crid")
FILL_VALUES = [-999999999999.0, -999999999999, -999]


def lake_ids(path: str | Path) -> pd.DataFrame:
    """The reservoir -> SWOT lake table, with columns ``GRAND_ID`` (the reservoir ID) and ``pld_id``."""
    table = pd.read_csv(path)
    table = table.rename(columns={"reservoir_id": "GRAND_ID", "grand_id": "GRAND_ID"})
    if not {"GRAND_ID", "pld_id"} <= set(table.columns):
        raise ValueError(f"{path} needs the columns reservoir_id and pld_id")
    table = table.dropna(subset=["GRAND_ID", "pld_id"]).astype({"GRAND_ID": int, "pld_id": "int64"})
    return table[["GRAND_ID", "pld_id"]].drop_duplicates("GRAND_ID").sort_values("GRAND_ID").reset_index(drop=True)


def raw_path(swot_dir: str | Path, gid: int, pld_id: int) -> Path:
    return Path(swot_dir) / "raw" / f"g{int(gid)}_p{int(pld_id)}.csv"


def fetch_lakesp(pld_id: int, start: str, end: str, collection: str, retries: int = 4, timeout: int = 120) -> pd.DataFrame:
    """All LakeSP passes of one PLD lake between start and end (ISO dates), placeholder rows removed."""
    import requests

    params = {"feature": "PriorLake", "feature_id": str(int(pld_id)), "collection_name": collection,
              "start_time": f"{start}T00:00:00Z", "end_time": f"{end}T23:59:59Z", "output": "csv", "fields": FIELDS}
    for attempt in range(retries):
        try:
            r = requests.get(HYDROCRON_URL, params=params, timeout=timeout)
        except requests.RequestException:
            r = None
        if r is not None and r.status_code == 200:
            frame = pd.read_csv(io.StringIO(r.json()["results"]["csv"]), dtype={"lake_id": str})
            return frame[frame["time_str"].astype(str) != "no_data"].reset_index(drop=True)
        if r is not None and r.status_code in (400, 404):
            text = r.text.lower()
            if "no results" in text or "not found" in text or "no data" in text:
                return pd.DataFrame(columns=FIELDS.split(","))
            raise RuntimeError(f"Hydrocron {r.status_code} for {pld_id}: {r.text[:200]}")
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Hydrocron failed for {pld_id} after {retries} attempts")


def download(targets: pd.DataFrame, swot_dir: str | Path, start: str, end: str, collection: str,
             workers: int = 4, overwrite: bool = False) -> pd.DataFrame:
    """Fetch every target lake into the raw cache; returns (and writes) a download log."""
    from concurrent.futures import ThreadPoolExecutor

    from tqdm.auto import tqdm

    swot_dir = Path(swot_dir)
    (swot_dir / "raw").mkdir(parents=True, exist_ok=True)

    def one(row) -> dict:
        path = raw_path(swot_dir, row.GRAND_ID, row.pld_id)
        if path.exists() and not overwrite:
            return {"GRAND_ID": row.GRAND_ID, "pld_id": row.pld_id, "status": "cached", "n_passes": None, "error": None}
        try:
            frame = fetch_lakesp(row.pld_id, start, end, collection)
            tmp = path.with_suffix(".csv.tmp")
            frame.to_csv(tmp, index=False)
            tmp.replace(path)
            return {"GRAND_ID": row.GRAND_ID, "pld_id": row.pld_id, "status": "ok", "n_passes": len(frame), "error": None}
        except Exception as exc:  # noqa: BLE001 - one lake must not stop the download
            return {"GRAND_ID": row.GRAND_ID, "pld_id": row.pld_id, "status": "failed", "n_passes": None, "error": str(exc)[:300]}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(tqdm(ex.map(one, targets.itertuples(index=False)), total=len(targets), desc="hydrocron"))
    log = pd.DataFrame(rows)
    stamp = pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")
    log.to_csv(swot_dir / f"download_log_{stamp}.csv", index=False)
    (swot_dir / "download_request.json").write_text(json.dumps(
        {"url": HYDROCRON_URL, "collection": collection, "start": start, "end": end, "fields": FIELDS,
         "requested_at": pd.Timestamp.now(tz="UTC").isoformat(), "n_lakes": len(targets)}, indent=2), encoding="utf-8")
    return log


def read_lakesp(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"lake_id": str}, na_values=FILL_VALUES, low_memory=False)
    frame = frame[[c for c in frame.columns if not c.endswith("_units")]]
    frame["datetime"] = pd.to_datetime(frame["time_str"], errors="coerce", utc=True).dt.tz_localize(None)
    frame["date"] = frame["datetime"].dt.normalize()
    for col in FIELDS.split(","):
        if col in frame and col not in ("lake_id", "time_str", "crid"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    keys = ["datetime"] + [c for c in ("cycle_id", "pass_id") if c in frame]
    return frame.dropna(subset=["datetime"]).drop_duplicates(keys).sort_values("datetime").reset_index(drop=True)


def screen(frame: pd.DataFrame) -> pd.DataFrame:
    """Add ``accepted`` and ``reject_reason``: valid WSE and uncertainty, quality and cross-over flags, no ice."""
    out = frame.copy()
    wse, wse_u = out["wse"], out["wse_u"]
    ice_dyn = out.get("ice_dyn_f", pd.Series(np.nan, index=out.index))
    ice_clim = out.get("ice_clim_f", pd.Series(np.nan, index=out.index))
    checks = {
        "no wse": ~np.isfinite(wse),
        "invalid wse_u": ~(np.isfinite(wse_u) & (wse_u > 0)),
        "quality_f != 0": out["quality_f"] != 0,
        "xovr_cal_q not in {0,1}": ~out["xovr_cal_q"].isin([0, 1]),
        "ice": (ice_dyn.notna() & (ice_dyn > 0)) | (ice_dyn.isna() & (ice_clim == 2)),
    }
    reason = pd.Series("", index=out.index)
    for name, bad in checks.items():
        reason = reason.where(~bad | (reason != ""), name)
    out["reject_reason"] = reason.where(reason != "", "accepted")
    out["accepted"] = reason == ""
    return out


def usable_area(frame: pd.DataFrame, dark_frac_max: float = 0.1, xtrk_km: tuple[float, float] = (10.0, 60.0)) -> pd.Series:
    """Passes whose LakeSP area is considered usable: not partial, little dark water, mid-swath."""
    xtrk = pd.to_numeric(frame["xtrk_dist"], errors="coerce").abs() / 1000.0  # LakeSP gives metres
    return ((frame["partial_f"] == 0) & (pd.to_numeric(frame["dark_frac"], errors="coerce") <= dark_frac_max)
            & (xtrk >= xtrk_km[0]) & (xtrk <= xtrk_km[1]) & (pd.to_numeric(frame["area_total"], errors="coerce") > 0))
