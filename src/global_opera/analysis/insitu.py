"""Collated in-situ reservoir records (``validation/in_situ/collated/<GRAND_ID>_<name>.csv``).

Each file has ``date, area_skm, elevation_m, storage_km3, datum``. The datum text says how
area was obtained: "... area_skm derived from dS/dE" -> derived from storage and elevation;
"NOT APPLICABLE: storage only" -> no area; anything else with area values -> published area.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

PUBLISHED, DERIVED, NO_AREA = "published", "derived", "none"


def area_type_from_datum(datum: object, has_area: bool) -> str:
    text = str(datum or "").lower()
    if not has_area or "storage only" in text:
        return NO_AREA
    if "derived" in text:
        return DERIVED
    return PUBLISHED


def read_series(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    for column in ("area_skm", "elevation_m", "storage_km3"):
        frame[column] = pd.to_numeric(frame.get(column), errors="coerce")
    return frame.dropna(subset=["date"]).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def _summarize(path: Path, start: str | None, end: str | None) -> dict:
    series = read_series(path)
    window = series
    if start is not None:
        window = window[window["date"] >= pd.Timestamp(start)]
    if end is not None:
        window = window[window["date"] <= pd.Timestamp(end)]
    datum = series["datum"].dropna().mode().iloc[0] if series["datum"].notna().any() else None
    return {
        "GRAND_ID": int(path.stem.split("_", 1)[0]),
        "path": str(path),
        "area_type": area_type_from_datum(datum, bool(series["area_skm"].notna().any())),
        "datum": datum,
        "n_area": int(window["area_skm"].notna().sum()),
        "n_elevation": int(window["elevation_m"].notna().sum()),
        "n_storage": int(window["storage_km3"].notna().sum()),
        "first": window["date"].min(),
        "last": window["date"].max(),
    }


def collated_index(root: str | Path, start: str | None = None, end: str | None = None, workers: int = 8) -> pd.DataFrame:
    """One row per in-situ reservoir: area type and how many records fall in [start, end]."""
    paths = sorted(Path(root).glob("*.csv"))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(lambda p: _summarize(p, start, end), paths))
    return pd.DataFrame(rows).sort_values("GRAND_ID").reset_index(drop=True)
