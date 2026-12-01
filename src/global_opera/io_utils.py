"""Tabular IO helpers with CSV-first and optional Parquet."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _coerce_value(value: str) -> Any:
    text = value.strip()
    if text == "":
        return None
    if text in {"True", "False"}:
        return text == "True"
    # Keep ISO dates and text as-is.
    if "-" in text and len(text) == 10 and text[4] == "-" and text[7] == "-":
        return text
    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        return text


def read_csv_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        out: list[dict[str, Any]] = []
        for row in reader:
            out.append({k: _coerce_value(v) for k, v in row.items()})
        return out


def write_csv_records(
    path: Path,
    rows: list[dict[str, Any]],
    field_order: list[str] | None = None,
) -> None:
    ensure_parent(path)
    if not rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            f.write("")
        return

    keys = field_order or sorted(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def maybe_write_parquet(path: Path, rows: list[dict[str, Any]]) -> bool:
    if not rows:
        return False
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
    except Exception:
        return False
    ensure_parent(path)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)
    return True


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_parent(path)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

