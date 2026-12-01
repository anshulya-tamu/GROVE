"""Metadata files written next to output tables (``<table>.meta.json``)."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from . import __version__
from .catalog import CatalogSpec, catalog_metadata, reservoir_metadata
from .site import REPO_DIR

META_SCHEMA = "global-opera/output-metadata/v1"


@lru_cache(maxsize=1)
def code_metadata() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], cwd=REPO_DIR, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {
        "package_version": __version__,
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
    }


def metadata_path(table_path: str | Path) -> Path:
    table_path = Path(table_path)
    return table_path.with_name(table_path.stem + ".meta.json")


def write_table_metadata(
    table_path: str | Path,
    *,
    cfg: dict[str, Any],
    reservoir_row: pd.Series,
    table: pd.DataFrame | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write ``<table>.meta.json``: dataset and reservoir metadata, code version, config, table summary."""
    dataset = catalog_metadata(CatalogSpec.from_cfg(cfg))
    meta: dict[str, Any] = {
        "schema": META_SCHEMA,
        "table": Path(table_path).name,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "reservoir": reservoir_metadata(reservoir_row, fields=dataset["fields"]),
        "dataset": dataset,
        "code": code_metadata(),
    }
    if table is not None:
        meta["rows"] = int(len(table))
        if "date" in table.columns and len(table):
            dates = pd.to_datetime(table["date"], errors="coerce")
            meta["date_range"] = [str(dates.min().date()), str(dates.max().date())] if dates.notna().any() else None
        if "product" in table.columns:
            meta["rows_by_product"] = {str(k): int(v) for k, v in table["product"].value_counts().sort_index().items()}
    if extra:
        meta.update(extra)
    meta["config"] = cfg
    out = metadata_path(table_path)
    out.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return out
