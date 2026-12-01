"""Configuration loading, layering, placeholder expansion and validation.

A config is JSON (or YAML when PyYAML is installed). On top of plain values it supports:

* ``"extends": "base.json"`` (or a list): load the named config(s) first, relative to
  this file, and deep-merge this file over them.
* ``${data_dir}``, ``${repo_dir}`` and ``${home}`` inside string values.
  ``data_dir`` is ``paths.data_dir`` when set, otherwise ``<repository>/data``.
* Keys starting with ``_`` (e.g. ``_comment``) are ignored.

:func:`resolve_config` does the above with the standard library only.
:func:`load_config` also validates keys against the schema, so a typo such as
``algorithm.windw_days`` is an error instead of a silently ignored setting.
"""

from __future__ import annotations

import difflib
import json
import re
import warnings
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any

PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_]+)\}")


class ConfigError(ValueError):
    """Raised for unreadable, unresolvable or invalid configs."""


def _load_yaml_if_available(text: str) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "PyYAML is not installed. Use JSON-formatted YAML, or install with `pip install pyyaml`."
        ) from exc
    return yaml.safe_load(text)


def _read_raw(cfg_path: Path) -> dict[str, Any]:
    text = cfg_path.read_text(encoding="utf-8")
    # YAML is a superset of JSON, so JSON-style YAML works without PyYAML.
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        raw = _load_yaml_if_available(text)
    if not isinstance(raw, dict):
        raise ConfigError(f"Config must be a mapping: {cfg_path}")
    return raw


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _strip_private(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _strip_private(v) for k, v in node.items() if not str(k).startswith("_")}
    if isinstance(node, list):
        return [_strip_private(v) for v in node]
    return node


def _load_layered(cfg_path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    cfg_path = cfg_path.resolve()
    if cfg_path in seen:
        raise ConfigError(f"Circular 'extends' chain: {' -> '.join(str(p) for p in (*seen, cfg_path))}")
    raw = _read_raw(cfg_path)
    parents = raw.pop("extends", None)
    if parents is None:
        return raw
    merged: dict[str, Any] = {}
    for parent in [parents] if isinstance(parents, str) else list(parents):
        merged = _deep_merge(merged, _load_layered(cfg_path.parent / parent, (*seen, cfg_path)))
    return _deep_merge(merged, raw)


def _expand(node: Any, values: dict[str, str], where: str = "") -> Any:
    if isinstance(node, dict):
        return {k: _expand(v, values, f"{where}.{k}" if where else k) for k, v in node.items()}
    if isinstance(node, list):
        return [_expand(v, values, where) for v in node]
    if isinstance(node, str):
        def repl(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in values:
                raise ConfigError(f"Unknown placeholder ${{{name}}} in {where or 'config'}")
            return values[name]

        return PLACEHOLDER_RE.sub(repl, node)
    return node


def resolve_config(
    path: str | Path,
    *,
    data_dir: str | Path | None = None,
    repo_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load a config, apply ``extends``, drop ``_`` keys and expand placeholders (stdlib only)."""
    from . import site as site_mod

    cfg = _strip_private(_load_layered(Path(path)))
    repo = Path(repo_dir) if repo_dir is not None else site_mod.REPO_DIR
    values = {"repo_dir": str(repo), "home": str(Path.home())}

    cfg_data_dir = cfg.get("paths", {}).get("data_dir") if isinstance(cfg.get("paths"), dict) else None
    if data_dir is None:
        data_dir = _expand(cfg_data_dir, values, "paths.data_dir") if cfg_data_dir is not None else repo / "data"
    values["data_dir"] = str(Path(data_dir).expanduser())
    cfg.setdefault("paths", {})["data_dir"] = values["data_dir"]

    return _expand(cfg, values)


def load_config(
    path: str | Path,
    *,
    strict: bool = True,
    data_dir: str | Path | None = None,
    repo_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve a config and validate its keys (errors when strict, warnings otherwise)."""
    cfg = resolve_config(path, data_dir=data_dir, repo_dir=repo_dir)
    problems = validate_config(cfg)
    if problems:
        message = f"Invalid config {path}:\n  " + "\n  ".join(problems)
        if strict:
            raise ConfigError(message)
        warnings.warn(message, stacklevel=2)
    return cfg


def get_cfg(cfg: dict[str, Any], key: str, default: Any = None) -> Any:
    parts = key.split(".")
    cur: Any = cfg
    for part in parts:
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


# ----------------------------------------------------------------------------- settings dataclasses

_CASTS = {"bool": bool, "int": int, "float": float, "str": str}


def settings_from_cfg(cls: type, cfg: dict[str, Any], section: str, special: dict[str, Any] | None = None) -> Any:
    """Build a settings dataclass from ``cfg[section]``.

    Each field reads ``<section>.<field>`` with the dataclass default as fallback, so
    defaults live only on the dataclass. Plain ``bool``/``int``/``float``/``str`` fields
    are cast; other annotations pass through. ``special`` supplies fields computed by
    the caller (aliases, values from other sections, derived defaults).
    """
    special = special or {}
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name in special:
            kwargs[f.name] = special[f.name]
            continue
        default = f.default if f.default is not MISSING else f.default_factory()  # type: ignore[misc]
        value = get_cfg(cfg, f"{section}.{f.name}", default)
        cast = _CASTS.get(f.type if isinstance(f.type, str) else getattr(f.type, "__name__", ""))
        kwargs[f.name] = cast(value) if cast is not None else value
    return cls(**kwargs)


# ----------------------------------------------------------------------------- schema

# Sections whose keys are read directly with get_cfg (kept in sync by tests/test_config.py).
_PLAIN_SECTIONS: dict[str, set[str]] = {
    "paths": {
        "data_dir", "base_dir", "jrc_root", "mask_cache_root", "opera_archives_root", "padded_archives_root",
        "require_mask_cache", "reservoir_status_cache", "results_root", "run_root", "s1_agg_work_root",
        "tile_store_root", "jrc_source_root", "manifest_dir", "hls_results_root", "reservoir_grid_root",
        "opera_supplement_root",
    },
    "preprocess": {
        "archive_after_master", "archive_include_dirs", "buffer_deg", "cleanup_work_dir", "cloud", "force_restage",
        "drop_nonoverlapping_tiles", "latest_granule_version", "manage_archives", "n_workers", "nodata", "overwrite", "overwrite_archive", "raw_source",
        "s1_on_reservoir_grid",
        "suffix", "verbose",
        "write_clip", "zip_compresslevel", "zip_mode",
    },
    "batch": {"continue_on_error"},
    "selection": {"require_jrc", "reservoirs"},
    "runtime": {"debug", "progress", "verbose"},
}
_DATASET_KEYS = {"enabled", "preferred_stage_order", "root", "date_range"}
_DATASET_NAMES = {"hls", "s1"}
# Read by S1AggregationSettings' shoreline overrides (s1_aggregation._shoreline_settings).
S1_SHORELINE_KEYS = {
    "shoreline_smooth_px", "shoreline_dilate_px", "shoreline_water_mode", "shoreline_visibility_ring_px",
    "shoreline_candidate_corridor_px", "shoreline_candidate_morph_px", "shoreline_perimeter_penalty_weight",
    "shoreline_support_mode", "gamma", "w_floor", "lambda_c2v",
}


def schema() -> dict[str, set[str]]:
    """Allowed keys per section, derived from the settings dataclasses plus the plain sections."""
    from .analysis.settings import AnalysisSettings
    from .catalog import CatalogSpec
    from .ice_correction import IceSettings
    from .download import DownloadSettings
    from .earth_engine import EarthEngineSettings
    from .prepare_inputs import PrepareSettings
    from .s1_aggregation import S1AggregationSettings
    from .shoreline_timeseries import AlgorithmSettings

    names = lambda cls: {f.name for f in fields(cls)}  # noqa: E731
    out = {k: set(v) for k, v in _PLAIN_SECTIONS.items()}
    out["algorithm"] = (names(AlgorithmSettings) - AlgorithmSettings.CONFIG_EXTERNAL) | {"enable_ice_correction"}
    out["ice"] = names(IceSettings) | {"only_candidate_slugs_file"}
    out["s1_aggregation"] = (names(S1AggregationSettings) - {"verbose"}) | S1_SHORELINE_KEYS
    out["reservoirs"] = names(CatalogSpec)
    out["prepare"] = names(PrepareSettings)
    out["download"] = names(DownloadSettings)
    out["earth_engine"] = names(EarthEngineSettings)
    out["analysis"] = names(AnalysisSettings)
    return out


def validate_config(cfg: dict[str, Any]) -> list[str]:
    """Return a list of problems (unknown sections or keys); empty when the config is valid."""
    allowed = schema()
    problems: list[str] = []

    def unknown(key: str, choices: set[str], where: str) -> str:
        hint = difflib.get_close_matches(key, sorted(choices), n=1)
        return f"unknown key '{where}{key}'" + (f" (did you mean '{where}{hint[0]}'?)" if hint else "")

    for section, body in cfg.items():
        if section == "datasets":
            if not isinstance(body, dict):
                problems.append("'datasets' must be a mapping")
                continue
            for name, ds in body.items():
                if name not in _DATASET_NAMES:
                    problems.append(unknown(name, _DATASET_NAMES, "datasets."))
                elif isinstance(ds, dict):
                    problems.extend(unknown(k, _DATASET_KEYS, f"datasets.{name}.") for k in ds if k not in _DATASET_KEYS)
            continue
        if section not in allowed:
            problems.append(unknown(section, set(allowed) | {"datasets"}, ""))
            continue
        if not isinstance(body, dict):
            problems.append(f"section '{section}' must be a mapping")
            continue
        problems.extend(unknown(k, allowed[section], f"{section}.") for k in body if k not in allowed[section])
    return problems
