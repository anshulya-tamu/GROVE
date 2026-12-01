"""Config loading: layering, placeholders, key validation (no data needed)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from global_opera.config import ConfigError, load_config, resolve_config, schema
from global_opera.site import REPO_DIR

CONFIGS = [REPO_DIR / "config.json", REPO_DIR / "configs" / "defaults.json"]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_shipped_configs_are_valid(path: Path) -> None:
    cfg = load_config(path, data_dir="/tmp/data", repo_dir="/somewhere/grove")
    assert "${" not in json.dumps(cfg), "unexpanded placeholder"


def test_user_config_sits_on_top_of_the_defaults() -> None:
    cfg = load_config(REPO_DIR / "config.json")
    assert cfg["paths"]["data_dir"] == str(REPO_DIR / "data")
    assert cfg["paths"]["results_root"] == str(REPO_DIR / "data" / "results" / "grove")
    assert cfg["reservoirs"]["path"].startswith(cfg["paths"]["data_dir"])
    assert cfg["algorithm"]["thr_coarse"][0] == 5 and cfg["algorithm"]["scene_max_workers"] == 4


def test_schema_covers_every_literal_get_cfg_key() -> None:
    allowed = schema()
    missing = []
    for path in (REPO_DIR / "src" / "global_opera").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "get_cfg" and len(node.args) >= 2:
                key = node.args[1]
                if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                    continue
                section, _, name = key.value.partition(".")
                if section == "datasets":
                    continue
                if name not in allowed.get(section, set()):
                    missing.append(f"{path.name}: {key.value}")
    assert not missing, f"keys read in code but missing from config.schema(): {missing}"


def write(tmp_path: Path, name: str, obj: dict) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def test_extends_merges_and_child_wins(tmp_path: Path) -> None:
    write(tmp_path, "base.json", {"algorithm": {"window_days": 10, "gamma": 1.0}, "batch": {"continue_on_error": True}})
    child = write(tmp_path, "child.json", {"_about": "x", "extends": "base.json", "algorithm": {"window_days": 14}})
    cfg = load_config(child, data_dir="/d")
    assert cfg == {"algorithm": {"window_days": 14, "gamma": 1.0}, "batch": {"continue_on_error": True}, "paths": {"data_dir": "/d"}}


def test_placeholders_use_data_dir_and_repo_dir(tmp_path: Path) -> None:
    path = write(tmp_path, "c.json", {"paths": {"jrc_root": "${data_dir}/jrc", "base_dir": "${repo_dir}"}})
    cfg = resolve_config(path, data_dir="/d", repo_dir="/r")
    assert cfg["paths"] == {"jrc_root": "/d/jrc", "base_dir": "/r", "data_dir": "/d"}


def test_data_dir_comes_from_the_config_or_defaults_to_the_repository(tmp_path: Path) -> None:
    path = write(tmp_path, "c.json", {"paths": {"data_dir": "${repo_dir}/mydata", "jrc_root": "${data_dir}/jrc"}})
    assert resolve_config(path, repo_dir="/r")["paths"]["jrc_root"] == "/r/mydata/jrc"
    path = write(tmp_path, "d.json", {"paths": {"jrc_root": "${data_dir}/jrc"}})
    assert resolve_config(path, repo_dir="/r")["paths"]["jrc_root"] == "/r/data/jrc"


def test_unknown_key_is_an_error_with_suggestion(tmp_path: Path) -> None:
    path = write(tmp_path, "c.json", {"algorithm": {"windw_days": 3}})
    with pytest.raises(ConfigError, match=r"did you mean 'algorithm.window_days'"):
        load_config(path)
    with pytest.warns(UserWarning):
        load_config(path, strict=False)


def test_unknown_placeholder_and_cycles_are_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Unknown placeholder"):
        resolve_config(write(tmp_path, "p.json", {"paths": {"run_root": "${nope}/x"}}))
    write(tmp_path, "a.json", {"extends": "b.json"})
    with pytest.raises(ConfigError, match="Circular"):
        resolve_config(write(tmp_path, "b.json", {"extends": "a.json"}))
