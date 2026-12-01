"""Where the repository is. The data directory is ``paths.data_dir`` in the config file
(``<repository>/data`` when a config does not set it)."""

from __future__ import annotations

from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
