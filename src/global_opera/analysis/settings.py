"""``analysis`` config section: where the analyses read in situ and SWOT data and write their tables."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import get_cfg, settings_from_cfg


@dataclass
class AnalysisSettings:
    insitu_dir: str | None = None  # one CSV per reservoir; default ${data_dir}/validation/in_situ
    swot_lake_ids_csv: str | None = None  # reservoir_id, pld_id; default ${data_dir}/validation/swot_lake_ids.csv
    swot_dir: str | None = None  # default ${data_dir}/validation/swot
    output_dir: str | None = None  # default ${data_dir}/analysis
    models_dir: str | None = None  # fitted U90 and area-uncertainty models; default ${repo_dir}/models
    swot_collection: str = "SWOT_L2_HR_LakeSP_D"
    swot_start: str = "2023-03-29"
    swot_end: str = "2026-05-31"
    period_start: str = "2023-01-01"
    period_end: str = "2026-05-31"

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> "AnalysisSettings":
        from ..site import REPO_DIR

        s = settings_from_cfg(cls, cfg, "analysis")
        data = Path(get_cfg(cfg, "paths.data_dir"))
        defaults = {
            "insitu_dir": data / "validation" / "in_situ",
            "swot_lake_ids_csv": data / "validation" / "swot_lake_ids.csv",
            "swot_dir": data / "validation" / "swot",
            "output_dir": data / "analysis",
            "models_dir": REPO_DIR / "models",
        }
        for name, value in defaults.items():
            if getattr(s, name) is None:
                setattr(s, name, str(value))
        return s
