"""SWOT LakeSP screening on small synthetic tables (no data needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from global_opera.analysis.swot import lake_ids, screen, usable_area


def test_screen_reasons() -> None:
    f = pd.DataFrame({"wse": [10.0, np.nan, 10.0, 10.0, 10.0, 10.0], "wse_u": [0.1, 0.1, 0.0, 0.1, 0.1, 0.1],
                      "quality_f": [0, 0, 0, 1, 0, 0], "xovr_cal_q": [1, 0, 0, 0, 2, 0],
                      "ice_dyn_f": [0, 0, 0, 0, 0, np.nan], "ice_clim_f": [0, 0, 0, 0, 0, 2]})
    out = screen(f)
    assert out["reject_reason"].tolist() == ["accepted", "no wse", "invalid wse_u", "quality_f != 0", "xovr_cal_q not in {0,1}", "ice"]


def test_usable_lakesp_area() -> None:
    f = pd.DataFrame({"partial_f": [0, 1, 0, 0, 0, 0], "dark_frac": [0.05, 0.05, 0.3, 0.05, 0.05, 0.05],
                      "xtrk_dist": [-30000.0, 30000.0, 30000.0, 5000.0, 65000.0, 30000.0], "area_total": [5.0, 5.0, 5.0, 5.0, 5.0, 0.0]})
    assert usable_area(f).tolist() == [True, False, False, False, False, False]


def test_lake_id_table(tmp_path: Path) -> None:
    path = tmp_path / "ids.csv"
    path.write_text("reservoir_id,pld_id\n1280,7510104473\n7,\n", encoding="utf-8")
    table = lake_ids(path)
    assert table.to_dict("records") == [{"GRAND_ID": 1280, "pld_id": 7510104473}]
