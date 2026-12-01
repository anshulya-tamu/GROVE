"""Prepared inputs: status table, job lists and the mask cache (synthetic inputs; no data needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from global_opera.prepare_inputs import PrepareSettings, build_reservoir_status_flags, selected_slugs, write_manifests


def test_a_reservoir_is_ready_when_it_has_jrc_and_preprocessed_hls(tmp_path: Path) -> None:
    catalog = pd.DataFrame({"slug": ["1_a", "2_b", "3_c"], "GRAND_ID": [1, 2, 3], "AREA_SKM": [0.5, 50.0, 5000.0],
                            "has_raw_hls_archive": [True, True, True], "has_raw_s1_archive": [False, True, True],
                            "has_jrc": [True, False, True]})
    audit = pd.DataFrame({"slug": ["1_a", "2_b", "3_c"] * 2, "product": ["hls"] * 3 + ["s1"] * 3,
                          "output_archive": ["x"] * 6, "status": ["preprocessed", "preprocessed", "partial", "no_raw", "preprocessed", "preprocessed"],
                          "n_raw_dates": [10] * 6, "n_pad_dates": [10] * 6, "n_missing_pad_dates": [0] * 6})
    status = build_reservoir_status_flags(catalog, audit, PrepareSettings(), tmp_path)
    assert status.set_index("slug")["timeseries_ready"].to_dict() == {"1_a": True, "2_b": False, "3_c": True}
    assert selected_slugs(status) == ["1_a", "3_c"]


def test_job_lists_are_chunks_of_the_selected_reservoirs(tmp_path: Path) -> None:
    slugs = [f"{i}_r" for i in range(5)]
    out = write_manifests(tmp_path, slugs, PrepareSettings(chunk_size=2))
    assert out["n_slugs"] == 5 and out["n_chunks"] == 3
    assert (tmp_path / "grove_slugs_chunk_002.txt").read_text() == "4_r\n"
    assert pd.read_csv(tmp_path / "grove_selected_slugs.csv")["slug"].tolist() == slugs


def test_cached_masks_are_rebuilt_when_the_grid_changed(tmp_path: Path) -> None:
    import rasterio
    from rasterio.transform import from_origin

    from global_opera.prepare_inputs import _mask_matches_jrc
    from global_opera.shoreline_timeseries import write_reservoir_mask_cache

    def jrc(name, x0):
        p = tmp_path / name
        with rasterio.open(p, "w", driver="GTiff", height=5, width=6, count=1, dtype="uint8", crs="EPSG:32614",
                           transform=from_origin(x0, 3000000, 30, 30)) as dst:
            dst.write(np.zeros((1, 5, 6), dtype="uint8"))
        with rasterio.open(p) as src:
            return p, src.profile

    old, old_prof = jrc("old.tif", 500000)
    new, _ = jrc("new.tif", 500030)  # same size, grid shifted by one pixel
    mask = np.zeros((5, 6), bool)
    path = write_reservoir_mask_cache(tmp_path, "1_a", mask, mask, old_prof, 0.01)
    assert _mask_matches_jrc(path, str(old)) and not _mask_matches_jrc(path, str(new))
    assert _mask_matches_jrc(path, None)
