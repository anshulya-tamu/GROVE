"""Helpers shared by the tutorial notebooks: the config, one reservoir's files, and class-map plots."""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:  # lets the notebooks run without `pip install -e .`
    sys.path.insert(0, str(REPO / "src"))

#: The config file every notebook and command uses. Set GROVE_CONFIG to use another file.
CONFIG = os.environ.get("GROVE_CONFIG", str(REPO / "config.json"))

CLASS_COLORS = {0: "#d9d2c5", 1: "#1f6fb5", 2: "#7fb8e6", 252: "#b9f0f0", 253: "#f4f4f4", 254: "#d9d2c5", 255: "#f4f4f4"}
CLASS_LABELS = {0: "land", 1: "open water", 2: "partial water", 252: "snow/ice", 253: "unresolved (cloud, shadow, no data)"}


def setup():
    """The loaded config and the first reservoir of ``selection.reservoirs``."""
    from global_opera.config import load_config

    cfg = load_config(CONFIG)
    selected = cfg["selection"]["reservoirs"]
    if not selected:
        raise ValueError("The tutorial needs a reservoir: set selection.reservoirs in the config.")
    return cfg, str(selected[0])


def run(command: str) -> None:
    """Run ``python -m global_opera <command> --config <CONFIG>`` and print its summary lines."""
    import subprocess

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(REPO / "src"), os.environ.get("PYTHONPATH")])))
    cmd = [sys.executable, "-m", "global_opera", *command.split(), "--config", CONFIG]
    print("$ python -m global_opera", command, "--config config.json")
    out = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    data_dir = str(Path(setup()[0]["paths"]["data_dir"]))
    for line in (out.stdout + out.stderr).replace("\r", "\n").splitlines():
        if line.strip() and "it/s]" not in line and "s/it]" not in line and "PROJ" not in line:
            print(line.replace(data_dir, "<data_dir>").replace(str(REPO), "<repo>"))
    if out.returncode:
        raise RuntimeError(f"command failed with exit code {out.returncode}")


def shown(path, cfg) -> str:
    """A path written relative to the data directory, for printing."""
    return str(path).replace(str(Path(cfg["paths"]["data_dir"])), "<data_dir>")


def scene_inventory(cfg, slug: str, s1_folder: str | None = None) -> pd.DataFrame:
    """Preprocessed scenes of a reservoir, read straight from the archives: date, product, filename, filepath.

    DSWx-S1 scenes are the prepared ones (``dswx_agg``, written by the s1-agg stage) unless
    ``s1_folder="dswx_pad"`` asks for the scenes as preprocessed.
    """
    root = Path(cfg["paths"]["padded_archives_root"])
    s1_dir = s1_folder or cfg["algorithm"].get("s1_scene_dir", "dswx_agg")
    rows = []
    for product, folder in (("hls", "dswx_pad"), ("s1", s1_dir)):
        archive = root / f"opera-dswx-{product}" / f"{slug}.zip"
        if not archive.exists():
            continue
        with zipfile.ZipFile(archive) as z:
            for name in sorted(z.namelist()):
                if f"/{folder}/" in name and name.endswith(".tif"):
                    stem = Path(name).name
                    rows.append({"date": pd.to_datetime(stem.split("_")[0], errors="coerce"), "product": f"dswx-{product}",
                                 "filename": stem, "filepath": f"/vsizip/{archive}/{name}"})
    df = pd.DataFrame(rows).dropna(subset=["date"])
    df = df[(df["date"] >= cfg["algorithm"]["date_start"]) & (df["date"] <= cfg["algorithm"]["date_end"])]
    return df.sort_values(["date", "product", "filename"]).reset_index(drop=True)


def reservoir_inputs(cfg, slug: str) -> dict:
    """What is fixed for a reservoir: JRC occurrence on its grid, the two masks, pixel size and area."""
    from global_opera.core.grid import pixel_area_m2, pixel_size_m
    from global_opera.raster_io import read_raster

    occ, profile = read_raster(Path(cfg["paths"]["jrc_root"]) / slug / "jrc_occurrence_clipped_same_grid.tif")
    with np.load(Path(cfg["paths"]["mask_cache_root"]) / slug / "reservoir_masks.npz") as m:
        area_mask, match_mask = m["area_mask"].astype(bool), m["match_mask"].astype(bool)
    return {"occ": occ, "profile": profile, "area_mask": area_mask, "match_mask": match_mask,
            "pix_m": pixel_size_m(profile), "px_area_m2": pixel_area_m2(profile)}


def scene_table(cfg, slug: str, product: str | None = "dswx-hls") -> pd.DataFrame:
    """The pipeline's scene table of a reservoir (final run), optionally one product."""
    table = pd.read_csv(Path(cfg["paths"]["results_root"]) / slug / "scene_timeseries.csv", low_memory=False)
    table["date"] = pd.to_datetime(table["date"])
    return table[table["product"] == product].reset_index(drop=True) if product else table


def correct_one_scene(cfg, slug: str, date: str) -> dict:
    """Run the correction steps on one DSWx-HLS scene and keep every intermediate result.

    Returns the class maps ``raw``, ``filled`` (after temporal filling) and ``corrected``, the dates used,
    the selected threshold, and ``scores``: the shoreline-matching score for every threshold searched.
    For reservoirs without seasonal ice (snow/ice pixels are treated as unresolved).
    """
    from global_opera.core.masks import apply_occ_zero_as_land, area_km2, cloud_pct, cloud_stats_mask, ice_to_unknown
    from global_opera.core.shoreline import shoreline_match_diagnostics
    from global_opera.raster_io import read_raster
    from global_opera.scene_steps import SceneContext, SceneState, build_steps, initial_hls_record, run_steps
    from global_opera.shoreline_timeseries import AlgorithmSettings

    settings = AlgorithmSettings.from_cfg(cfg)
    inputs = reservoir_inputs(cfg, slug)
    occ, area_mask, match_mask = inputs["occ"], inputs["area_mask"], inputs["match_mask"]
    inventory = scene_inventory(cfg, slug)
    row = inventory[(inventory["product"] == "dswx-hls") & (inventory["date"] == pd.Timestamp(date))].iloc[0]

    raw, _ = read_raster(row["filepath"])
    work = ice_to_unknown(apply_occ_zero_as_land(raw, occ, match_mask, settings), match_mask)
    cloud_mask = cloud_stats_mask(area_mask, occ, settings)
    measure = lambda cls: {"area_km2": area_km2(cls, area_mask, inputs["px_area_m2"], settings.partial_water_weight),  # noqa: E731
                           "ccf_pct": cloud_pct(cls, cloud_mask, settings)}
    out = {"date": row["date"], "raw": work, "raw_stats": measure(work), **inputs}

    ctx = SceneContext(df_all=inventory, occ=occ, occ_prof=inputs["profile"], temporal_cache={}, settings=settings)
    state = SceneState(row=row, cls=work, area_mask=area_mask, match_mask=match_mask, pix_m=inputs["pix_m"],
                       raw_cloud=out["raw_stats"]["ccf_pct"], record=initial_hls_record(row))
    run_steps(build_steps(["temporal.neighbor_fill"]), state, ctx)
    out["filled"], out["filled_stats"] = state.cls, measure(state.cls)
    run_steps(build_steps(["shoreline.chamfer", "fill.jrc_theta"]), state, ctx)
    out["corrected"], out["corrected_stats"] = state.cls, measure(state.cls)
    out["theta"], out["neighbour_dates"] = state.record["theta"], state.record["used_dates"][1:]

    scores = []
    if out["theta"] is not None:
        half, coarse = settings.fine_half, settings.thr_coarse
        theta_coarse = state.record["theta_coarse"]
        searched = sorted(set(coarse) | set(range(max(1, theta_coarse - half), min(99, theta_coarse + half) + 1)))
        for theta in searched:
            parts = shoreline_match_diagnostics(out["filled"], occ, match_mask, inputs["pix_m"], settings, theta,
                                                state.record["shoreline_support_mode_used"], area_mask=area_mask)
            filled = fill_at(out["filled"], occ, theta, match_mask)
            scores.append({"theta": theta, "chamfer_px": parts["chamfer_px"], "perimeter_ratio": parts["perimeter_ratio"],
                           "score": parts["score"] / inputs["pix_m"], "area_km2": measure(filled)["area_km2"]})
    out["scores"] = pd.DataFrame(scores)
    return out


def fill_at(cls: np.ndarray, occ: np.ndarray, theta: int, match_mask: np.ndarray) -> np.ndarray:
    from global_opera.core.jrc_fill import fill_unknown_with_jrc

    return fill_unknown_with_jrc(cls, occ, theta, match_mask)


def shorelines(cls: np.ndarray, occ: np.ndarray, theta: int, match_mask: np.ndarray, cfg) -> tuple[np.ndarray, np.ndarray]:
    """The visible shoreline of a class map and the JRC shoreline at ``theta`` (boolean maps)."""
    from global_opera.core.masks import valid_raster_support_mask
    from global_opera.core.shoreline import candidate_shoreline_from_occ, visible_shoreline
    from global_opera.shoreline_timeseries import AlgorithmSettings

    settings = AlgorithmSettings.from_cfg(cfg)
    support = valid_raster_support_mask(cls)
    return visible_shoreline(cls, support, settings), candidate_shoreline_from_occ(occ, int(theta), support, settings)


def window(mask: np.ndarray, pad: int = 10) -> tuple[slice, slice]:
    """Row and column slices around the True pixels of a mask."""
    rows, cols = np.where(mask)
    return (slice(max(rows.min() - pad, 0), rows.max() + pad + 1), slice(max(cols.min() - pad, 0), cols.max() + pad + 1))


def show_classes(ax, cls: np.ndarray, title: str = "", crop: tuple[slice, slice] | None = None) -> None:
    """Draw a DSWx class map with the tutorial's colours."""
    from matplotlib.colors import to_rgb

    rgb = np.ones(cls.shape + (3,))
    for code, colour in CLASS_COLORS.items():
        rgb[cls == code] = to_rgb(colour)
    ax.imshow(rgb[crop] if crop else rgb, interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def class_legend(ax, codes=(1, 2, 0, 253), **kwargs) -> None:
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(facecolor=CLASS_COLORS[c], edgecolor="0.4", label=CLASS_LABELS[c]) for c in codes],
              fontsize=8, frameon=True, **kwargs)


def class_legend_below(fig, codes=(1, 2, 0, 253)) -> None:
    """The class legend in one row under a figure."""
    from matplotlib.patches import Patch

    fig.legend(handles=[Patch(facecolor=CLASS_COLORS[c], edgecolor="0.4", label=CLASS_LABELS[c]) for c in codes],
               loc="lower center", ncol=len(codes), fontsize=9, frameon=False)


def year_axis(ax) -> None:
    """Year labels with quarterly minor ticks on a date axis."""
    import matplotlib.dates as mdates

    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
