"""Fast checks of the per-scene step registry (no data needed)."""

from __future__ import annotations

import pytest

from global_opera.scene_steps import DEFAULT_CORRECT_STEPS, DEFAULT_PREPARE_STEPS, STEP_REGISTRY, build_steps
from global_opera.shoreline_timeseries import AlgorithmSettings


def test_default_steps_are_registered_and_in_order() -> None:
    settings = AlgorithmSettings.from_cfg({})
    assert settings.prepare_steps == list(DEFAULT_PREPARE_STEPS) == ["ice.lowess_budget", "temporal.neighbor_fill"]
    assert settings.correct_steps == list(DEFAULT_CORRECT_STEPS) == ["shoreline.chamfer", "fill.jrc_theta"]
    assert [s.name for s in build_steps(settings.prepare_steps + settings.correct_steps)] == [
        *DEFAULT_PREPARE_STEPS,
        *DEFAULT_CORRECT_STEPS,
    ]


def test_steps_come_from_config() -> None:
    cfg = {"algorithm": {"prepare_steps": ["temporal.neighbor_fill"], "correct_steps": []}}
    settings = AlgorithmSettings.from_cfg(cfg)
    assert [s.name for s in build_steps(settings.prepare_steps)] == ["temporal.neighbor_fill"]
    assert build_steps(settings.correct_steps) == []


def test_unknown_step_name_is_an_error() -> None:
    with pytest.raises(ValueError, match="Unknown scene step"):
        build_steps(["shoreline.chamferr"])
    assert set(STEP_REGISTRY) >= {"ice.lowess_budget", "temporal.neighbor_fill", "shoreline.chamfer", "fill.jrc_theta"}


def test_chamfer_components_add_up_to_the_score() -> None:
    import numpy as np

    from global_opera.core.shoreline import chamfer_components, symmetric_chamfer_score

    vis = np.zeros((20, 20), dtype=bool); vis[5, 2:18] = True
    cand = np.zeros((20, 20), dtype=bool); cand[8, 2:12] = True
    w = np.ones((20, 20), dtype=np.float32)
    settings = AlgorithmSettings(lambda_c2v=1.0, shoreline_perimeter_penalty_weight=5.0)
    parts = chamfer_components(vis, cand, 30.0, w, settings)
    assert parts["score"] == symmetric_chamfer_score(vis, cand, 30.0, w, settings)
    assert parts["score"] == pytest.approx(parts["chamfer_m"] + parts["perimeter_penalty"])
    assert parts["perimeter_ratio"] == pytest.approx(10 / 16)
    assert parts["c2v_m"] == pytest.approx(90.0)  # every candidate pixel is 3 px from the visible line
