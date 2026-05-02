from __future__ import annotations

from pathlib import Path

from llm_sim.manifest import load_manifest, expand_points, expand_runs


def test_manifest_v2_loads() -> None:
    m = load_manifest(Path(__file__).resolve().parents[1] / "manifests" / "llm_text_example.toml")
    assert m.agent_state_mode == "text"
    assert m.issues.likert_profile in {5, 7, 9}
    assert all(config == 5 for config in m.sweep.configs)
    assert m.ideology_questionnaire.mode in {"post_run", "pre_post", "per_macro_step"}
    assert m.initialization.ideology_spread_profile in {"low", "medium", "high"}
    assert m.calibration.fit_method == "monotone_abs_linear"
    assert len(expand_points(m)) > 0
    assert len(expand_runs(m)) > 0

def test_non_case5_configs_rejected(tmp_path: Path) -> None:
    src = Path(__file__).resolve().parents[1] / "manifests" / "llm_text_example.toml"
    bad = src.read_text().replace("configs = [5]", "configs = [1]")
    mf = tmp_path / "bad.toml"
    mf.write_text(bad)
    try:
        load_manifest(mf)
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "config 5" in str(exc)


def test_invalid_ideology_mode_rejected(tmp_path: Path) -> None:
    src = Path(__file__).resolve().parents[1] / "manifests" / "llm_text_example.toml"
    bad = src.read_text().replace('mode = "post_run"', 'mode = "bad_mode"')
    mf = tmp_path / "bad_mode.toml"
    mf.write_text(bad)
    try:
        load_manifest(mf)
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "ideology_questionnaire.mode" in str(exc)


def test_invalid_initialization_profile_rejected(tmp_path: Path) -> None:
    src = Path(__file__).resolve().parents[1] / "manifests" / "llm_text_example.toml"
    bad = src.read_text().replace('ideology_spread_profile = "medium"', 'ideology_spread_profile = "bad"')
    mf = tmp_path / "bad_init.toml"
    mf.write_text(bad)
    try:
        load_manifest(mf)
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "initialization.ideology_spread_profile" in str(exc)
