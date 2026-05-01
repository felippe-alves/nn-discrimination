from __future__ import annotations

from pathlib import Path

from llm_sim.manifest import load_manifest, expand_points, expand_runs


def test_manifest_v2_loads() -> None:
    m = load_manifest(Path(__file__).resolve().parents[1] / "manifests" / "llm_text_example.toml")
    assert m.agent_state_mode == "text"
    assert m.issues.likert_profile in {5, 7, 9}
    assert m.discrimination.group_salience_label
    assert m.ideology_questionnaire.mode in {"post_run", "pre_post", "per_macro_step"}
    assert len(expand_points(m)) > 0
    assert len(expand_runs(m)) > 0

def test_invalid_group_salience_label_rejected(tmp_path: Path) -> None:
    src = Path(__file__).resolve().parents[1] / "manifests" / "llm_text_example.toml"
    bad = src.read_text().replace('group_salience_label = "moderate"', 'group_salience_label = "not_a_likert_label"')
    mf = tmp_path / "bad.toml"
    mf.write_text(bad)
    try:
        load_manifest(mf)
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "group_salience_label" in str(exc)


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
