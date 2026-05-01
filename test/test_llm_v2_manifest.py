from __future__ import annotations

from pathlib import Path

from llm_sim.manifest import load_manifest, expand_points, expand_runs


def test_manifest_v2_loads() -> None:
    m = load_manifest(Path(__file__).resolve().parents[1] / "manifests" / "llm_text_example.toml")
    assert m.agent_state_mode == "text"
    assert m.issues.likert_profile in {5, 7, 9}
    assert len(expand_points(m)) > 0
    assert len(expand_runs(m)) > 0
