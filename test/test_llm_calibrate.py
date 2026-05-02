from __future__ import annotations

import io
import json
from pathlib import Path

from llm_sim.cli import run_command


def test_calibrate_outputs_reports(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "manifests" / "llm_text_example.toml"
    db_path = tmp_path / "v2.sqlite"
    mf = tmp_path / "m.toml"
    text = src.read_text()
    text = text.replace("../output/llm_text_example.sqlite", str(db_path))
    text = text.replace("../data/llm_issues_balanced_v1.json", str((root / "data" / "llm_issues_balanced_v1.json").resolve()))
    text = text.replace("../data/ideology_questionnaire_realistic_v1_60.json", str((root / "data" / "ideology_questionnaire_realistic_v1_60.json").resolve()))
    text = text.replace("../data/llm_fake_names_v1.json", str((root / "data" / "llm_fake_names_v1.json").resolve()))
    text = text.replace("../data/llm_persona_cards_v1.json", str((root / "data" / "llm_persona_cards_v1.json").resolve()))
    mf.write_text(text)

    code = run_command(["run", "--manifest", str(mf)], output=io.StringIO())
    assert code == 0

    out = io.StringIO()
    code = run_command(["calibrate", "--manifest", str(mf)], output=out)
    assert code == 0

    base = db_path.with_suffix("")
    theory_json = base.parent / f"{base.name}_theory_comparison.json"
    theory_csv = base.parent / f"{base.name}_theory_comparison.csv"
    calib_json = base.parent / f"{base.name}_d_calibration.json"
    assert theory_json.exists()
    assert theory_csv.exists()
    assert calib_json.exists()

    payload = json.loads(theory_json.read_text(encoding="utf-8"))
    assert "points" in payload
    mapping = json.loads(calib_json.read_text(encoding="utf-8"))
    assert mapping["fit_method"] == "monotone_abs_linear"
