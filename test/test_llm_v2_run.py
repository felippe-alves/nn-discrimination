from __future__ import annotations

import io
import sqlite3
from pathlib import Path

from llm_sim.cli import run_command
from llm_sim.manifest import load_manifest


def test_run_and_summary_v2(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "manifests" / "llm_text_example.toml"
    text = src.read_text()
    db_path = tmp_path / "v2.sqlite"
    mf = tmp_path / "m.toml"
    text = text.replace("../output/llm_text_example.sqlite", str(db_path))
    text = text.replace("../data/llm_issues_balanced_v1.json", str((root / "data" / "llm_issues_balanced_v1.json").resolve()))
    text = text.replace("../data/llm_fake_names_v1.json", str((root / "data" / "llm_fake_names_v1.json").resolve()))
    text = text.replace("../data/llm_persona_cards_v1.json", str((root / "data" / "llm_persona_cards_v1.json").resolve()))
    mf.write_text(text)

    out = io.StringIO()
    code = run_command(["run", "--manifest", str(mf)], output=out)
    assert code == 0
    assert "Completed runs" in out.getvalue()

    conn = sqlite3.connect(db_path)
    q_count = conn.execute("SELECT COUNT(*) FROM questionnaires").fetchone()[0]
    m_count = conn.execute("SELECT COUNT(*) FROM run_metrics WHERE metric_status='completed'").fetchone()[0]
    assert q_count > 0
    assert m_count > 0

    out2 = io.StringIO()
    code2 = run_command(["summary", "--manifest", str(mf)], output=out2)
    assert code2 == 0
    assert "r_w_mu" in out2.getvalue()


def test_validate_v2(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "manifests" / "llm_text_example.toml"
    mf = tmp_path / "m.toml"
    text = src.read_text()
    text = text.replace("../data/llm_issues_balanced_v1.json", str((root / "data" / "llm_issues_balanced_v1.json").resolve()))
    text = text.replace("../data/llm_fake_names_v1.json", str((root / "data" / "llm_fake_names_v1.json").resolve()))
    text = text.replace("../data/llm_persona_cards_v1.json", str((root / "data" / "llm_persona_cards_v1.json").resolve()))
    mf.write_text(text)
    out = io.StringIO()
    code = run_command(["validate", "--manifest", str(mf)], output=out)
    assert code == 0
    assert "Manifest:" in out.getvalue()


def test_finalize_v2(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "manifests" / "llm_text_example.toml"
    mf = tmp_path / "m.toml"
    text = src.read_text()
    text = text.replace("../data/llm_issues_balanced_v1.json", str((root / "data" / "llm_issues_balanced_v1.json").resolve()))
    text = text.replace("../data/llm_fake_names_v1.json", str((root / "data" / "llm_fake_names_v1.json").resolve()))
    text = text.replace("../data/llm_persona_cards_v1.json", str((root / "data" / "llm_persona_cards_v1.json").resolve()))
    mf.write_text(text)
    out = io.StringIO()
    run_command(["run", "--manifest", str(mf)], output=io.StringIO())
    code = run_command(["finalize", "--manifest", str(mf)], output=out)
    assert code == 0
    assert "Experiment id" in out.getvalue()
