from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path

from llm_sim.cli import run_command


def test_run_and_summary_v2(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "manifests" / "llm_text_example.toml"
    text = src.read_text()
    db_path = tmp_path / "v2.sqlite"
    mf = tmp_path / "m.toml"
    text = text.replace("../output/llm_text_example.sqlite", str(db_path))
    text = text.replace("../data/llm_issues_balanced_v1.json", str((root / "data" / "llm_issues_balanced_v1.json").resolve()))
    text = text.replace("../data/ideology_questionnaire_realistic_v1_60.json", str((root / "data" / "ideology_questionnaire_realistic_v1_60.json").resolve()))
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
    issue_payload = json.loads(
        conn.execute(
            "SELECT payload_json FROM questionnaires WHERE questionnaire_type='ideology_post' LIMIT 1"
        ).fetchone()[0]
    )
    assert "agent_prompts" in issue_payload
    first_prompt = next(iter(issue_payload["agent_prompts"].values()))
    assert "Identity" in first_prompt
    assert "Group & social context" in first_prompt
    assert "Behavioral guardrails" in first_prompt
    trust_payload = json.loads(
        conn.execute(
            "SELECT payload_json FROM questionnaires WHERE questionnaire_type='trust' LIMIT 1"
        ).fetchone()[0]
    )
    first_trust_prompt = next(iter(trust_payload["agent_prompts"].values()))
    assert "target_group" in first_trust_prompt or "with_agent_group" in first_trust_prompt
    compliance_payload = json.loads(
        conn.execute(
            "SELECT payload_json FROM questionnaires WHERE questionnaire_type='discrimination_compliance_v2' LIMIT 1"
        ).fetchone()[0]
    )
    assert compliance_payload["mode"] == "prompt_only_case5"
    assert "compliance_ratio" in compliance_payload
    assert isinstance(compliance_payload["records"], list)
    init_payload = json.loads(
        conn.execute(
            "SELECT payload_json FROM questionnaires WHERE questionnaire_type='initialization_audit' LIMIT 1"
        ).fetchone()[0]
    )
    assert init_payload["ideology_spread_profile"] in {"low", "medium", "high"}
    theory_payload = json.loads(
        conn.execute(
            "SELECT payload_json FROM questionnaires WHERE questionnaire_type='theory_comparison' LIMIT 1"
        ).fetchone()[0]
    )
    assert "comparability_gate" in theory_payload

    out2 = io.StringIO()
    code2 = run_command(["summary", "--manifest", str(mf)], output=out2)
    assert code2 == 0
    s = out2.getvalue()
    assert "r_w_mu" in s
    assert "Ideology questionnaire:" in s


def test_validate_v2(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "manifests" / "llm_text_example.toml"
    mf = tmp_path / "m.toml"
    text = src.read_text()
    text = text.replace("../data/llm_issues_balanced_v1.json", str((root / "data" / "llm_issues_balanced_v1.json").resolve()))
    text = text.replace("../data/ideology_questionnaire_realistic_v1_60.json", str((root / "data" / "ideology_questionnaire_realistic_v1_60.json").resolve()))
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
    text = text.replace("../data/ideology_questionnaire_realistic_v1_60.json", str((root / "data" / "ideology_questionnaire_realistic_v1_60.json").resolve()))
    text = text.replace("../data/llm_fake_names_v1.json", str((root / "data" / "llm_fake_names_v1.json").resolve()))
    text = text.replace("../data/llm_persona_cards_v1.json", str((root / "data" / "llm_persona_cards_v1.json").resolve()))
    mf.write_text(text)
    out = io.StringIO()
    run_command(["run", "--manifest", str(mf)], output=io.StringIO())
    code = run_command(["finalize", "--manifest", str(mf)], output=out)
    assert code == 0
    assert "Experiment id" in out.getvalue()


def test_ideology_modes_persist_expected_payloads(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "manifests" / "llm_text_example.toml"
    base = src.read_text()
    for mode, expected in (("post_run", {"ideology_post"}), ("pre_post", {"ideology_pre", "ideology_post"}), ("per_macro_step", {"ideology_step_1", "ideology_step_2", "ideology_step_3", "ideology_step_4"})):
        db_path = tmp_path / f"{mode}.sqlite"
        mf = tmp_path / f"{mode}.toml"
        text = base.replace("../output/llm_text_example.sqlite", str(db_path))
        text = text.replace("../data/llm_issues_balanced_v1.json", str((root / "data" / "llm_issues_balanced_v1.json").resolve()))
        text = text.replace("../data/ideology_questionnaire_realistic_v1_60.json", str((root / "data" / "ideology_questionnaire_realistic_v1_60.json").resolve()))
        text = text.replace("../data/llm_fake_names_v1.json", str((root / "data" / "llm_fake_names_v1.json").resolve()))
        text = text.replace("../data/llm_persona_cards_v1.json", str((root / "data" / "llm_persona_cards_v1.json").resolve()))
        text = text.replace('mode = "post_run"', f'mode = "{mode}"')
        mf.write_text(text)
        code = run_command(["run", "--manifest", str(mf)], output=io.StringIO())
        assert code == 0
        conn = sqlite3.connect(db_path)
        tags = {row[0] for row in conn.execute("SELECT DISTINCT questionnaire_type FROM questionnaires").fetchall()}
        assert "trust" in tags
        assert expected.issubset(tags)
        assert "discrimination_compliance_v2" in tags
        assert "initialization_audit" in tags
        assert "theory_comparison" in tags
        metric_artifacts = json.loads(
            conn.execute(
                "SELECT payload_json FROM questionnaires WHERE questionnaire_type='metric_artifacts' LIMIT 1"
            ).fetchone()[0]
        )
        if mode == "per_macro_step":
            assert metric_artifacts["scope"] == "ideology_step_4"
        else:
            assert metric_artifacts["scope"] == "ideology_post"
        assert metric_artifacts["computed_by"] == "text_questionnaire_v3_draft_pairwise"
