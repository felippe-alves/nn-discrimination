from __future__ import annotations

from llm_sim.orchestrator import (
    _case5_policy_guidance,
    _discriminator_ids_case5,
    _is_direction_compliant,
    _render_receptor_turn_prompt,
    _stance_direction_agreement,
)


def test_discriminator_assignment_is_symmetric_across_groups() -> None:
    ids = _discriminator_ids_case5(num_agents=10, num_agents_A=5, fd_value=0.4)
    assert ids == {1, 2, 6, 7}


def test_case5_policy_mapping_same_and_out_group() -> None:
    same = _case5_policy_guidance(
        config=5,
        d_value=0.5,
        receptor_group="A",
        emitter_group="A",
        receptor_discriminator=True,
    )
    out = _case5_policy_guidance(
        config=5,
        d_value=0.5,
        receptor_group="A",
        emitter_group="B",
        receptor_discriminator=True,
    )
    neutral = _case5_policy_guidance(
        config=5,
        d_value=0.5,
        receptor_group="A",
        emitter_group="B",
        receptor_discriminator=False,
    )
    assert same["direction"] == "charitable"
    assert out["direction"] == "skeptical"
    assert neutral["direction"] == "neutral"


def test_direction_compliance_logic() -> None:
    assert _is_direction_compliant("skeptical", 3, 2)
    assert not _is_direction_compliant("skeptical", 2, 3)
    assert _is_direction_compliant("charitable", 2, 3)
    assert not _is_direction_compliant("charitable", 3, 2)
    assert _is_direction_compliant("neutral", 2, 2)


def test_receptor_prompt_contains_deterministic_case5_rule() -> None:
    prompt = _render_receptor_turn_prompt(
        receptor_profile={"identity": {"agent_id": 1, "group": "A"}},
        emitter_profile={"identity": {"agent_id": 2, "group": "B"}},
        issue_id="issue_01",
        receptor_stance="mixed",
        emitter_stance="support",
        current_trust="uncertain",
        config=5,
        d_value=0.5,
        receptor_discriminator=True,
        out_group=True,
        policy_guidance={"direction": "skeptical", "strength_label": "moderate", "bias_value": 0.5},
        allowed_stance_labels=("mixed", "support"),
        allowed_trust_labels=("uncertain", "distrust"),
    )
    assert "Experiment config: 5" in prompt
    assert "Deterministic rule:" in prompt
    assert "always active for this interaction" in prompt


def test_stance_direction_agreement_logic() -> None:
    # Charitable: move closer to emitter stance.
    assert _stance_direction_agreement(
        expected_direction="charitable",
        current_stance_index=1,
        updated_stance_index=2,
        emitter_stance_index=2,
    )
    # Skeptical: move away from emitter stance.
    assert _stance_direction_agreement(
        expected_direction="skeptical",
        current_stance_index=2,
        updated_stance_index=0,
        emitter_stance_index=2,
    )
