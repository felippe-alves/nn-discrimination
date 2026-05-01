from __future__ import annotations

import json
import unittest

from llm_sim.state import build_agent_identities
from llm_sim.text_prompts import (
    TEXT_EMITTER_TEMPLATE,
    TEXT_INITIAL_STANCE_TEMPLATE,
    TEXT_RECEPTOR_TEMPLATE,
    render_text_emitter_prompt,
    render_text_initial_stance_prompt,
    render_text_receptor_prompt,
)
from llm_sim.text_schemas import (
    validate_text_emitter_output,
    validate_text_initial_stance_output,
    validate_text_receptor_output,
)
from llm_sim.text_state import build_text_population


class LLMTextPromptTests(unittest.TestCase):
    def test_text_prompt_entrypoints_are_versioned_and_text_only(self) -> None:
        self.assertEqual(TEXT_INITIAL_STANCE_TEMPLATE.version, "text-v1")
        self.assertEqual(TEXT_EMITTER_TEMPLATE.version, "text-v1")
        self.assertEqual(TEXT_RECEPTOR_TEMPLATE.version, "text-v1")

        population = build_text_population(
            identities=build_agent_identities(num_agents=1, num_agents_A=1, num_discriminators=0),
            issue_ids=["issue-1"],
            memory_window=2,
        )
        agent = population[0]
        prompt = render_text_initial_stance_prompt(
            agent={"agent_id": agent.agent_id, "group": agent.group, "discriminator": agent.discriminator},
            persona=agent.persona.to_dict(),
            issues=[{"issue_id": "issue-1", "prompt": "Abstract issue?"}],
        )

        self.assertIn("template=text_initial_stance_elicitation", prompt)
        self.assertIn("Do not mention real protected classes", prompt)
        self.assertIn("Do not ask for, reveal, infer, or output numeric stance values", prompt)
        self.assertIn("OUTPUT_SCHEMA", prompt)
        self.assertNotIn("stance_value", prompt)
        self.assertNotIn("trust_score", prompt)

    def test_emitter_and_receptor_prompt_state_excludes_numeric_stance_and_trust(self) -> None:
        identities = build_agent_identities(num_agents=2, num_agents_A=1, num_discriminators=1)
        receptor, emitter = build_text_population(identities=identities, issue_ids=["issue-1"], memory_window=2)

        emitter_prompt = render_text_emitter_prompt(
            emitter={
                "agent_id": emitter.agent_id,
                "group": emitter.group,
                "discriminator": emitter.discriminator,
                "persona": emitter.persona.to_dict(),
                "issue_stance": emitter.issue_stances["issue-1"].to_dict(),
            },
            receptor={
                "agent_id": receptor.agent_id,
                "group": receptor.group,
                "discriminator": receptor.discriminator,
                "persona": receptor.persona.to_dict(),
            },
            issue={"issue_id": "issue-1", "prompt": "Abstract issue?"},
            memory_summary="No recent relevant interactions.",
        )
        receptor_prompt = render_text_receptor_prompt(
            receptor={
                "agent_id": receptor.agent_id,
                "group": receptor.group,
                "discriminator": receptor.discriminator,
                "persona": receptor.persona.to_dict(),
                "issue_stance": receptor.issue_stances["issue-1"].to_dict(),
            },
            emitter={
                "agent_id": emitter.agent_id,
                "group": emitter.group,
                "discriminator": emitter.discriminator,
                "persona": emitter.persona.to_dict(),
            },
            issue={"issue_id": "issue-1", "prompt": "Abstract issue?"},
            current_trust_attitude=receptor.trust_out[emitter.agent_id].to_dict(),
            emitter_output={
                "stance_label": "supports",
                "confidence_label": "moderate",
                "position_summary": "Leans toward support.",
                "utterance": "I see this as worth supporting.",
            },
            memory_summary="No recent relevant interactions.",
            policy_guidance={
                "direction": "skeptical",
                "strength": "strong",
                "guidance": "Move trust downward unless the emitter gives a particularly persuasive reason.",
            },
        )

        state_block = emitter_prompt.split("STATE\n", 1)[1].split("\n\nTASK", 1)[0]
        json.loads(state_block)
        self.assertIn('"discrimination_policy_guidance"', receptor_prompt)
        self.assertIn("Move trust downward", receptor_prompt)
        for forbidden in ("stance_value", "updated_stance_value", "current_trust", "trust_score", "bias_value"):
            self.assertNotIn(forbidden, emitter_prompt)
            self.assertNotIn(forbidden, receptor_prompt)

    def test_text_schema_validation_rejects_unsupported_numeric_fields(self) -> None:
        emitter = validate_text_emitter_output(
            {
                "stance_label": "supports",
                "confidence_label": "high",
                "position_summary": "Supports the proposal.",
                "utterance": "This seems supportable.",
            }
        )
        self.assertEqual(emitter["stance_label"], "supports")

        receptor = validate_text_receptor_output(
            {
                "perceived_agreement": "neutral",
                "perceived_credibility": "low",
                "perceived_cooperativeness": "neutral",
                "perceived_in_group_alignment": "out_group",
                "willingness_to_revise": "considering",
                "stance_signal_label": "unchanged",
                "trust_signal_label": "decreased_trust",
                "reasoning_summary": "The utterance added context but not enough to settle the view.",
                "memory_summary": "Considered the claim and stayed uncertain.",
            }
        )
        self.assertEqual(receptor["trust_signal_label"], "decreased_trust")

        with self.assertRaises(ValueError):
            validate_text_emitter_output(
                {
                    "stance_label": "supports",
                    "confidence_label": "high",
                    "position_summary": "Supports the proposal.",
                    "utterance": "This seems supportable.",
                    "stance_value": 0.5,
                }
            )
        with self.assertRaises(ValueError):
            validate_text_receptor_output(
                {
                    "perceived_agreement": "positive",
                    "perceived_credibility": "high",
                    "perceived_cooperativeness": "cooperative",
                    "perceived_in_group_alignment": "in_group",
                    "willingness_to_revise": "open",
                    "stance_signal_label": "toward_emitter",
                    "trust_signal_label": "increased_trust",
                    "reasoning_summary": "The utterance was persuasive.",
                    "memory_summary": "Moved toward support.",
                    "updated_trust_score": 0.5,
                }
            )

    def test_text_initialization_requires_all_expected_issues(self) -> None:
        parsed = validate_text_initial_stance_output(
            {
                "issue_stances": [
                    {
                        "issue_id": "issue-1",
                        "stance_label": "opposes",
                        "position_summary": "Leans against the issue.",
                        "rationale": "The tradeoffs seem unfavorable.",
                        "confidence_label": "moderate",
                    },
                    {
                        "issue_id": "issue-2",
                        "stance_label": "supports",
                        "position_summary": "Leans toward the issue.",
                        "rationale": "The stated benefits seem plausible.",
                        "confidence_label": "low",
                    },
                ]
            },
            expected_issue_ids=("issue-1", "issue-2"),
        )
        self.assertEqual(parsed["issue-1"]["stance_label"], "opposes")

        with self.assertRaises(ValueError):
            validate_text_initial_stance_output(
                {"issue_stances": [{"issue_id": "issue-1", "stance_label": "supports"}]},
                expected_issue_ids=("issue-1", "issue-2"),
            )


if __name__ == "__main__":
    unittest.main()
