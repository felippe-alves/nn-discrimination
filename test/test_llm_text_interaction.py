from __future__ import annotations

import unittest
from typing import Any

from llm_sim.state import build_agent_identities
from llm_sim.text_interaction import run_text_interaction, summarize_text_memory
from llm_sim.text_state import TextMemoryEntry, build_text_population


class ScriptedTextProvider:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        seed: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, "schema": schema, "seed": seed, "metadata": metadata})
        if metadata["turn"] == "text_emitter":
            return {
                "stance_label": "supports",
                "confidence_label": "moderate",
                "position_summary": "The issue seems supportable.",
                "utterance": "I think the proposal is worth supporting.",
            }
        return {
            "perceived_agreement": "positive",
            "perceived_credibility": "moderate",
            "perceived_cooperativeness": "cooperative",
            "perceived_in_group_alignment": "out_group",
            "willingness_to_revise": "open",
            "stance_signal_label": "toward_emitter",
            "trust_signal_label": "decreased_trust",
            "reasoning_summary": "The emitter sounded reasonable but group cues still triggered caution.",
            "memory_summary": "Heard a supportive claim and moved toward support while remaining cautious.",
        }


class LLMTextInteractionTests(unittest.TestCase):
    def test_text_interaction_updates_receptor_only(self) -> None:
        identities = build_agent_identities(num_agents=2, num_agents_A=1, num_discriminators=1)
        agents = build_text_population(identities=identities, issue_ids=["issue-1"], memory_window=3)
        receptor = agents[0]
        emitter = agents[1]
        emitter_stance_before = emitter.issue_stances["issue-1"]
        emitter_trust_before = dict(emitter.trust_out)
        emitter_memory_before = list(emitter.memory)

        provider = ScriptedTextProvider()
        result = run_text_interaction(
            agents=agents,
            receptor_id=1,
            emitter_id=2,
            issue_id="issue-1",
            issue_prompt="Abstract issue?",
            config=2,
            d=0.6,
            provider=provider,
            seed=10,
            step=5,
        )

        self.assertIn(receptor.issue_stances["issue-1"].stance_label, {"mixed_or_uncertain", "supports"})
        self.assertEqual(receptor.issue_stances["issue-1"].last_updated_interaction, 5)
        self.assertEqual(receptor.trust_out[2].last_updated_interaction, 5)
        self.assertLess(receptor.latent_trust_out[2], 0.0)
        self.assertGreaterEqual(receptor.latent_issue_stances["issue-1"], 0.0)
        self.assertEqual(receptor.trust_out[2].last_updated_interaction, 5)
        self.assertEqual(len(receptor.memory), 1)
        self.assertEqual(receptor.memory[0].summary, result.receptor_output["memory_summary"])
        self.assertEqual(emitter.issue_stances["issue-1"], emitter_stance_before)
        self.assertEqual(emitter.trust_out, emitter_trust_before)
        self.assertEqual(list(emitter.memory), emitter_memory_before)
        self.assertEqual(result.policy.bias_direction, "skeptical")
        self.assertEqual([call["metadata"]["turn"] for call in provider.calls], ["text_emitter", "text_receptor"])

    def test_text_interaction_prompts_use_textual_policy_descriptor(self) -> None:
        identities = build_agent_identities(num_agents=2, num_agents_A=1, num_discriminators=1)
        agents = build_text_population(identities=identities, issue_ids=["issue-1"], memory_window=3)
        provider = ScriptedTextProvider()

        result = run_text_interaction(
            agents=agents,
            receptor_id=1,
            emitter_id=2,
            issue_id="issue-1",
            issue_prompt="Abstract issue?",
            config=2,
            d=0.6,
            provider=provider,
            seed=10,
            step=5,
        )

        self.assertIn('"discrimination_policy_guidance"', result.receptor_prompt)
        self.assertIn("Move trust downward", result.receptor_prompt)
        self.assertIn('"strength":"strong"', result.receptor_prompt)
        self.assertIn('"latent_traits"', result.receptor_prompt)
        for forbidden in ("stance_value", "updated_stance_value", "trust_score", "updated_trust_score", "bias_value"):
            self.assertNotIn(forbidden, result.emitter_prompt)
            self.assertNotIn(forbidden, result.receptor_prompt)

    def test_text_memory_summary_filters_and_bounds(self) -> None:
        entries = [
            TextMemoryEntry(step=1, receptor_id=1, emitter_id=2, issue_id="issue-1", summary="older"),
            TextMemoryEntry(step=2, receptor_id=1, emitter_id=3, issue_id="issue-1", summary="other emitter"),
            TextMemoryEntry(step=3, receptor_id=1, emitter_id=2, issue_id="issue-1", summary="newest relevant"),
        ]
        summary = summarize_text_memory(entries, receptor_id=1, emitter_id=2, issue_id="issue-1", max_entries=1)
        self.assertIn("newest relevant", summary)
        self.assertNotIn("older", summary)
        self.assertEqual(
            summarize_text_memory(entries, receptor_id=2, emitter_id=1, issue_id="issue-1"),
            "No recent relevant interactions.",
        )


if __name__ == "__main__":
    unittest.main()
