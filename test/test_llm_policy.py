from __future__ import annotations

import unittest
from typing import Any

from llm_sim.interaction import run_interaction
from llm_sim.policy import map_discrimination_policy
from llm_sim.state import build_agent_identities, build_population


class ScriptedProvider:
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
        if metadata["turn"] == "emitter":
            return {"stance_label": "agree", "stance_value": 0.5, "utterance": "I lean toward agreement."}
        return {
            "updated_stance_value": 0.76,
            "updated_trust_score": -0.76,
            "reaction_summary": "Accepted part of the statement but lowered trust.",
        }


class LLMPolicyTests(unittest.TestCase):
    def test_policy_mapping_preserves_config_bias_shapes(self) -> None:
        cases = {
            1: {("A", "A"): "charitable", ("A", "B"): "neutral", ("B", "A"): "neutral", ("B", "B"): "neutral"},
            2: {("A", "A"): "charitable", ("A", "B"): "skeptical", ("B", "A"): "neutral", ("B", "B"): "neutral"},
            3: {("A", "A"): "charitable", ("A", "B"): "skeptical", ("B", "A"): "skeptical", ("B", "B"): "neutral"},
            4: {("A", "A"): "charitable", ("A", "B"): "skeptical", ("B", "A"): "neutral", ("B", "B"): "charitable"},
            5: {("A", "A"): "charitable", ("A", "B"): "skeptical", ("B", "A"): "skeptical", ("B", "B"): "charitable"},
        }
        for config, expected in cases.items():
            for (receptor_group, emitter_group), direction in expected.items():
                with self.subTest(config=config, receptor=receptor_group, emitter=emitter_group):
                    policy = map_discrimination_policy(
                        receptor_group=receptor_group,
                        emitter_group=emitter_group,
                        receptor_discriminator=True,
                        config=config,
                        d=0.4,
                    )
                    self.assertEqual(policy.bias_direction, direction)
                    self.assertEqual(policy.bias_strength, 0.4 if direction != "neutral" else 0.0)

    def test_non_discriminators_are_neutral(self) -> None:
        policy = map_discrimination_policy(
            receptor_group="A",
            emitter_group="B",
            receptor_discriminator=False,
            config=5,
            d=1.0,
        )
        self.assertEqual(policy.bias_direction, "neutral")
        self.assertEqual(policy.bias_strength, 0.0)
        self.assertEqual(policy.bias_value, 0.0)

    def test_interaction_updates_receptor_only_and_clamps(self) -> None:
        identities = build_agent_identities(num_agents=2, num_agents_A=1, num_discriminators=1)
        agents = build_population(identities=identities, issue_ids=["i1"], memory_window=3)
        receptor = agents[0]
        emitter = agents[1]
        emitter.issue_stances["i1"] = -0.5
        emitter.trust_out[1] = 1.0
        emitter.trust_out[2] = 0.5
        emitter_memory_before = list(emitter.memory)

        provider = ScriptedProvider()
        result = run_interaction(
            agents=agents,
            receptor_id=1,
            emitter_id=2,
            issue_id="i1",
            issue_prompt="Issue one?",
            config=2,
            d=0.6,
            provider=provider,
            seed=123,
            step=7,
        )

        self.assertEqual(receptor.issue_stances["i1"], 1.0)
        self.assertEqual(receptor.trust_out[2], -1.0)
        self.assertEqual(len(receptor.memory), 1)
        self.assertEqual(emitter.issue_stances["i1"], -0.5)
        self.assertEqual(emitter.trust_out[2], 0.5)
        self.assertEqual(list(emitter.memory), emitter_memory_before)
        self.assertEqual(result.policy.bias_direction, "skeptical")
        self.assertEqual([call["metadata"]["turn"] for call in provider.calls], ["emitter", "receptor"])


if __name__ == "__main__":
    unittest.main()
