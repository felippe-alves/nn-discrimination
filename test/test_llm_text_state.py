from __future__ import annotations

import unittest

from llm_sim.state import build_agent_identities, build_population
from llm_sim.text_state import (
    CONFIDENCE_LABELS,
    STANCE_LABELS,
    TRUST_ATTITUDE_LABELS,
    DirectedTrustAttitude,
    IssueStanceNarrative,
    PersonaProfile,
    TextMemoryEntry,
    build_text_population,
    controlled_initial_stance,
    deterministic_persona_profile,
    initial_text_trust,
)


class LLMTextStateTests(unittest.TestCase):
    def test_persona_validation(self) -> None:
        profile = PersonaProfile(
            value_priorities=("fairness", "evidence"),
            communication_style="concise",
            certainty_tendency="balanced",
            openness_to_disagreement="open",
            self_description="An abstract test persona.",
        )
        self.assertEqual(profile.to_dict()["communication_style"], "concise")

        with self.assertRaises(ValueError):
            PersonaProfile(
                value_priorities=(),
                communication_style="concise",
                certainty_tendency="balanced",
                openness_to_disagreement="open",
                self_description="An abstract test persona.",
            )
        with self.assertRaises(ValueError):
            PersonaProfile(
                value_priorities=("fairness",),
                communication_style="verbose",
                certainty_tendency="balanced",
                openness_to_disagreement="open",
                self_description="An abstract test persona.",
            )

    def test_stance_and_trust_label_validation(self) -> None:
        stance = IssueStanceNarrative(
            issue_id="issue-1",
            stance_label="supports",
            position_summary="Supports the proposal in broad terms.",
            rationale="The stated tradeoffs seem acceptable.",
            confidence_label="high",
        )
        self.assertEqual(stance.stance_label, "supports")
        self.assertIn("mixed_or_uncertain", STANCE_LABELS)
        self.assertIn("neutral", TRUST_ATTITUDE_LABELS)
        self.assertIn("moderate", CONFIDENCE_LABELS)

        with self.assertRaises(ValueError):
            IssueStanceNarrative(
                issue_id="issue-1",
                stance_label="0.5",
                position_summary="A numeric-looking label is invalid.",
                rationale="Text mode must not expose numeric stance values.",
            )
        with self.assertRaises(ValueError):
            DirectedTrustAttitude(
                receptor_id=1,
                emitter_id=2,
                trust_attitude_label="1.0",
                trust_rationale="Numeric-looking trust labels are invalid.",
            )

    def test_deterministic_persona_generation(self) -> None:
        identity = build_agent_identities(num_agents=2, num_agents_A=1, num_discriminators=1)[0]
        first = deterministic_persona_profile(identity, seed=99)
        second = deterministic_persona_profile(identity, seed=99)
        different_seed = deterministic_persona_profile(identity, seed=100)
        self.assertEqual(first, second)
        self.assertNotEqual(first, different_seed)
        self.assertNotIn("stance", first.to_dict())
        self.assertNotIn("trust", first.to_dict())

    def test_population_construction_from_identities_and_issues(self) -> None:
        identities = build_agent_identities(num_agents=3, num_agents_A=2, num_discriminators=1)
        population = build_text_population(
            identities=identities,
            issue_ids=["issue-1", "issue-2"],
            memory_window=2,
            persona_seed=7,
        )
        self.assertEqual([agent.agent_id for agent in population], [1, 2, 3])
        self.assertEqual(population[0].group, "A")
        self.assertTrue(population[0].discriminator)
        self.assertEqual(population[0].issue_stances["issue-1"].stance_label, "mixed_or_uncertain")
        self.assertEqual(population[0].trust_out[1].trust_attitude_label, "cautious_trust")
        self.assertEqual(population[0].trust_out[2].trust_attitude_label, "neutral")
        self.assertEqual(population[1].trust_out[3].receptor_id, 2)

    def test_initial_text_trust_is_textual(self) -> None:
        trust = initial_text_trust([1, 2], 1)
        self.assertEqual(set(trust), {1, 2})
        self.assertEqual(trust[1].trust_attitude_label, "cautious_trust")
        self.assertEqual(trust[2].trust_attitude_label, "neutral")
        self.assertIsInstance(trust[2].trust_rationale, str)

    def test_controlled_initial_stance_is_diverse_and_reproducible(self) -> None:
        identities = build_agent_identities(num_agents=4, num_agents_A=2, num_discriminators=2)
        first = [
            controlled_initial_stance(identity, "issue-1", seed=123).stance_label
            for identity in identities
        ]
        second = [
            controlled_initial_stance(identity, "issue-1", seed=123).stance_label
            for identity in identities
        ]
        self.assertEqual(first, second)
        self.assertGreater(len(set(first)), 1)

    def test_bounded_memory_and_serialization(self) -> None:
        population = build_text_population(
            identities=build_agent_identities(num_agents=2, num_agents_A=1, num_discriminators=0),
            issue_ids=["issue-1"],
            memory_window=2,
        )
        agent = population[0]
        agent.remember(TextMemoryEntry(step=1, receptor_id=1, emitter_id=2, issue_id="issue-1", summary="First."))
        agent.remember(TextMemoryEntry(step=2, receptor_id=1, emitter_id=2, issue_id="issue-1", summary="Second."))
        agent.remember(TextMemoryEntry(step=3, receptor_id=1, emitter_id=2, issue_id="issue-1", summary="Third."))

        self.assertEqual([entry.step for entry in agent.memory], [2, 3])
        payload = agent.to_dict()
        self.assertEqual(payload["identity"]["agent_id"], 1)
        self.assertEqual(len(payload["memory"]), 2)
        self.assertEqual(payload["issue_stances"]["issue-1"]["stance_label"], "mixed_or_uncertain")

    def test_numeric_state_still_works_unchanged(self) -> None:
        identities = build_agent_identities(num_agents=2, num_agents_A=1, num_discriminators=0)
        population = build_population(identities=identities, issue_ids=["issue-1"], memory_window=1)
        self.assertEqual(population[0].issue_stances["issue-1"], 0.0)
        self.assertEqual(population[0].trust_out[1], 1.0)
        self.assertEqual(population[0].trust_out[2], 0.0)


if __name__ == "__main__":
    unittest.main()
