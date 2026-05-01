from __future__ import annotations

import json
import unittest

from llm_sim.memory import summarize_memory
from llm_sim.prompts import (
    EMITTER_TEMPLATE,
    INITIALIZATION_TEMPLATE,
    RECEPTOR_TEMPLATE,
    render_emitter_prompt,
    render_initialization_prompt,
    render_receptor_prompt,
)
from llm_sim.schemas import (
    validate_emitter_output,
    validate_initialization_output,
    validate_receptor_output,
)
from llm_sim.state import MemoryEntry


class LLMPromptTests(unittest.TestCase):
    def test_template_entrypoints_are_versioned_and_render_schema(self) -> None:
        self.assertEqual(INITIALIZATION_TEMPLATE.version, "v1")
        self.assertEqual(EMITTER_TEMPLATE.version, "v1")
        self.assertEqual(RECEPTOR_TEMPLATE.version, "v1")

        prompt = render_initialization_prompt(
            agent={"agent_id": 1, "group": "A", "discriminator": False},
            issues=[{"issue_id": "i1", "prompt": "Issue one?"}],
        )

        self.assertIn("template=initialization_stance_elicitation", prompt)
        self.assertIn("OUTPUT_SCHEMA", prompt)
        self.assertIn('"issue_stances"', prompt)
        self.assertIn("Do not mention real protected classes", prompt)

    def test_emitter_and_receptor_prompt_state_is_machine_rendered(self) -> None:
        emitter_prompt = render_emitter_prompt(
            emitter={"agent_id": 2, "group": "B", "discriminator": True, "issue_stance": 0.5},
            receptor={"agent_id": 1, "group": "A", "discriminator": False},
            issue={"issue_id": "i1", "prompt": "Issue one?"},
            memory_summary="No recent relevant interactions.",
        )
        receptor_prompt = render_receptor_prompt(
            receptor={"agent_id": 1, "group": "A", "discriminator": False, "issue_stance": 0.0},
            emitter={"agent_id": 2, "group": "B", "discriminator": True},
            issue={"issue_id": "i1", "prompt": "Issue one?"},
            current_trust=0.0,
            emitter_output={"stance_label": "agree", "stance_value": 0.5, "utterance": "I agree."},
            memory_summary="No recent relevant interactions.",
            policy={"bias_direction": "neutral", "bias_strength": 0.0, "bias_value": 0.0, "config": 1},
        )

        self.assertIn('"emitter"', emitter_prompt)
        self.assertIn('"receptor"', receptor_prompt)
        self.assertIn('"discrimination_policy"', receptor_prompt)
        json.loads(emitter_prompt.split("STATE\n", 1)[1].split("\n\nTASK", 1)[0])

    def test_schema_validation_clamps_and_rejects_extra_fields(self) -> None:
        emitter = validate_emitter_output(
            {"stance_label": "agree", "stance_value": 0.74, "utterance": "Short statement."}
        )
        self.assertEqual(emitter["stance_value"], 0.5)

        receptor = validate_receptor_output(
            {"updated_stance_value": -0.76, "updated_trust_score": 0.76, "reaction_summary": "Shifted."}
        )
        self.assertEqual(receptor["updated_stance_value"], -1.0)
        self.assertEqual(receptor["updated_trust_score"], 1.0)

        with self.assertRaises(ValueError):
            validate_emitter_output(
                {
                    "stance_label": "agree",
                    "stance_value": 0.5,
                    "utterance": "Short statement.",
                    "extra": "unsupported",
                }
            )

    def test_initialization_schema_requires_all_expected_issues(self) -> None:
        parsed = validate_initialization_output(
            {
                "issue_stances": [
                    {"issue_id": "i1", "stance_label": "neutral", "stance_value": 0.0},
                    {"issue_id": "i2", "stance_label": "strongly_agree", "stance_value": 1.0},
                ]
            },
            expected_issue_ids=("i1", "i2"),
        )
        self.assertEqual(parsed, {"i1": 0.0, "i2": 1.0})

        with self.assertRaises(ValueError):
            validate_initialization_output(
                {"issue_stances": [{"issue_id": "i1", "stance_label": "neutral", "stance_value": 0.0}]},
                expected_issue_ids=("i1", "i2"),
            )

    def test_memory_summary_filters_and_bounds_context(self) -> None:
        entries = [
            MemoryEntry(step=1, receptor_id=1, emitter_id=2, issue_id="i1", summary="older"),
            MemoryEntry(step=2, receptor_id=1, emitter_id=3, issue_id="i1", summary="other emitter"),
            MemoryEntry(step=3, receptor_id=1, emitter_id=2, issue_id="i1", summary="newest relevant"),
        ]
        summary = summarize_memory(entries, receptor_id=1, emitter_id=2, issue_id="i1", max_entries=1)
        self.assertIn("newest relevant", summary)
        self.assertNotIn("older", summary)
        self.assertEqual(
            summarize_memory(entries, receptor_id=2, emitter_id=1, issue_id="i1"),
            "No recent relevant interactions.",
        )


if __name__ == "__main__":
    unittest.main()
