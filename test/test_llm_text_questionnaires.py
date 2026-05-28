from __future__ import annotations

import json
import unittest

from llm_sim.likert import get_likert_profile, ordinal_to_unit_interval
from llm_sim.text_prompts import (
    render_agent_prompt_template,
    render_issue_questionnaire_prompt,
    render_trust_questionnaire_prompt,
)
from llm_sim.text_questionnaires import (
    aggregate_issue_scores,
    aggregate_trust_scores,
    issue_questionnaire_schema,
    trust_questionnaire_schema,
)


class TextQuestionnaireTests(unittest.TestCase):
    def test_likert_profiles(self) -> None:
        self.assertEqual(get_likert_profile(7).width, 7)
        self.assertEqual(len(get_likert_profile(5).stance_levels), 5)
        self.assertEqual(ordinal_to_unit_interval(1, 7), -1.0)
        self.assertEqual(ordinal_to_unit_interval(7, 7), 1.0)

    def test_questionnaire_schemas(self) -> None:
        issue = issue_questionnaire_schema(7)
        trust = trust_questionnaire_schema(7)
        self.assertIn("responses", issue["properties"])
        self.assertIn("responses", trust["properties"])

    def test_questionnaire_prompt_render(self) -> None:
        issue_prompt = render_issue_questionnaire_prompt(state={"agent_id": 1, "issues": ["i1"]}, likert_width=7)
        trust_prompt = render_trust_questionnaire_prompt(state={"agent_id": 1, "targets": [2]}, likert_width=7)
        self.assertIn("OUTPUT_SCHEMA", issue_prompt)
        self.assertIn("OUTPUT_SCHEMA", trust_prompt)
        self.assertIn("text_issue_questionnaire", issue_prompt)
        self.assertIn("text_trust_questionnaire", trust_prompt)

    def test_aggregates(self) -> None:
        issue = aggregate_issue_scores([
            {"stance_label": "strongly_support"},
            {"stance_label": "mixed"},
        ], 7)
        trust = aggregate_trust_scores([
            {"trust_label": "strongly_trust"},
            {"trust_label": "uncertain"},
        ], 7)
        self.assertGreater(issue["issue_mean"], 0)
        self.assertGreater(trust["trust_mean"], 0)

    def test_agent_prompt_template_sections(self) -> None:
        prompt = render_agent_prompt_template(
            agent_profile={
                "identity": {"agent_id": 1, "name": "Lina Voss", "group": "A"},
                "social_context": {"community": "abstract_local_forum", "role": "participant"},
                "persona": {"persona_id": "p001"},
                "issue_stances": [{"issue_id": "i1", "stance_label": "mixed"}],
                "trust_map": [{"target_agent_id": 2, "trust_label": "uncertain"}],
                "interaction_history": [{"with_agent_id": 2, "summary": "Discussed i1"}],
            },
            task="Complete issue self-ratings",
            output_schema={"type": "object"},
        )
        for section in (
            "Identity",
            "Group & social context",
            "Persona",
            "Current issue stances",
            "Current trust map subset",
            "Interaction history",
            "Task",
            "Output schema",
            "Behavioral guardrails",
        ):
            self.assertIn(section, prompt)


if __name__ == "__main__":
    unittest.main()
