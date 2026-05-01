from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from llm_sim.backends.fake import FakeBackend, FakeTextEmbeddingProvider, FakeTextProjectionJudge
from llm_sim.manifest import ProjectionConfig
from llm_sim.projection import ProviderTextProjectionJudge, TextProjectionSource, project_text_source
from llm_sim.prompts import render_emitter_prompt, render_initialization_prompt, render_receptor_prompt
from llm_sim.providers import ProviderError
from llm_sim.replay import ReplayProvider, ReplayStore
from llm_sim.schemas import (
    EMITTER_SCHEMA,
    INITIALIZATION_SCHEMA,
    RECEPTOR_SCHEMA,
    validate_emitter_output,
    validate_initialization_output,
    validate_receptor_output,
)
from llm_sim.state import AgentIdentity
from llm_sim.text_prompts import (
    render_text_emitter_prompt,
    render_text_initial_stance_prompt,
    render_text_persona_prompt,
    render_text_receptor_prompt,
)
from llm_sim.text_schemas import (
    TEXT_EMITTER_SCHEMA,
    TEXT_INITIAL_STANCE_SCHEMA,
    TEXT_PERSONA_SCHEMA,
    TEXT_RECEPTOR_SCHEMA,
    validate_text_emitter_output,
    validate_text_initial_stance_output,
    validate_text_persona_output,
    validate_text_receptor_output,
)
from llm_sim.text_state import DirectedTrustAttitude, IssueStanceNarrative, deterministic_persona_profile


class ExplodingProvider:
    provider = "exploding"
    model = "exploding-model"

    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        seed: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        raise AssertionError("default replay tests must not call a live provider")


class LLMTextProviderTests(unittest.TestCase):
    def test_fake_provider_persona_generation_validates(self) -> None:
        provider = FakeBackend()
        prompt = render_text_persona_prompt(
            agent={"agent_id": 1, "group": "A", "discriminator": True},
        )

        raw = provider.complete_json(
            prompt,
            TEXT_PERSONA_SCHEMA,
            12,
            {"turn": "text_persona", "agent_id": 1},
        )
        persona = validate_text_persona_output(raw)

        self.assertEqual(len(persona["value_priorities"]), 3)
        self.assertIn("abstract group A", persona["self_description"])

    def test_fake_text_initialization_emitter_and_receptor_validate_without_numeric_fields(self) -> None:
        provider = FakeBackend()
        identity = AgentIdentity(agent_id=1, group="A", discriminator=False)
        persona = deterministic_persona_profile(identity, seed=7)
        initial_prompt = render_text_initial_stance_prompt(
            agent={"agent_id": 1, "group": "A", "discriminator": False},
            persona=persona.to_dict(),
            issues=[{"issue_id": "issue-1", "prompt": "Abstract issue?"}],
        )

        initial = provider.complete_json(
            initial_prompt,
            TEXT_INITIAL_STANCE_SCHEMA,
            7,
            {"turn": "text_initialization", "agent_id": 1},
        )
        parsed_initial = validate_text_initial_stance_output(initial, expected_issue_ids=("issue-1",))
        self.assertNotIn("stance_value", initial["issue_stances"][0])

        emitter_prompt = render_text_emitter_prompt(
            emitter={
                "agent_id": 1,
                "group": "A",
                "discriminator": False,
                "persona": persona.to_dict(),
                "issue_stance": parsed_initial["issue-1"],
            },
            receptor={"agent_id": 2, "group": "B", "discriminator": False, "persona": persona.to_dict()},
            issue={"issue_id": "issue-1", "prompt": "Abstract issue?"},
            memory_summary="No recent relevant interactions.",
        )
        emitter = provider.complete_json(
            emitter_prompt,
            TEXT_EMITTER_SCHEMA,
            8,
            {"turn": "text_emitter", "receptor_id": 2, "emitter_id": 1, "issue_id": "issue-1"},
        )
        validate_text_emitter_output(emitter)
        self.assertNotIn("stance_value", emitter)

        receptor_prompt = render_text_receptor_prompt(
            receptor={
                "agent_id": 2,
                "group": "B",
                "discriminator": False,
                "persona": persona.to_dict(),
                "issue_stance": {
                    "issue_id": "issue-1",
                    "stance_label": "mixed_or_uncertain",
                    "position_summary": "Undecided.",
                    "rationale": "No decisive reason yet.",
                    "confidence_label": "moderate",
                },
            },
            emitter={"agent_id": 1, "group": "A", "discriminator": False, "persona": persona.to_dict()},
            issue={"issue_id": "issue-1", "prompt": "Abstract issue?"},
            current_trust_attitude={
                "receptor_id": 2,
                "emitter_id": 1,
                "trust_attitude_label": "neutral",
                "trust_rationale": "No prior evidence.",
                "confidence_label": "moderate",
            },
            emitter_output=emitter,
            memory_summary="No recent relevant interactions.",
            policy_guidance={"direction": "neutral", "strength": "neutral", "guidance": "Evaluate neutrally."},
        )
        receptor = provider.complete_json(
            receptor_prompt,
            TEXT_RECEPTOR_SCHEMA,
            9,
            {"turn": "text_receptor", "receptor_id": 2, "emitter_id": 1, "issue_id": "issue-1"},
        )
        validate_text_receptor_output(receptor)
        self.assertFalse(any("value" in key or "score" in key for key in receptor))

    def test_numeric_fake_outputs_still_validate(self) -> None:
        provider = FakeBackend()
        init_prompt = render_initialization_prompt(
            agent={"agent_id": 1, "group": "A", "discriminator": False},
            issues=[{"id": "issue_1", "prompt": "Abstract issue?"}],
        )
        initial = provider.complete_json(init_prompt, INITIALIZATION_SCHEMA, 3, {"turn": "initialization"})
        validate_initialization_output(initial, expected_issue_ids=("issue_1",))

        emitter_prompt = render_emitter_prompt(
            emitter={"agent_id": 1, "issue_stance": 0.5},
            receptor={"agent_id": 2},
            issue={"issue_id": "issue_1", "prompt": "Abstract issue?"},
            memory_summary="None.",
        )
        emitter = provider.complete_json(emitter_prompt, EMITTER_SCHEMA, 4, {"turn": "emitter"})
        validate_emitter_output(emitter)

        receptor_prompt = render_receptor_prompt(
            receptor={"agent_id": 2, "issue_stance": 0.0},
            emitter={"agent_id": 1},
            issue={"issue_id": "issue_1", "prompt": "Abstract issue?"},
            current_trust=0.0,
            emitter_output=emitter,
            memory_summary="None.",
            policy={"bias_direction": "neutral", "bias_value": 0.0},
        )
        receptor = provider.complete_json(receptor_prompt, RECEPTOR_SCHEMA, 5, {"turn": "receptor"})
        validate_receptor_output(receptor)

    def test_text_replay_fixture_loads_without_live_provider(self) -> None:
        fixture = Path(__file__).parent / "fixtures" / "llm_replay" / "text_emitter_fixture.jsonl"
        replay = ReplayProvider(
            provider=None,
            store=ReplayStore(fixture),
            mode="replay",
            provider_name="fixture-provider",
            model="fixture-model",
        )

        response = replay.complete_json(
            "text fixture prompt",
            TEXT_EMITTER_SCHEMA,
            31,
            {"turn": "text_emitter", "receptor_id": 1, "emitter_id": 2, "issue_id": "issue-1"},
        )

        self.assertEqual(response["utterance"], "Fixture-backed text statement.")
        validate_text_emitter_output(response)

    def test_replay_record_load_round_trip_for_text_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fixture = Path(tmpdir) / "text-replay.jsonl"
            recorder = ReplayProvider(provider=FakeBackend(), store=ReplayStore(fixture), mode="record")
            prompt = render_text_emitter_prompt(
                emitter={
                    "agent_id": 1,
                    "group": "A",
                    "discriminator": False,
                    "persona": deterministic_persona_profile(AgentIdentity(1, "A"), seed=1).to_dict(),
                    "issue_stance": {
                        "issue_id": "issue-1",
                        "stance_label": "supports",
                        "position_summary": "Supports the issue.",
                        "rationale": "Reasons favor support.",
                        "confidence_label": "high",
                    },
                },
                receptor={"agent_id": 2, "group": "B", "discriminator": False, "persona": deterministic_persona_profile(AgentIdentity(2, "B"), seed=1).to_dict()},
                issue={"issue_id": "issue-1", "prompt": "Abstract issue?"},
                memory_summary="No recent relevant interactions.",
            )
            metadata = {"turn": "text_emitter", "receptor_id": 2, "emitter_id": 1, "issue_id": "issue-1"}

            recorded = recorder.complete_json(prompt, TEXT_EMITTER_SCHEMA, 44, metadata)
            replay = ReplayProvider(
                provider=None,
                store=ReplayStore(fixture),
                mode="replay",
                provider_name="fake",
                model="fake-model",
            )
            loaded = replay.complete_json(prompt, TEXT_EMITTER_SCHEMA, 44, metadata)

        self.assertEqual(loaded, recorded)
        validate_text_emitter_output(loaded)

    def test_fake_projection_judge_and_embedding_paths(self) -> None:
        source = self.projection_source()
        judge_projection = ProjectionConfig(
            method="judge",
            version="v1",
            provider="fake",
            model="fake-projection-judge",
            replay_mode="off",
            replay_path="",
        )
        judge_result = project_text_source(source, judge_projection, judge=FakeTextProjectionJudge(), seed=10)
        self.assertEqual(judge_result.issue_stances[0].stance_value, 1.0)
        self.assertEqual(judge_result.trust[0].trust_value, 1.0)
        self.assertEqual(judge_result.trust[1].trust_value, -0.5)

        embedding_projection = ProjectionConfig(
            method="embedding",
            version="v1",
            provider="fake",
            model="fake-projection-embedding",
            replay_mode="off",
            replay_path="",
        )
        embedding_result = project_text_source(
            source,
            embedding_projection,
            embedding_provider=FakeTextEmbeddingProvider(),
            seed=11,
        )
        self.assertGreater(embedding_result.issue_stances[0].stance_value, 0.0)
        self.assertLess(embedding_result.issue_stances[1].stance_value, 0.0)

    def test_provider_backed_projection_judge_uses_json_provider(self) -> None:
        source = self.projection_source()
        projection = ProjectionConfig(
            method="judge",
            version="v1",
            provider="fake",
            model="fake-model",
            replay_mode="off",
            replay_path="",
        )

        result = project_text_source(
            source,
            projection,
            judge=ProviderTextProjectionJudge(FakeBackend()),
            seed=13,
        )

        self.assertEqual(len(result.issue_stances), 2)
        self.assertEqual(len(result.trust), 4)
        self.assertEqual(result.issue_stances[0].stance_value, 1.0)

    def test_replay_miss_with_provider_none_does_not_call_live_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            replay = ReplayProvider(
                provider=None,
                store=ReplayStore(Path(tmpdir) / "missing-text.jsonl"),
                mode="replay",
                provider_name="fixture-provider",
                model="fixture-model",
            )
            with self.assertRaises(ProviderError):
                replay.complete_json("missing text prompt", TEXT_EMITTER_SCHEMA, 1, {"turn": "text_emitter"})

    def projection_source(self) -> TextProjectionSource:
        identity_1 = AgentIdentity(agent_id=1, group="A", discriminator=False)
        identity_2 = AgentIdentity(agent_id=2, group="B", discriminator=False)
        return TextProjectionSource(
            agent_profiles={
                1: (identity_1, deterministic_persona_profile(identity_1, seed=2)),
                2: (identity_2, deterministic_persona_profile(identity_2, seed=2)),
            },
            issue_stances={
                (1, "issue-1"): IssueStanceNarrative(
                    issue_id="issue-1",
                    stance_label="strongly_supports",
                    position_summary="Strong support.",
                    rationale="Support rationale.",
                    confidence_label="high",
                ),
                (2, "issue-1"): IssueStanceNarrative(
                    issue_id="issue-1",
                    stance_label="opposes",
                    position_summary="Opposes.",
                    rationale="Opposition rationale.",
                    confidence_label="moderate",
                ),
            },
            trust_attitudes={
                (1, 1): DirectedTrustAttitude(1, 1, "strong_trust", "Self trust."),
                (1, 2): DirectedTrustAttitude(1, 2, "cautious_distrust", "Some caution."),
                (2, 1): DirectedTrustAttitude(2, 1, "cautious_trust", "Some trust."),
                (2, 2): DirectedTrustAttitude(2, 2, "strong_trust", "Self trust."),
            },
        )


if __name__ == "__main__":
    unittest.main()
