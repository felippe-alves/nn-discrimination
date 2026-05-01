from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

from llm_sim.env import load_dotenv
from llm_sim.providers import ProviderError, validate_json_object
from llm_sim.providers.openai_compat import OpenAICompatibleProvider
from llm_sim.providers.openai_compat import _extract_chat_json
from llm_sim.replay import ReplayProvider, ReplayStore
from llm_sim.schemas import EMITTER_SCHEMA


class ScriptedProvider:
    provider = "scripted"
    model = "scripted-model"

    def __init__(self) -> None:
        self.calls = 0

    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        seed: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        self.calls += 1
        return {"stance_label": "neutral", "stance_value": 0.0, "utterance": "Recorded response."}


class LLMProviderTests(unittest.TestCase):
    def test_schema_subset_validation_rejects_provider_wrappers(self) -> None:
        valid = validate_json_object(
            {"stance_label": "agree", "stance_value": 0.5, "utterance": "Plain dict."},
            EMITTER_SCHEMA,
        )
        self.assertEqual(valid["stance_value"], 0.5)

        with self.assertRaises(ProviderError):
            validate_json_object(
                {
                    "stance_label": "agree",
                    "stance_value": 0.5,
                    "utterance": "Plain dict.",
                    "provider_wrapper": {"id": "not allowed"},
                },
                EMITTER_SCHEMA,
            )

    def test_replay_fixture_loads_without_live_provider(self) -> None:
        fixture = Path(__file__).parent / "fixtures" / "llm_replay" / "emitter_fixture.jsonl"
        replay = ReplayProvider(
            provider=None,
            store=ReplayStore(fixture),
            mode="replay",
            provider_name="fixture-provider",
            model="fixture-model",
        )

        response = replay.complete_json(
            "fixture prompt",
            EMITTER_SCHEMA,
            11,
            {"turn": "emitter", "receptor_id": 1, "emitter_id": 2, "issue_id": "i1"},
        )

        self.assertEqual(
            response,
            {"stance_label": "agree", "stance_value": 0.5, "utterance": "Fixture-backed statement."},
        )

    def test_recorded_fixture_round_trips_to_replay_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fixture = Path(tmpdir) / "replay.jsonl"
            scripted = ScriptedProvider()
            recorder = ReplayProvider(provider=scripted, store=ReplayStore(fixture), mode="record")
            metadata = {"turn": "emitter", "receptor_id": 1, "emitter_id": 2, "issue_id": "i2"}

            recorded = recorder.complete_json("roundtrip prompt", EMITTER_SCHEMA, 22, metadata)
            self.assertEqual(scripted.calls, 1)
            self.assertTrue(fixture.exists())

            replay = ReplayProvider(
                provider=None,
                store=ReplayStore(fixture),
                mode="replay",
                provider_name="scripted",
                model="scripted-model",
            )
            loaded = replay.complete_json("roundtrip prompt", EMITTER_SCHEMA, 22, metadata)

        self.assertEqual(loaded, recorded)

    def test_replay_miss_does_not_call_live_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            replay = ReplayProvider(
                provider=None,
                store=ReplayStore(Path(tmpdir) / "missing.jsonl"),
                mode="replay",
                provider_name="fixture-provider",
                model="fixture-model",
            )
            with self.assertRaises(ProviderError):
                replay.complete_json("missing prompt", EMITTER_SCHEMA, 1, {"turn": "emitter"})

    def test_openai_compatible_extractor_returns_plain_json(self) -> None:
        envelope = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "stance_label": "disagree",
                                "stance_value": -0.5,
                                "utterance": "Parsed from provider envelope.",
                            }
                        )
                    }
                }
            ]
        }

        self.assertEqual(_extract_chat_json(json.dumps(envelope))["stance_value"], -0.5)

    def test_openai_compatible_extractor_recovers_fenced_json(self) -> None:
        envelope = {
            "choices": [
                {
                    "message": {
                        "content": '```json\n{"stance_label":"neutral","stance_value":0.0,"utterance":"ok"}\n```'
                    }
                }
            ]
        }

        self.assertEqual(_extract_chat_json(json.dumps(envelope))["stance_label"], "neutral")

    def test_openai_compatible_extractor_recovers_json_with_extra_text(self) -> None:
        envelope = {
            "choices": [
                {
                    "message": {
                        "content": 'Here is the JSON:\n{"stance_label":"agree","stance_value":0.5,"utterance":"ok"}'
                    }
                }
            ]
        }

        self.assertEqual(_extract_chat_json(json.dumps(envelope))["stance_value"], 0.5)

    def test_dotenv_loader_sets_openai_compatible_provider_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dotenv = Path(tmpdir) / ".env"
            dotenv.write_text(
                'OPENAI_API_KEY="file-key"\nOPENAI_BASE_URL="https://example.test/v1"\n',
                encoding="utf-8",
            )
            old_key = os.environ.pop("OPENAI_API_KEY", None)
            old_base = os.environ.pop("OPENAI_BASE_URL", None)
            try:
                load_dotenv(dotenv)
                provider = OpenAICompatibleProvider(model="example-model")
            finally:
                os.environ.pop("OPENAI_API_KEY", None)
                os.environ.pop("OPENAI_BASE_URL", None)
                if old_key is not None:
                    os.environ["OPENAI_API_KEY"] = old_key
                if old_base is not None:
                    os.environ["OPENAI_BASE_URL"] = old_base

        self.assertEqual(provider.api_key, "file-key")
        self.assertEqual(provider.base_url, "https://example.test/v1")


if __name__ == "__main__":
    unittest.main()
