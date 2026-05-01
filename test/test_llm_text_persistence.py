from __future__ import annotations

import sqlite3
import tempfile
import textwrap
import unittest
from dataclasses import replace
from pathlib import Path

from llm_sim.db import (
    LLMSimDatabase,
    assert_text_modes_compatible,
    get_text_run_progress,
    initialize_manifest_runs,
    interaction_schedule_for_run,
    load_final_text_issue_stances,
    load_final_text_trust,
    load_text_agent_profiles,
    load_text_interaction_transcripts,
    record_text_interaction_boundary,
    store_final_text_issue_stances,
    store_final_text_trust,
    store_text_agent_personas,
    store_text_issue_stance_history,
    store_text_projection_source,
    store_text_trust_history,
)
from llm_sim.manifest import expand_runs, load_manifest
from llm_sim.state import build_agent_identities
from llm_sim.text_state import (
    DirectedTrustAttitude,
    IssueStanceNarrative,
    build_text_population,
)


class LLMTextPersistenceTests(unittest.TestCase):
    def write_manifest(self, directory: Path) -> Path:
        path = directory / "llm-text-persistence.toml"
        sqlite_path = directory / "llm-text-persistence.sqlite"
        bank_path = Path(__file__).resolve().parents[1] / "data" / "llm_issues_v1.json"
        path.write_text(
            textwrap.dedent(
                f"""
                agent_state_mode = "text"

                [experiment]
                name = "llm-text-persistence"
                description = "Text persistence test manifest."
                sqlite_path = "{sqlite_path}"
                notes = ""

                [population]
                num_agents = 3
                num_agents_A = 1
                interaction_steps = 2
                memory_window = 3

                [sweep]
                configs = [1]
                num_issues = 2

                [sweep.intensity_discrimination]
                start = 0.0
                stop = 0.0
                count = 1

                [sweep.f_d]
                start = 0.0
                stop = 0.0
                count = 1

                [llm]
                provider = "fake"
                model = "fake-model"
                temperature = 0.0
                max_tokens = 128
                response_format_version = "v1"
                retry_policy = {{ attempts = 1, backoff_seconds = 0 }}

                [issues]
                bank_path = "{bank_path}"
                bank_version = "v1"

                [issues.stance_scale]
                strongly_disagree = -1.0
                disagree = -0.5
                neutral = 0.0
                agree = 0.5
                strongly_agree = 1.0

                [runtime]
                repetitions = 1
                base_seed = 11
                parallelism = 1
                chunk_size = 1
                replay_mode = "off"
                fatal_threshold = 0

                [text_persona]
                provider = "fake"
                model = "fake-persona-v1"
                profile_version = "v1"
                generation_mode = "fake"
                replay_path = ""

                [projection]
                method = "rubric"
                version = "v1"
                provider = "fake"
                model = "fake-projection-v1"
                replay_mode = "off"
                replay_path = ""
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )
        return path

    def test_text_table_creation_is_additive(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest = load_manifest(self.write_manifest(Path(raw_dir)))
            db = LLMSimDatabase(manifest.experiment.sqlite_path)
            initialize_manifest_runs(db, manifest, status="running")

            with sqlite3.connect(db.path) as conn:
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE 'llm_text_%'"
                    )
                }
                numeric_final_count = conn.execute(
                    "SELECT COUNT(*) FROM llm_issue_stances_final"
                ).fetchone()[0]

        self.assertEqual(
            tables,
            {
                "llm_text_agent_personas",
                "llm_text_persona_cache",
                "llm_text_issue_stance_history",
                "llm_text_issue_stances_final",
                "llm_text_latent_agent_traits",
                "llm_text_latent_issue_history",
                "llm_text_latent_issue_final",
                "llm_text_latent_trust_history",
                "llm_text_latent_trust_final",
                "llm_text_metric_diagnostics",
                "llm_text_trust_history",
                "llm_text_trust_final",
                "llm_text_interactions",
                "llm_text_run_checkpoints",
                "llm_text_projection_sources",
                "llm_text_projection_metrics",
                "llm_text_projection_cache",
            },
        )
        self.assertEqual(numeric_final_count, 0)

    def test_text_source_persistence_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest = load_manifest(self.write_manifest(Path(raw_dir)))
            db = LLMSimDatabase(manifest.experiment.sqlite_path)
            experiment_id = initialize_manifest_runs(db, manifest, status="running")
            run = expand_runs(manifest)[0]
            run_id = next(iter(_run_ids(db, experiment_id)))
            schedule = interaction_schedule_for_run(manifest, run)
            identities = build_agent_identities(num_agents=3, num_agents_A=1, num_discriminators=0)
            agents = build_text_population(
                identities=identities,
                issue_ids=["issue_1", "issue_2"],
                memory_window=3,
                persona_seed=run.seed,
            )
            stance = IssueStanceNarrative(
                issue_id="issue_1",
                stance_label="supports",
                position_summary="Supports the issue after a text exchange.",
                rationale="The emitter supplied a coherent qualitative reason.",
                confidence_label="high",
                last_updated_interaction=1,
            )
            trust = DirectedTrustAttitude(
                receptor_id=1,
                emitter_id=2,
                trust_attitude_label="cautious_trust",
                trust_rationale="The emitter was clear and consistent.",
                confidence_label="moderate",
                last_updated_interaction=1,
            )

            store_text_agent_personas(
                db,
                run_id,
                agents,
                provider=manifest.text_persona.provider,
                model=manifest.text_persona.model,
                profile_version=manifest.text_persona.profile_version,
                generation_mode=manifest.text_persona.generation_mode,
                replay_path=manifest.text_persona.replay_path,
            )
            store_text_issue_stance_history(db, run_id, [(1, 1, stance, "interaction")])
            store_final_text_issue_stances(db, run_id, [(1, stance)])
            store_text_trust_history(db, run_id, [(1, trust, "interaction")])
            store_final_text_trust(db, run_id, [trust])
            record_text_interaction_boundary(
                db,
                run_id,
                1,
                schedule[0],
                payload={
                    "emitter_stance_label": "supports",
                    "emitter_confidence_label": "moderate",
                    "emitter_position_summary": "A qualitative emitted stance.",
                    "emitter_utterance": "I support this in broad terms.",
                    "receptor_stance_label_before": "mixed_or_uncertain",
                    "receptor_stance_label_after": "supports",
                    "trust_attitude_before": "neutral",
                    "trust_attitude_after": "cautious_trust",
                    "memory_summary": "The receptor found the utterance useful.",
                    "provider": manifest.llm.provider,
                    "model": manifest.llm.model,
                    "response_format_version": manifest.llm.response_format_version,
                    "replay_mode": manifest.runtime.replay_mode,
                    "raw_response": {"receptor": {"stance_label": "supports"}},
                },
            )
            store_text_projection_source(
                db,
                run_id,
                projection_method=manifest.projection.method,
                projection_version=manifest.projection.version,
                provider=manifest.projection.provider,
                model=manifest.projection.model,
                replay_mode=manifest.projection.replay_mode,
                replay_path=manifest.projection.replay_path,
                source_state_hash="abc123",
            )

            profiles = load_text_agent_profiles(db, run_id)
            stances = load_final_text_issue_stances(db, run_id)
            trust_rows = load_final_text_trust(db, run_id)
            transcripts = load_text_interaction_transcripts(db, run_id)

        self.assertEqual(profiles[1][0].group, "A")
        self.assertEqual(profiles[1][1].communication_style, agents[0].persona.communication_style)
        self.assertEqual(stances[(1, "issue_1")].stance_label, "supports")
        self.assertEqual(trust_rows[(1, 2)].trust_attitude_label, "cautious_trust")
        self.assertEqual(transcripts[0]["interaction_index"], 1)
        self.assertEqual(transcripts[0]["raw_response"]["receptor"]["stance_label"], "supports")

    def test_text_resume_uses_next_missing_interaction_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest = load_manifest(self.write_manifest(Path(raw_dir)))
            db = LLMSimDatabase(manifest.experiment.sqlite_path)
            experiment_id = initialize_manifest_runs(db, manifest, status="running")
            run = expand_runs(manifest)[0]
            run_id = next(iter(_run_ids(db, experiment_id)))
            schedule = interaction_schedule_for_run(manifest, run)

            record_text_interaction_boundary(db, run_id, 1, schedule[0])
            record_text_interaction_boundary(db, run_id, 3, schedule[2])
            progress = get_text_run_progress(db, run_id)

        self.assertEqual(progress.persisted_interactions, 2)
        self.assertEqual(progress.expected_interactions, 12)
        self.assertEqual(progress.next_interaction_index, 2)

    def test_text_mode_compatibility_rejects_changed_persona_settings(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest = load_manifest(self.write_manifest(Path(raw_dir)))
            db = LLMSimDatabase(manifest.experiment.sqlite_path)
            experiment_id = initialize_manifest_runs(db, manifest, status="running")
            run = expand_runs(manifest)[0]
            run_id = next(iter(_run_ids(db, experiment_id)))
            agents = build_text_population(
                identities=build_agent_identities(num_agents=3, num_agents_A=1, num_discriminators=0),
                issue_ids=["issue_1", "issue_2"],
                memory_window=3,
                persona_seed=run.seed,
            )
            store_text_agent_personas(
                db,
                run_id,
                agents,
                provider=manifest.text_persona.provider,
                model=manifest.text_persona.model,
                profile_version=manifest.text_persona.profile_version,
                generation_mode=manifest.text_persona.generation_mode,
                replay_path=manifest.text_persona.replay_path,
            )
            changed = replace(
                manifest,
                text_persona=replace(manifest.text_persona, model="other-persona-model"),
            )

            with self.assertRaises(ValueError):
                assert_text_modes_compatible(db, experiment_id, changed)


def _run_ids(db: LLMSimDatabase, experiment_id: int) -> list[int]:
    with db.connect() as conn:
        return [
            int(row["id"])
            for row in conn.execute(
                "SELECT id FROM llm_runs WHERE experiment_id = ? ORDER BY id",
                (experiment_id,),
            )
        ]


if __name__ == "__main__":
    unittest.main()
