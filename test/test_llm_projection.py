from __future__ import annotations

import sqlite3
import tempfile
import textwrap
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any

from llm_sim.db import (
    LLMSimDatabase,
    initialize_manifest_runs,
    store_final_text_issue_stances,
    store_final_text_trust,
    store_text_agent_personas,
)
from llm_sim.julia_bridge import compute_llm_metrics
from llm_sim.manifest import expand_runs, load_manifest
from llm_sim.projection import (
    TextProjectionSource,
    project_text_run,
)
from llm_sim.state import build_agent_identities
from llm_sim.text_state import (
    DirectedTrustAttitude,
    IssueStanceNarrative,
    build_text_population,
)


class FakeJudgeProjection:
    def __init__(self) -> None:
        self.metadata: dict[str, Any] | None = None

    def project_text_state(
        self,
        source: TextProjectionSource,
        *,
        seed: int,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        self.metadata = metadata
        return {
            "issue_stances": [
                {
                    "agent_id": agent_id,
                    "issue_id": stance.issue_id,
                    "stance_value": 0.75 if "supports" in stance.stance_label else -0.25,
                    "stance_label": f"judge:{stance.stance_label}",
                }
                for (agent_id, _issue_id), stance in sorted(source.issue_stances.items())
            ],
            "trust": [
                {
                    "receptor_id": trust.receptor_id,
                    "emitter_id": trust.emitter_id,
                    "trust_value": 0.6 if trust.trust_attitude_label == "cautious_trust" else -0.4,
                }
                for (_receptor_id, _emitter_id), trust in sorted(source.trust_attitudes.items())
            ],
        }


class FakeEmbeddingProvider:
    def __init__(self) -> None:
        self.metadata: dict[str, Any] | None = None

    def embed_texts(
        self,
        texts: list[str],
        *,
        seed: int,
        metadata: dict[str, Any],
    ) -> list[list[float]]:
        self.metadata = metadata
        vectors = []
        for text in texts:
            lower = text.lower()
            if (
                "strongly opposes" in lower
                or "strongly_opposes" in lower
                or "opposes" in lower
                or "distrust" in lower
            ):
                vectors.append([1.0, 0.0])
            elif "strongly supports" in lower or "supports" in lower or "trust" in lower:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([1.0, 1.0])
        return vectors


class LLMProjectionTests(unittest.TestCase):
    def write_manifest(self, directory: Path) -> Path:
        path = directory / "llm-projection.toml"
        sqlite_path = directory / "llm-projection.sqlite"
        bank_path = Path(__file__).resolve().parents[1] / "data" / "llm_issues_v1.json"
        path.write_text(
            textwrap.dedent(
                f"""
                agent_state_mode = "text"

                [experiment]
                name = "llm-projection"
                description = "Projection test manifest."
                sqlite_path = "{sqlite_path}"
                notes = ""

                [population]
                num_agents = 3
                num_agents_A = 2
                interaction_steps = 1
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

    def test_rubric_projection_maps_labels_and_persists_projection_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest, db, run_id = self.prepare_text_source(Path(raw_dir))

            result = project_text_run(db, run_id, manifest.projection)

            with sqlite3.connect(db.path) as conn:
                metric_row = conn.execute(
                    """
                    SELECT projection_role, r_w_mu, r_mu_c, r_c_w
                    FROM llm_text_projection_metrics
                    WHERE run_id = ?
                    ORDER BY projection_role
                    """,
                    (run_id,),
                ).fetchall()

        self.assertEqual(result.method, "rubric")
        self.assertEqual(result.issue_stances[0].stance_value, 1.0)
        self.assertEqual(result.issue_stances[1].stance_value, 0.5)
        self.assertEqual(metric_row[0][0], "primary")

    def test_judge_projection_accepts_fake_provider_contract(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest, db, run_id = self.prepare_text_source(Path(raw_dir))
            projection = replace(manifest.projection, method="judge", provider="fake-judge")
            judge = FakeJudgeProjection()

            result = project_text_run(db, run_id, projection, judge=judge, seed=42)

        self.assertEqual(judge.metadata["turn"], "text_projection_judge")
        self.assertEqual(result.issue_stances[0].stance_value, 0.75)
        self.assertEqual(result.issue_stances[0].stance_label, "judge:strongly_supports")
        self.assertEqual(result.trust[0].trust_value, 1.0)

    def test_embedding_projection_accepts_fake_provider_contract(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest, db, run_id = self.prepare_text_source(Path(raw_dir))
            projection = replace(manifest.projection, method="embedding", provider="fake-embedding")
            provider = FakeEmbeddingProvider()

            result = project_text_run(db, run_id, projection, embedding_provider=provider, seed=43)

        self.assertEqual(provider.metadata["turn"], "text_projection_embedding")
        self.assertEqual(result.issue_stances[0].stance_value, 1.0)
        self.assertEqual(result.issue_stances[-1].stance_value, -1.0)
        self.assertEqual(result.trust[1].trust_value, 1.0)

    def test_projection_provenance_is_recorded_with_source_hash(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest, db, run_id = self.prepare_text_source(Path(raw_dir))

            result = project_text_run(db, run_id, manifest.projection)

            with sqlite3.connect(db.path) as conn:
                row = conn.execute(
                    """
                    SELECT projection_method, projection_version, provider, model,
                           replay_mode, replay_path, source_state_hash
                    FROM llm_text_projection_sources
                    WHERE run_id = ?
                    """,
                    (run_id,),
                ).fetchone()

        self.assertEqual(row, ("rubric", "v1", "fake", "fake-projection-v1", "off", "", result.source_state_hash))
        self.assertEqual(len(result.source_state_hash), 64)

    def test_projection_diagnostics_are_separate_from_official_numeric_state(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest, db, run_id = self.prepare_text_source(Path(raw_dir))
            project_text_run(db, run_id, manifest.projection)

            with sqlite3.connect(db.path) as conn:
                numeric_count = conn.execute(
                    "SELECT COUNT(*) FROM llm_issue_stances_final WHERE run_id = ?",
                    (run_id,),
                ).fetchone()[0]
                projection_row = conn.execute(
                    """
                    SELECT projection_role, r_w_mu, r_mu_c, r_c_w
                    FROM llm_text_projection_metrics
                    WHERE run_id = ? AND projection_role = 'primary'
                    """,
                    (run_id,),
                ).fetchone()

        self.assertEqual(numeric_count, 0)
        self.assertEqual(projection_row[0], "primary")

    def prepare_text_source(self, directory: Path) -> tuple[Any, LLMSimDatabase, int]:
        manifest = load_manifest(self.write_manifest(directory))
        db = LLMSimDatabase(manifest.experiment.sqlite_path)
        experiment_id = initialize_manifest_runs(db, manifest, status="running")
        run = expand_runs(manifest)[0]
        run_id = self.run_id(db, experiment_id)
        identities = build_agent_identities(num_agents=3, num_agents_A=2, num_discriminators=0)
        agents = build_text_population(
            identities=identities,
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
        store_final_text_issue_stances(
            db,
            run_id,
            [
                (1, self.stance("issue_1", "strongly_supports")),
                (1, self.stance("issue_2", "supports")),
                (2, self.stance("issue_1", "supports")),
                (2, self.stance("issue_2", "mixed_or_uncertain")),
                (3, self.stance("issue_1", "strongly_opposes")),
                (3, self.stance("issue_2", "opposes")),
            ],
        )
        store_final_text_trust(
            db,
            run_id,
            [
                self.trust(receptor_id, emitter_id)
                for receptor_id in (1, 2, 3)
                for emitter_id in (1, 2, 3)
            ],
        )
        return manifest, db, run_id

    def stance(self, issue_id: str, label: str) -> IssueStanceNarrative:
        return IssueStanceNarrative(
            issue_id=issue_id,
            stance_label=label,
            position_summary=f"Final qualitative position is {label}.",
            rationale=f"The final text rationale supports label {label}.",
            confidence_label="high",
            last_updated_interaction=1,
        )

    def trust(self, receptor_id: int, emitter_id: int) -> DirectedTrustAttitude:
        if receptor_id == emitter_id:
            label = "strong_trust"
        elif emitter_id == 3:
            label = "strong_distrust"
        else:
            label = "cautious_trust"
        return DirectedTrustAttitude(
            receptor_id=receptor_id,
            emitter_id=emitter_id,
            trust_attitude_label=label,
            trust_rationale=f"Final qualitative trust attitude is {label}.",
            confidence_label="moderate",
            last_updated_interaction=1,
        )

    def run_id(self, db: LLMSimDatabase, experiment_id: int) -> int:
        with db.connect() as conn:
            return int(
                conn.execute(
                    "SELECT id FROM llm_runs WHERE experiment_id = ? ORDER BY id",
                    (experiment_id,),
                ).fetchone()["id"]
            )


if __name__ == "__main__":
    unittest.main()
