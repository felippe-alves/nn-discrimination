from __future__ import annotations

import sqlite3
import tempfile
import textwrap
import unittest
from io import StringIO
from pathlib import Path

from llm_sim.cli import run_command
from llm_sim.db import (
    LLMSimDatabase,
    ensure_database,
    get_run_progress,
    initialize_manifest_runs,
    interaction_schedule_for_run,
    record_interaction_boundary,
    resumable_runs,
    set_run_status,
    store_final_issue_stances,
    store_final_trust,
    store_metric_placeholder,
    summarize_experiment,
)
from llm_sim.manifest import expand_runs, load_manifest


class LLMSimPersistenceTests(unittest.TestCase):
    def write_manifest(self, directory: Path) -> Path:
        path = directory / "llm-persistence.toml"
        sqlite_path = directory / "llm-persistence.sqlite"
        bank_path = Path(__file__).resolve().parents[1] / "data" / "llm_issues_v1.json"
        path.write_text(
            textwrap.dedent(
                f"""
                [experiment]
                name = "llm-persistence"
                description = "Persistence test manifest."
                sqlite_path = "{sqlite_path}"
                notes = ""

                [population]
                num_agents = 3
                num_agents_A = 1
                interaction_steps = 2
                memory_window = 3

                [sweep]
                configs = [1]
                num_issues = 4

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
                repetitions = 2
                base_seed = 7
                parallelism = 1
                chunk_size = 1
                replay_mode = "off"
                fatal_threshold = 0
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )
        return path

    def test_schema_creation(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            db = LLMSimDatabase(Path(raw_dir) / "schema.sqlite")
            ensure_database(db)
            with sqlite3.connect(db.path) as conn:
                rows = conn.execute(
                    """
                    SELECT name
                    FROM sqlite_master
                    WHERE type = 'table' AND name LIKE 'llm_%'
                    """
                ).fetchall()
        self.assertEqual(
            {row[0] for row in rows},
            {
                "llm_experiments",
                "llm_points",
                "llm_runs",
                "llm_agents",
                "llm_interactions",
                "llm_issue_stances_final",
                "llm_trust_final",
                "llm_run_metrics",
                "llm_deferred_jobs",
                "llm_text_agent_personas",
                "llm_text_persona_cache",
                "llm_text_latent_agent_traits",
                "llm_text_issue_stance_history",
                "llm_text_issue_stances_final",
                "llm_text_latent_issue_history",
                "llm_text_latent_issue_final",
                "llm_text_trust_history",
                "llm_text_trust_final",
                "llm_text_latent_trust_history",
                "llm_text_latent_trust_final",
                "llm_text_interactions",
                "llm_text_run_checkpoints",
                "llm_text_projection_sources",
                "llm_text_projection_metrics",
                "llm_text_projection_cache",
                "llm_text_metric_diagnostics",
            },
        )

    def test_run_status_transitions_and_final_storage_locations(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest = load_manifest(self.write_manifest(Path(raw_dir)))
            db = LLMSimDatabase(manifest.experiment.sqlite_path)
            experiment_id = initialize_manifest_runs(db, manifest, status="running")
            first = resumable_runs(db, experiment_id)[0]

            set_run_status(db, first.run_id, "running")
            progress = get_run_progress(db, first.run_id)
            self.assertEqual(progress.status, "running")

            store_final_issue_stances(db, first.run_id, [(1, "issue_1", 0.5, "agree")])
            store_final_trust(db, first.run_id, [(1, 2, -0.5)])
            store_metric_placeholder(
                db,
                first.run_id,
                metric_status="matrices_ready",
                matrices={"rho": [[1.0]], "eta": [[1.0]], "parties": ["A"]},
            )
            set_run_status(db, first.run_id, "completed", elapsed_seconds=1.25)

            with sqlite3.connect(db.path) as conn:
                status = conn.execute(
                    "SELECT status FROM llm_runs WHERE id = ?", (first.run_id,)
                ).fetchone()[0]
                stance_count = conn.execute(
                    "SELECT COUNT(*) FROM llm_issue_stances_final WHERE run_id = ?",
                    (first.run_id,),
                ).fetchone()[0]
                trust_count = conn.execute(
                    "SELECT COUNT(*) FROM llm_trust_final WHERE run_id = ?",
                    (first.run_id,),
                ).fetchone()[0]
                metric_status = conn.execute(
                    "SELECT metric_status FROM llm_run_metrics WHERE run_id = ?",
                    (first.run_id,),
                ).fetchone()[0]

        self.assertEqual(status, "completed")
        self.assertEqual(stance_count, 1)
        self.assertEqual(trust_count, 1)
        self.assertEqual(metric_status, "matrices_ready")

    def test_resume_from_partial_interaction_stream(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest = load_manifest(self.write_manifest(Path(raw_dir)))
            db = LLMSimDatabase(manifest.experiment.sqlite_path)
            experiment_id = initialize_manifest_runs(db, manifest, status="running")
            run_record = expand_runs(manifest)[0]
            progress = resumable_runs(db, experiment_id)[0]
            schedule = interaction_schedule_for_run(manifest, run_record)

            record_interaction_boundary(db, progress.run_id, 1, schedule[0])
            record_interaction_boundary(db, progress.run_id, 2, schedule[1])
            resumed = get_run_progress(db, progress.run_id)

        self.assertEqual(resumed.persisted_interactions, 2)
        self.assertEqual(resumed.expected_interactions, 12)
        self.assertEqual(resumed.next_interaction_index, 3)

    def test_summary_queries_and_commands(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            path = self.write_manifest(Path(raw_dir))
            manifest = load_manifest(path)
            db = LLMSimDatabase(manifest.experiment.sqlite_path)
            experiment_id = initialize_manifest_runs(db, manifest, status="running")
            first = resumable_runs(db, experiment_id)[0]
            with db.connect() as conn:
                conn.execute(
                    """
                    UPDATE llm_run_metrics
                    SET metric_status = 'completed',
                        r_w_mu = 0.1,
                        r_mu_c = 0.2,
                        r_c_w = 0.3
                    WHERE run_id = ?
                    """,
                    (first.run_id,),
                )
            set_run_status(db, first.run_id, "completed")

            rows = summarize_experiment(db, experiment_id)
            summary_output = StringIO()
            summary_result = run_command(["summary", "--manifest", str(path)], output=summary_output)
            run_output = StringIO()
            run_result = run_command(["run", "--manifest", str(path)], output=run_output)
            resume_output = StringIO()
            resume_result = run_command(["resume", "--manifest", str(path)], output=resume_output)

        self.assertEqual(summary_result, 0)
        self.assertEqual(run_result, 0)
        self.assertEqual(resume_result, 0)
        self.assertEqual(rows[0].completed_runs, 1)
        self.assertEqual(rows[0].pending_runs, 1)
        self.assertAlmostEqual(rows[0].r_w_mu_mean or 0.0, 0.1)
        self.assertIn("runs=1/2", summary_output.getvalue())
        self.assertIn("Planned runs: 2", run_output.getvalue())
        self.assertIn("Skipped completed runs: 2", resume_output.getvalue())


if __name__ == "__main__":
    unittest.main()
