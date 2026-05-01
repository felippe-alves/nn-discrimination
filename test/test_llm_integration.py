from __future__ import annotations

import sqlite3
import tempfile
import textwrap
import unittest
import os
from io import StringIO
from pathlib import Path

from llm_sim.cli import run_command
from llm_sim.manifest import load_manifest
from llm_sim.orchestrator import _provider_for_manifest
from llm_sim.providers.openai_compat import OpenAICompatibleProvider
from scripts.compare_llm_phase_diagram import main as compare_main


class LLMIntegrationTests(unittest.TestCase):
    def write_manifest(self, directory: Path, *, sqlite_name: str = "llm.sqlite") -> Path:
        bank_path = Path(__file__).resolve().parents[1] / "data" / "llm_issues_v1.json"
        path = directory / "llm-integration.toml"
        sqlite_path = directory / sqlite_name
        path.write_text(
            textwrap.dedent(
                f"""
                [experiment]
                name = "llm-integration"
                description = "Integration test manifest."
                sqlite_path = "{sqlite_path}"
                notes = ""

                [population]
                num_agents = 3
                num_agents_A = 2
                interaction_steps = 1
                memory_window = 2

                [sweep]
                configs = [5]
                num_issues = 2

                [sweep.intensity_discrimination]
                start = 0.6
                stop = 0.6
                count = 1

                [sweep.f_d]
                start = 1.0
                stop = 1.0
                count = 1

                [llm]
                provider = "fake"
                model = "fake-model-v1"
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
                base_seed = 19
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

    def write_text_manifest(self, directory: Path, *, sqlite_name: str = "llm-text.sqlite") -> Path:
        bank_path = Path(__file__).resolve().parents[1] / "data" / "llm_issues_v1.json"
        path = directory / "llm-text-integration.toml"
        sqlite_path = directory / sqlite_name
        path.write_text(
            textwrap.dedent(
                f"""
                agent_state_mode = "text"

                [experiment]
                name = "llm-text-integration"
                description = "Text integration test manifest."
                sqlite_path = "{sqlite_path}"
                notes = ""

                [population]
                num_agents = 3
                num_agents_A = 2
                interaction_steps = 1
                memory_window = 2

                [sweep]
                configs = [5]
                num_issues = 2

                [sweep.intensity_discrimination]
                start = 0.6
                stop = 0.6
                count = 1

                [sweep.f_d]
                start = 1.0
                stop = 1.0
                count = 1

                [llm]
                provider = "fake"
                model = "fake-text-model-v1"
                temperature = 0.0
                max_tokens = 256
                response_format_version = "text-v1"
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
                base_seed = 23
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

                [text_initialization]
                mode = "controlled"
                profile_version = "test-v1"

                [projection]
                method = "rubric"
                version = "v1"
                provider = "fake"
                model = "fake-projection-v1"
                replay_mode = "off"
                replay_path = ""

                [secondary_projection]
                method = "judge"
                version = "v1"
                provider = "fake"
                model = "fake-projection-judge"
                replay_mode = "off"
                replay_path = ""
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )
        return path

    def test_validate_run_summary_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest_path = self.write_manifest(Path(raw_dir))
            validate_output = StringIO()
            run_output = StringIO()
            summary_output = StringIO()

            self.assertEqual(
                run_command(["validate", "--manifest", str(manifest_path)], output=validate_output),
                0,
            )
            self.assertEqual(run_command(["run", "--manifest", str(manifest_path)], output=run_output), 0)
            self.assertEqual(
                run_command(["summary", "--manifest", str(manifest_path)], output=summary_output),
                0,
            )

            with sqlite3.connect(Path(raw_dir) / "llm.sqlite") as conn:
                counts = conn.execute(
                    """
                    SELECT
                        (SELECT COUNT(*) FROM llm_runs WHERE status = 'completed'),
                        (SELECT COUNT(*) FROM llm_agents),
                        (SELECT COUNT(*) FROM llm_interactions),
                        (SELECT COUNT(*) FROM llm_run_metrics WHERE metric_status = 'completed'),
                        (SELECT completed_runs FROM llm_point_metrics LIMIT 1)
                    """
                ).fetchone()

        self.assertIn("Issue count: 30", validate_output.getvalue())
        self.assertIn("Completed runs: 1", run_output.getvalue())
        self.assertIn("runs=1/1", summary_output.getvalue())
        self.assertEqual(counts, (1, 3, 6, 1, 1))

    def test_text_validate_run_summary_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest_path = self.write_text_manifest(Path(raw_dir))
            validate_output = StringIO()
            run_output = StringIO()
            summary_output = StringIO()

            self.assertEqual(
                run_command(["validate", "--manifest", str(manifest_path)], output=validate_output),
                0,
            )
            self.assertEqual(run_command(["run", "--manifest", str(manifest_path)], output=run_output), 0)
            self.assertEqual(
                run_command(["summary", "--manifest", str(manifest_path)], output=summary_output),
                0,
            )

            with sqlite3.connect(Path(raw_dir) / "llm-text.sqlite") as conn:
                counts = conn.execute(
                    """
                    SELECT
                        (SELECT COUNT(*) FROM llm_runs WHERE status = 'completed'),
                        (SELECT COUNT(*) FROM llm_text_agent_personas),
                        (SELECT COUNT(*) FROM llm_text_interactions),
                        (SELECT COUNT(*) FROM llm_text_issue_stances_final),
                        (SELECT COUNT(*) FROM llm_issue_stances_final),
                        (SELECT COUNT(*) FROM llm_run_metrics WHERE metric_status = 'completed'),
                        (SELECT COUNT(*) FROM llm_text_projection_metrics),
                        (SELECT COUNT(*) FROM llm_text_interactions WHERE trust_update_direction IS NOT NULL)
                    """
                ).fetchone()

        self.assertIn("Issue count: 30", validate_output.getvalue())
        self.assertIn("Completed runs: 1", run_output.getvalue())
        self.assertIn("runs=1/1", summary_output.getvalue())
        self.assertEqual(counts, (1, 3, 6, 6, 6, 1, 1, 6))

    def test_text_finalize_completes_deferred_secondary_projection(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest_path = self.write_text_manifest(Path(raw_dir))
            run_output = StringIO()
            finalize_output = StringIO()

            self.assertEqual(run_command(["run", "--manifest", str(manifest_path)], output=run_output), 0)
            self.assertEqual(
                run_command(["finalize", "--manifest", str(manifest_path)], output=finalize_output),
                0,
            )

            with sqlite3.connect(Path(raw_dir) / "llm-text.sqlite") as conn:
                counts = conn.execute(
                    """
                    SELECT
                        (SELECT COUNT(*) FROM llm_text_projection_metrics WHERE projection_role = 'primary'),
                        (SELECT COUNT(*) FROM llm_text_projection_metrics WHERE projection_role = 'secondary'),
                        (SELECT status FROM llm_deferred_jobs WHERE job_type = 'secondary_projection' LIMIT 1)
                    """
                ).fetchone()

        self.assertIn("Completed deferred jobs: 1", finalize_output.getvalue())
        self.assertEqual(counts, (1, 1, "completed"))

    def test_openrouter_manifest_builds_live_provider_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest_path = self.write_text_manifest(Path(raw_dir))
            content = manifest_path.read_text(encoding="utf-8")
            content = content.replace('provider = "fake"\nmodel = "fake-text-model-v1"', 'provider = "openrouter"\nmodel = "openai/gpt-4o-mini"', 1)
            manifest_path.write_text(content, encoding="utf-8")
            old_key = os.environ.pop("OPENROUTER_API_KEY", None)
            old_base = os.environ.pop("OPENROUTER_BASE_URL", None)
            old_openai_key = os.environ.pop("OPENAI_API_KEY", None)
            old_openai_base = os.environ.pop("OPENAI_BASE_URL", None)
            try:
                os.environ["OPENROUTER_API_KEY"] = "sk-or-test"
                manifest = load_manifest(manifest_path)
                provider = _provider_for_manifest(manifest)
            finally:
                os.environ.pop("OPENROUTER_API_KEY", None)
                os.environ.pop("OPENROUTER_BASE_URL", None)
                os.environ.pop("OPENAI_API_KEY", None)
                os.environ.pop("OPENAI_BASE_URL", None)
                if old_key is not None:
                    os.environ["OPENROUTER_API_KEY"] = old_key
                if old_base is not None:
                    os.environ["OPENROUTER_BASE_URL"] = old_base
                if old_openai_key is not None:
                    os.environ["OPENAI_API_KEY"] = old_openai_key
                if old_openai_base is not None:
                    os.environ["OPENAI_BASE_URL"] = old_openai_base

        self.assertIsInstance(provider, OpenAICompatibleProvider)
        self.assertEqual(provider.provider, "openrouter")
        self.assertEqual(provider.api_key, "sk-or-test")
        self.assertEqual(provider.base_url, "https://openrouter.ai/api/v1")

    def test_reduced_comparison_artifact_generation(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            directory = Path(raw_dir)
            llm_manifest = self.write_manifest(directory, sqlite_name="llm-compare.sqlite")
            vector_manifest = directory / "vector.toml"
            vector_db = directory / "vector.sqlite"
            artifact = directory / "comparison.json"
            vector_manifest.write_text(
                textwrap.dedent(
                    f"""
                    manifest_version = 1

                    [experiment]
                    name = "vector-fixture"
                    sqlite_path = "{vector_db}"
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            with sqlite3.connect(vector_db) as conn:
                conn.executescript(
                    """
                    CREATE TABLE experiment_points (
                        id INTEGER PRIMARY KEY,
                        config INTEGER,
                        d_value REAL,
                        fd_value REAL
                    );
                    CREATE TABLE aggregate_results (
                        point_id INTEGER PRIMARY KEY,
                        r_w_mu_mean REAL,
                        r_mu_c_mean REAL,
                        r_c_w_mean REAL
                    );
                    INSERT INTO experiment_points VALUES (1, 5, 0.6, 1.0);
                    INSERT INTO aggregate_results VALUES (1, 0.1, 0.2, 0.3);
                    """
                )

            result = compare_main(
                [
                    "--llm-manifest",
                    str(llm_manifest),
                    "--vector-manifest",
                    str(vector_manifest),
                    "--artifact",
                    str(artifact),
                ]
            )
            payload = artifact.read_text(encoding="utf-8")

        self.assertEqual(result, 0)
        self.assertIn('"llm_completed_points": 1', payload)
        self.assertIn('"vector_completed_points": 1', payload)


if __name__ == "__main__":
    unittest.main()
