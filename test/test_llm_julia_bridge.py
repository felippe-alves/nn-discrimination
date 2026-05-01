from __future__ import annotations

import sqlite3
import tempfile
import textwrap
import unittest
from io import StringIO
from pathlib import Path

from llm_sim.cli import run_command
from llm_sim.db import LLMSimDatabase, initialize_manifest_runs, resumable_runs, set_run_status
from llm_sim.julia_bridge import compute_llm_metrics
from llm_sim.manifest import load_manifest


class LLMSimJuliaBridgeTests(unittest.TestCase):
    def write_manifest(self, directory: Path) -> Path:
        path = directory / "llm-julia-bridge.toml"
        sqlite_path = directory / "llm-julia-bridge.sqlite"
        bank_path = Path(__file__).resolve().parents[1] / "data" / "llm_issues_v1.json"
        path.write_text(
            textwrap.dedent(
                f"""
                [experiment]
                name = "llm-julia-bridge"
                description = "Julia bridge test manifest."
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
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )
        return path

    def populate_final_state(self, db: LLMSimDatabase, run_id: int) -> None:
        with db.connect() as conn:
            conn.executemany(
                """
                INSERT INTO llm_agents (
                    run_id, agent_id, group_label, discriminator,
                    initial_stances_json, initial_trust_json
                ) VALUES (?, ?, ?, 0, NULL, NULL)
                """,
                [(run_id, 1, "A"), (run_id, 2, "A"), (run_id, 3, "B")],
            )
            conn.executemany(
                """
                INSERT INTO llm_issue_stances_final (
                    run_id, agent_id, issue_id, stance_value, stance_label
                ) VALUES (?, ?, ?, ?, NULL)
                """,
                [
                    (run_id, 1, "issue_1", 1.0),
                    (run_id, 1, "issue_2", 0.0),
                    (run_id, 2, "issue_1", 0.0),
                    (run_id, 2, "issue_2", 1.0),
                    (run_id, 3, "issue_1", -1.0),
                    (run_id, 3, "issue_2", 0.0),
                ],
            )
            conn.executemany(
                """
                INSERT INTO llm_trust_final (
                    run_id, receptor_id, emitter_id, trust_value
                ) VALUES (?, ?, ?, ?)
                """,
                [
                    (run_id, 1, 2, 0.2),
                    (run_id, 1, 3, -0.6),
                    (run_id, 2, 1, 0.4),
                    (run_id, 2, 3, 0.1),
                    (run_id, 3, 1, -0.8),
                    (run_id, 3, 2, 0.3),
                ],
            )

    def test_bridge_invocation_persists_metrics_and_summary_reads_them(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest_path = self.write_manifest(Path(raw_dir))
            manifest = load_manifest(manifest_path)
            db = LLMSimDatabase(manifest.experiment.sqlite_path)
            experiment_id = initialize_manifest_runs(db, manifest, status="running")
            run_id = resumable_runs(db, experiment_id)[0].run_id
            self.populate_final_state(db, run_id)
            set_run_status(db, run_id, "completed")

            result = compute_llm_metrics(db.path, run_id, write=True)
            summary_output = StringIO()
            summary_status = run_command(["summary", "--manifest", str(manifest_path)], output=summary_output)

            with sqlite3.connect(db.path) as conn:
                row = conn.execute(
                    """
                    SELECT metric_status, computed_by, r_w_mu, r_mu_c, r_c_w
                    FROM llm_run_metrics
                    WHERE run_id = ?
                    """,
                    (run_id,),
                ).fetchone()

        self.assertEqual(summary_status, 0)
        self.assertEqual(result.metric_status, "completed")
        self.assertEqual(result.parties, ["A", "A", "B"])
        self.assertAlmostEqual(result.r_w_mu, 7 / 30)
        self.assertAlmostEqual(result.r_mu_c, 4 / 15)
        self.assertAlmostEqual(result.r_c_w, 1 / 3)
        self.assertEqual(row[0], "completed")
        self.assertEqual(row[1], "julia:NeuralDiscrimination.llm_metrics")
        self.assertAlmostEqual(row[2], 7 / 30)
        self.assertIn("r_w_mu=0.233333", summary_output.getvalue())


if __name__ == "__main__":
    unittest.main()
