from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

from llm_sim.cli import run_command
from llm_sim.manifest import expand_points, expand_runs, load_manifest
from llm_sim.scale import clamp_to_scale, label_for_value, value_for_label
from llm_sim.scheduler import ordered_pairs, schedule_interactions
from llm_sim.state import build_agent_identities, build_population


class LLMSimCoreTests(unittest.TestCase):
    def write_manifest(self, directory: Path) -> Path:
        path = directory / "llm-example.toml"
        bank_path = Path(__file__).resolve().parents[1] / "data" / "llm_issues_v1.json"
        path.write_text(
            textwrap.dedent(
                f"""
                [experiment]
                name = "llm-example"
                description = "Test manifest."
                sqlite_path = "../output/llm-example.sqlite"
                notes = ""

                [population]
                num_agents = 4
                num_agents_A = 2
                interaction_steps = 2
                memory_window = 3

                [sweep]
                configs = [1, 3]
                num_issues = 5

                [sweep.intensity_discrimination]
                start = -0.5
                stop = 0.5
                count = 3

                [sweep.f_d]
                start = 0.0
                stop = 1.0
                count = 2

                [llm]
                provider = "fake"
                model = "fake-model"
                temperature = 0.0
                max_tokens = 256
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
                base_seed = 42
                parallelism = "auto"
                chunk_size = 2
                replay_mode = "off"
                fatal_threshold = 0
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )
        return path

    def write_text_manifest(
        self,
        directory: Path,
        *,
        agent_state_mode: str = "text",
        projection_method: str = "rubric",
    ) -> Path:
        path = self.write_manifest(directory)
        original = path.read_text(encoding="utf-8")
        path.write_text(
            textwrap.dedent(
                f"""
                agent_state_mode = "{agent_state_mode}"

                {original}

                [text_persona]
                generation_mode = "fake"
                profile_version = "v1"

                [projection]
                method = "{projection_method}"
                version = "v1"
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )
        return path

    def test_scale_mapping_and_clamping(self) -> None:
        self.assertEqual(value_for_label("agree"), 0.5)
        self.assertEqual(label_for_value(-0.76), "strongly_disagree")
        self.assertEqual(clamp_to_scale(0.74), 0.5)
        self.assertEqual(clamp_to_scale(0.76), 1.0)

    def test_manifest_parsing_and_expansion(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest = load_manifest(self.write_manifest(Path(raw_dir)))
        self.assertEqual(manifest.experiment.name, "llm-example")
        self.assertEqual(manifest.agent_state_mode, "numeric")
        self.assertEqual(manifest.text_persona.provider, "fake")
        self.assertEqual(manifest.text_persona.model, "fake-persona-v1")
        self.assertEqual(manifest.text_persona.generation_mode, "fake")
        self.assertEqual(manifest.text_persona.profile_version, "v1")
        self.assertEqual(manifest.text_persona.replay_path, "")
        self.assertEqual(manifest.projection.method, "rubric")
        self.assertEqual(manifest.projection.version, "v1")
        self.assertEqual(manifest.projection.provider, "fake")
        self.assertEqual(manifest.projection.model, "fake-projection-v1")
        self.assertEqual(manifest.projection.replay_mode, "off")
        self.assertEqual(manifest.projection.replay_path, "")
        self.assertEqual(manifest.population.num_agents, 4)
        self.assertEqual(manifest.sweep.configs, (1, 3))
        self.assertEqual(manifest.runtime.stage, "refutation")
        self.assertEqual(manifest.runtime.compute_metrics, "per_run")
        self.assertTrue(manifest.runtime.enable_persona_cache)
        self.assertTrue(manifest.runtime.enable_projection_cache)
        self.assertEqual(manifest.runtime.secondary_projection_mode, "post_batch")
        self.assertEqual(manifest.runtime.max_inflight_requests, 1)
        self.assertEqual(manifest.runtime.transcript_verbosity, "full")
        self.assertEqual(len(expand_points(manifest)), 12)
        self.assertEqual(len(expand_runs(manifest)), 24)

    def test_minimal_text_manifest_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            manifest = load_manifest(self.write_text_manifest(Path(raw_dir)))
        self.assertEqual(manifest.agent_state_mode, "text")
        self.assertEqual(manifest.text_persona.generation_mode, "fake")
        self.assertEqual(manifest.text_persona.profile_version, "v1")
        self.assertEqual(manifest.projection.method, "rubric")
        self.assertEqual(manifest.projection.version, "v1")
        self.assertEqual(len(expand_points(manifest)), 12)

    def test_sparse_sweep_points_expand_without_rectangular_grid(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            directory = Path(raw_dir)
            bank_path = Path(__file__).resolve().parents[1] / "data" / "llm_issues_v1.json"
            path = directory / "llm-sparse.toml"
            path.write_text(
                textwrap.dedent(
                    f"""
                    agent_state_mode = "text"

                    [experiment]
                    name = "llm-sparse"
                    description = "Sparse manifest."
                    sqlite_path = "../output/llm-sparse.sqlite"
                    notes = ""

                    [population]
                    num_agents = 6
                    num_agents_A = 3
                    interaction_steps = 1
                    memory_window = 4

                    [sweep]
                    configs = [5]
                    num_issues = 12

                    [[sweep.points]]
                    label = "neutral_empty"
                    d = 0.0
                    f_d = 0.0
                    expected_phase = "II"

                    [[sweep.points]]
                    label = "class_trust_extreme"
                    d = 1.0
                    f_d = 1.0
                    expected_phase = "IV"

                    [llm]
                    provider = "fake"
                    model = "fake-model"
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
                    repetitions = 2
                    base_seed = 42
                    parallelism = 1
                    chunk_size = 1
                    replay_mode = "off"
                    fatal_threshold = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            manifest = load_manifest(path)
        points = expand_points(manifest)
        runs = expand_runs(manifest)
        self.assertEqual(len(points), 2)
        self.assertEqual(len(runs), 4)
        self.assertEqual(points[0].label, "neutral_empty")
        self.assertEqual(points[1].expected_phase, "IV")
        self.assertEqual(points[1].num_discriminators, 3)

    def test_invalid_manifest_mode_and_projection_fail_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            with self.assertRaisesRegex(ValueError, "agent_state_mode"):
                load_manifest(self.write_text_manifest(Path(raw_dir), agent_state_mode="visual"))

        with tempfile.TemporaryDirectory() as raw_dir:
            with self.assertRaisesRegex(ValueError, "projection.method"):
                load_manifest(self.write_text_manifest(Path(raw_dir), projection_method="oracle"))

    def test_validate_command_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            path = self.write_manifest(Path(raw_dir))
            from io import StringIO

            output = StringIO()
            result = run_command(["validate", "--manifest", str(path)], output=output)
        self.assertEqual(result, 0)
        self.assertIn("Experiment: llm-example", output.getvalue())
        self.assertIn("Runs: 24", output.getvalue())

    def test_validate_command_accepts_text_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as raw_dir:
            path = self.write_text_manifest(Path(raw_dir))
            from io import StringIO

            output = StringIO()
            result = run_command(["validate", "--manifest", str(path)], output=output)
        self.assertEqual(result, 0)
        self.assertIn("Experiment: llm-example", output.getvalue())
        self.assertIn("Runs: 24", output.getvalue())

    def test_state_setup(self) -> None:
        identities = build_agent_identities(num_agents=4, num_agents_A=2, num_discriminators=1)
        self.assertEqual([identity.group for identity in identities], ["A", "A", "B", "B"])
        self.assertEqual([identity.discriminator for identity in identities], [True, False, True, False])
        population = build_population(
            identities=identities,
            issue_ids=["i1", "i2"],
            memory_window=2,
        )
        self.assertEqual(population[0].trust_out[1], 1.0)
        self.assertEqual(population[0].trust_out[2], 0.0)
        self.assertEqual(population[0].issue_stances["i1"], 0.0)

    def test_deterministic_ordered_pair_scheduler(self) -> None:
        pairs = ordered_pairs([1, 2, 3])
        self.assertEqual(len(pairs), 6)
        self.assertNotIn((1, 1), pairs)
        first = schedule_interactions(
            agent_ids=[1, 2, 3],
            issue_ids=["i1", "i2"],
            macro_steps=2,
            seed=99,
        )
        second = schedule_interactions(
            agent_ids=[1, 2, 3],
            issue_ids=["i1", "i2"],
            macro_steps=2,
            seed=99,
        )
        different = schedule_interactions(
            agent_ids=[1, 2, 3],
            issue_ids=["i1", "i2"],
            macro_steps=2,
            seed=100,
        )
        self.assertEqual(first, second)
        self.assertNotEqual(first, different)
        self.assertEqual(len(first), 12)


if __name__ == "__main__":
    unittest.main()
