"""Validate LLM manifests end to end."""

from __future__ import annotations

from typing import TextIO

from llm_sim.ideology_questionnaire import load_ideology_question_bank
from llm_sim.issues import JsonIssueLoader
from llm_sim.manifest import expand_points, expand_runs, load_manifest
import json
from pathlib import Path


def run(manifest_path: str, *, output: TextIO) -> int:
    manifest = load_manifest(manifest_path)
    issue_bank = JsonIssueLoader().load(
        manifest.issues.bank_path,
        expected_version=manifest.issues.bank_version,
    )
    ideology_bank = load_ideology_question_bank(
        manifest.ideology_questionnaire.bank_path,
        expected_version=manifest.ideology_questionnaire.bank_version,
    )
    points = expand_points(manifest)
    runs = expand_runs(manifest)
    max_issues = max(point.num_issues for point in points)
    if len(issue_bank.issues) < max_issues:
        raise ValueError(
            f"Issue bank has {len(issue_bank.issues)} issues but manifest requires {max_issues}."
        )
    print(f"Manifest: {manifest.path}", file=output)
    print(f"Experiment: {manifest.experiment.name}", file=output)
    print(f"Database: {manifest.experiment.sqlite_path}", file=output)
    print(f"Points: {len(points)}", file=output)
    print(f"Runs: {len(runs)}", file=output)
    print(f"Configs: {', '.join(str(config) for config in manifest.sweep.configs)}", file=output)
    print(f"Issue bank: {manifest.issues.bank_path}", file=output)
    print(f"Issue count: {len(issue_bank.issues)}", file=output)
    print(f"Ideology questionnaire: {manifest.ideology_questionnaire.bank_path}", file=output)
    print(f"Ideology question count: {len(ideology_bank.questions)}", file=output)
    print(
        "Initialization: "
        f"spread={manifest.initialization.ideology_spread_profile} "
        f"trust_baseline={manifest.initialization.trust_baseline_profile} "
        f"seed_policy={manifest.initialization.seed_policy}",
        file=output,
    )
    print(
        "Calibration: "
        f"enabled={manifest.calibration.enabled} "
        f"pilot_repetitions={manifest.calibration.pilot_repetitions} "
        f"target_metric={manifest.calibration.target_metric} "
        f"fit_method={manifest.calibration.fit_method}",
        file=output,
    )
    if manifest.calibration.theory_reference_path:
        p = Path(manifest.calibration.theory_reference_path)
        payload = json.loads(p.read_text(encoding="utf-8"))
        print(f"Theory reference: {p}", file=output)
        print(f"Theory points: {len(payload.get('points', []))}", file=output)
    return 0
