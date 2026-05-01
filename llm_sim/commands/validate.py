"""Validate LLM manifests end to end."""

from __future__ import annotations

from typing import TextIO

from llm_sim.ideology_questionnaire import load_ideology_question_bank
from llm_sim.issues import JsonIssueLoader
from llm_sim.manifest import expand_points, expand_runs, load_manifest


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
    return 0
