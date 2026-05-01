"""Resume command persistence and interaction execution wiring."""

from __future__ import annotations

from typing import TextIO

from llm_sim.manifest import load_manifest
from llm_sim.orchestrator import execute_manifest


def run(manifest_path: str, *, output: TextIO) -> int:
    manifest = load_manifest(manifest_path)
    report = execute_manifest(manifest, resume=True)
    print(f"Experiment: {manifest.experiment.name}", file=output)
    print(f"Database: {manifest.experiment.sqlite_path}", file=output)
    print(f"Experiment id: {report.experiment_id}", file=output)
    print(f"Planned runs: {report.planned_runs}", file=output)
    print(f"Completed runs: {report.completed_runs}", file=output)
    print(f"Skipped completed runs: {report.skipped_runs}", file=output)
    print(f"Failed runs: {report.failed_runs}", file=output)
    return 1 if report.failed_runs else 0
