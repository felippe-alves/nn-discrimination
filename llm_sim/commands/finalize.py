"""Finalize deferred metrics and projection work for completed runs."""

from __future__ import annotations

from typing import TextIO

from llm_sim.manifest import load_manifest
from llm_sim.orchestrator import finalize_manifest


def run(manifest_path: str, *, output: TextIO) -> int:
    manifest = load_manifest(manifest_path)
    report = finalize_manifest(manifest)
    print(f"Experiment: {manifest.experiment.name}", file=output)
    print(f"Database: {manifest.experiment.sqlite_path}", file=output)
    print(f"Experiment id: {report.experiment_id}", file=output)
    print(f"Completed deferred jobs: {report.completed_runs}", file=output)
    print(f"Failed deferred jobs: {report.failed_runs}", file=output)
    return 1 if report.failed_runs else 0
