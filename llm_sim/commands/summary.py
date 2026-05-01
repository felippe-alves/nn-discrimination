"""Summary command for LLM persistence tables."""

from __future__ import annotations

from typing import TextIO

from llm_sim.db import LLMSimDatabase, render_summary
from llm_sim.julia_bridge import compute_missing_completed_run_metrics
from llm_sim.manifest import load_manifest


def run(manifest_path: str, *, output: TextIO) -> int:
    manifest = load_manifest(manifest_path)
    db = LLMSimDatabase(manifest.experiment.sqlite_path)
    compute_missing_completed_run_metrics(manifest.experiment.sqlite_path)
    print(render_summary(db, manifest), end="", file=output)
    return 0
