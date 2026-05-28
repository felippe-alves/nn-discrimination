"""Live progress monitor for a running LLM experiment."""

from __future__ import annotations

from typing import TextIO

from pathlib import Path

from llm_sim.db import LLMSimDatabase
from llm_sim.manifest import load_manifest


def run(manifest_path: str, *, output: TextIO) -> int:
    manifest = load_manifest(manifest_path)
    db = _resolve_db(manifest.experiment.sqlite_path, manifest.manifest_hash)

    with db.connect() as conn:
        exp = conn.execute(
            "SELECT id, status FROM experiments WHERE manifest_hash = ?",
            (manifest.manifest_hash,),
        ).fetchone()
        if exp is None:
            print("No experiment record found. Has the run started?", file=output)
            return 1
        exp_id = int(exp["id"])
        exp_status = str(exp["status"])

        counts = conn.execute(
            """
            SELECT
              COUNT(*) AS total,
              SUM(CASE WHEN status='completed' THEN 1 ELSE 0 END) AS completed,
              SUM(CASE WHEN status='running'   THEN 1 ELSE 0 END) AS running,
              SUM(CASE WHEN status='pending'   THEN 1 ELSE 0 END) AS pending,
              SUM(CASE WHEN status='failed'    THEN 1 ELSE 0 END) AS failed
            FROM runs WHERE experiment_id = ?
            """,
            (exp_id,),
        ).fetchone()

        avg_row = conn.execute(
            """
            SELECT
              AVG((julianday(finished_at) - julianday(started_at)) * 1440) AS avg_min,
              MIN((julianday(finished_at) - julianday(started_at)) * 1440) AS min_min,
              MAX((julianday(finished_at) - julianday(started_at)) * 1440) AS max_min
            FROM runs
            WHERE experiment_id = ? AND status = 'completed'
            """,
            (exp_id,),
        ).fetchone()

        active_rows = conn.execute(
            """
            SELECT
              p.label,
              r.started_at,
              CAST((julianday('now') - julianday(r.started_at)) * 1440 AS INTEGER) AS elapsed_min
            FROM runs r JOIN points p ON p.id = r.point_id
            WHERE r.experiment_id = ? AND r.status = 'running'
            ORDER BY r.started_at
            """,
            (exp_id,),
        ).fetchall()

        failed_rows = conn.execute(
            """
            SELECT p.label, r.error_text
            FROM runs r JOIN points p ON p.id = r.point_id
            WHERE r.experiment_id = ? AND r.status = 'failed'
            ORDER BY r.id
            """,
            (exp_id,),
        ).fetchall()

    total = int(counts["total"])
    completed = int(counts["completed"] or 0)
    running = int(counts["running"] or 0)
    pending = int(counts["pending"] or 0)
    failed = int(counts["failed"] or 0)

    avg_min = float(avg_row["avg_min"]) if avg_row["avg_min"] is not None else None
    min_min = float(avg_row["min_min"]) if avg_row["min_min"] is not None else None
    max_min = float(avg_row["max_min"]) if avg_row["max_min"] is not None else None

    print(f"Experiment : {manifest.experiment.name}", file=output)
    print(f"Database   : {manifest.experiment.sqlite_path}", file=output)
    print(f"Status     : {exp_status}", file=output)
    print(file=output)
    print(f"Progress   : {completed}/{total} completed  |  {running} running  |  {pending} pending  |  {failed} failed", file=output)

    if avg_min is not None:
        print(f"Run time   : avg {avg_min:.1f} min  (min {min_min:.1f}  max {max_min:.1f})", file=output)

    if active_rows:
        print(file=output)
        print("Active runs:", file=output)
        for row in active_rows:
            remaining = f"~{avg_min - int(row['elapsed_min']):.0f} min left" if avg_min is not None else "unknown"
            print(f"  {row['label']:<30} elapsed {row['elapsed_min']:>3} min  ({remaining})", file=output)

        if avg_min is not None:
            oldest_elapsed = int(active_rows[0]["elapsed_min"])
            eta_min = max(0.0, avg_min - oldest_elapsed)
            print(file=output)
            print(f"ETA        : ~{eta_min:.0f} min  (based on oldest active run + avg duration)", file=output)

    if failed_rows:
        print(file=output)
        print("Failed runs:", file=output)
        for row in failed_rows:
            snippet = (str(row["error_text"] or "")[:120]) or "no error text"
            print(f"  {row['label']}: {snippet}", file=output)

    return 0


def _resolve_db(sqlite_path: str, manifest_hash: str) -> LLMSimDatabase:
    """Prefer the calibration DB if it exists and contains this experiment."""
    base = Path(sqlite_path)
    calib = base.with_suffix(".calibration.sqlite")
    if calib.exists():
        candidate = LLMSimDatabase(str(calib))
        with candidate.connect() as conn:
            row = conn.execute(
                "SELECT id FROM experiments WHERE manifest_hash = ? LIMIT 1",
                (manifest_hash,),
            ).fetchone()
            if row is not None:
                return candidate
    return LLMSimDatabase(sqlite_path)
