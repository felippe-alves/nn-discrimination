"""SQLite persistence for LLM simulator v2."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .manifest import LLMSimManifest, expand_points, expand_runs


@dataclass(frozen=True)
class SummaryRow:
    label: str
    total_runs: int
    completed_runs: int
    failed_runs: int
    r_w_mu_mean: float | None
    r_mu_c_mean: float | None
    r_c_w_mean: float | None


class LLMSimDatabase:
    def __init__(self, path: str | Path) -> None:
        self.path = str(Path(path).expanduser().resolve())

    def connect(self) -> sqlite3.Connection:
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def ensure_database(db: LLMSimDatabase) -> None:
    with db.connect() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY,
                manifest_hash TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                sqlite_path TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS points (
                id INTEGER PRIMARY KEY,
                experiment_id INTEGER NOT NULL,
                label TEXT NOT NULL,
                config INTEGER NOT NULL,
                d_value REAL NOT NULL,
                fd_value REAL NOT NULL,
                num_issues INTEGER NOT NULL,
                expected_phase TEXT NOT NULL,
                FOREIGN KEY(experiment_id) REFERENCES experiments(id)
            );
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY,
                experiment_id INTEGER NOT NULL,
                point_id INTEGER NOT NULL,
                repetition INTEGER NOT NULL,
                seed INTEGER NOT NULL,
                status TEXT NOT NULL,
                error_text TEXT,
                started_at TEXT,
                finished_at TEXT,
                FOREIGN KEY(experiment_id) REFERENCES experiments(id),
                FOREIGN KEY(point_id) REFERENCES points(id)
            );
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL,
                interaction_index INTEGER NOT NULL,
                receptor_id INTEGER NOT NULL,
                emitter_id INTEGER NOT NULL,
                issue_id TEXT NOT NULL,
                utterance TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(id)
            );
            CREATE TABLE IF NOT EXISTS issue_stances_initial (
                run_id INTEGER NOT NULL,
                agent_id INTEGER NOT NULL,
                issue_id TEXT NOT NULL,
                stance_label TEXT NOT NULL,
                PRIMARY KEY(run_id, agent_id, issue_id)
            );
            CREATE TABLE IF NOT EXISTS issue_stances_final (
                run_id INTEGER NOT NULL,
                agent_id INTEGER NOT NULL,
                issue_id TEXT NOT NULL,
                stance_label TEXT NOT NULL,
                PRIMARY KEY(run_id, agent_id, issue_id)
            );
            CREATE TABLE IF NOT EXISTS trust_final (
                run_id INTEGER NOT NULL,
                receptor_id INTEGER NOT NULL,
                emitter_id INTEGER NOT NULL,
                trust_label TEXT NOT NULL,
                PRIMARY KEY(run_id, receptor_id, emitter_id)
            );
            CREATE TABLE IF NOT EXISTS questionnaires (
                run_id INTEGER NOT NULL,
                questionnaire_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY(run_id, questionnaire_type)
            );
            CREATE TABLE IF NOT EXISTS run_metrics (
                run_id INTEGER PRIMARY KEY,
                metric_status TEXT NOT NULL,
                r_w_mu REAL,
                r_mu_c REAL,
                r_c_w REAL,
                r_c_w_pre REAL,
                delta_r_c_w REAL,
                computed_by TEXT,
                computed_at TEXT
            );
            """
        )


def initialize_manifest_runs(db: LLMSimDatabase, manifest: LLMSimManifest, *, status: str = "running") -> int:
    ensure_database(db)
    with db.connect() as conn:
        row = conn.execute("SELECT id FROM experiments WHERE manifest_hash = ?", (manifest.manifest_hash,)).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO experiments (manifest_hash, name, sqlite_path, status, created_at) VALUES (?, ?, ?, ?, ?)",
                (manifest.manifest_hash, manifest.experiment.name, manifest.experiment.sqlite_path, status, utc_now()),
            )
            exp_id = int(conn.execute("SELECT id FROM experiments WHERE manifest_hash = ?", (manifest.manifest_hash,)).fetchone()[0])
            points = expand_points(manifest)
            point_ids: list[int] = []
            for p in points:
                conn.execute(
                    "INSERT INTO points (experiment_id, label, config, d_value, fd_value, num_issues, expected_phase) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (exp_id, p.label, p.config, p.d_value, p.fd_value, p.num_issues, p.expected_phase),
                )
                point_ids.append(int(conn.execute("SELECT last_insert_rowid()").fetchone()[0]))
            runs = expand_runs(manifest)
            idx = 0
            for pid, p in zip(point_ids, points):
                for rep in range(1, p.repetitions + 1):
                    run = runs[idx]
                    idx += 1
                    conn.execute(
                        "INSERT INTO runs (experiment_id, point_id, repetition, seed, status) VALUES (?, ?, ?, ?, 'pending')",
                        (exp_id, pid, rep, run.seed),
                    )
        else:
            exp_id = int(row[0])
        return exp_id


def total_run_count(db: LLMSimDatabase, experiment_id: int) -> int:
    with db.connect() as conn:
        row = conn.execute("SELECT COUNT(*) FROM runs WHERE experiment_id = ?", (experiment_id,)).fetchone()
        return int(row[0]) if row else 0


def pending_runs(db: LLMSimDatabase, experiment_id: int) -> list[sqlite3.Row]:
    with db.connect() as conn:
        return conn.execute(
            """
            SELECT r.id, r.repetition, r.seed, p.label, p.config, p.d_value, p.fd_value, p.num_issues
            FROM runs r JOIN points p ON p.id = r.point_id
            WHERE r.experiment_id = ? AND r.status != 'completed'
            ORDER BY r.id
            """,
            (experiment_id,),
        ).fetchall()


def set_run_status(db: LLMSimDatabase, run_id: int, status: str, *, error_text: str = "") -> None:
    with db.connect() as conn:
        now = utc_now()
        if status == "running":
            conn.execute("UPDATE runs SET status=?, started_at=? WHERE id=?", (status, now, run_id))
        elif status in {"completed", "failed"}:
            conn.execute("UPDATE runs SET status=?, finished_at=?, error_text=? WHERE id=?", (status, now, error_text, run_id))
        else:
            conn.execute("UPDATE runs SET status=? WHERE id=?", (status, run_id))


def insert_interaction(db: LLMSimDatabase, run_id: int, i: int, receptor_id: int, emitter_id: int, issue_id: str, utterance: str) -> None:
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO interactions (run_id, interaction_index, receptor_id, emitter_id, issue_id, utterance, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, i, receptor_id, emitter_id, issue_id, utterance, utc_now()),
        )


def store_initial_stances(db: LLMSimDatabase, run_id: int, issue_rows: list[tuple[int, str, str]]) -> None:
    with db.connect() as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO issue_stances_initial (run_id, agent_id, issue_id, stance_label) VALUES (?, ?, ?, ?)",
            [(run_id, a, issue, label) for a, issue, label in issue_rows],
        )


def store_final_state(db: LLMSimDatabase, run_id: int, issue_rows: list[tuple[int, str, str]], trust_rows: list[tuple[int, int, str]]) -> None:
    with db.connect() as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO issue_stances_final (run_id, agent_id, issue_id, stance_label) VALUES (?, ?, ?, ?)",
            [(run_id, a, issue, label) for a, issue, label in issue_rows],
        )
        conn.executemany(
            "INSERT OR REPLACE INTO trust_final (run_id, receptor_id, emitter_id, trust_label) VALUES (?, ?, ?, ?)",
            [(run_id, r, e, label) for r, e, label in trust_rows],
        )


def store_questionnaire(db: LLMSimDatabase, run_id: int, questionnaire_type: str, payload: dict[str, Any]) -> None:
    with db.connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO questionnaires (run_id, questionnaire_type, payload_json, created_at) VALUES (?, ?, ?, ?)",
            (run_id, questionnaire_type, json.dumps(payload, sort_keys=True), utc_now()),
        )


def store_metrics(
    db: LLMSimDatabase,
    run_id: int,
    r_w_mu: float,
    r_mu_c: float,
    r_c_w: float,
    computed_by: str,
    *,
    r_c_w_pre: float | None = None,
    delta_r_c_w: float | None = None,
) -> None:
    with db.connect() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "ALTER TABLE run_metrics ADD COLUMN r_c_w_pre REAL"
            if not _column_exists(conn, "run_metrics", "r_c_w_pre") else "SELECT 1"
        )
        conn.execute(
            "ALTER TABLE run_metrics ADD COLUMN delta_r_c_w REAL"
            if not _column_exists(conn, "run_metrics", "delta_r_c_w") else "SELECT 1"
        )
        conn.execute(
            "INSERT OR REPLACE INTO run_metrics "
            "(run_id, metric_status, r_w_mu, r_mu_c, r_c_w, r_c_w_pre, delta_r_c_w, computed_by, computed_at) "
            "VALUES (?, 'completed', ?, ?, ?, ?, ?, ?, ?)",
            (run_id, r_w_mu, r_mu_c, r_c_w, r_c_w_pre, delta_r_c_w, computed_by, utc_now()),
        )


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(str(row[1]) == column for row in rows)


def set_experiment_status(db: LLMSimDatabase, experiment_id: int, status: str) -> None:
    with db.connect() as conn:
        conn.execute("UPDATE experiments SET status=? WHERE id=?", (status, experiment_id))


def render_summary(db: LLMSimDatabase, manifest: LLMSimManifest) -> str:
    ensure_database(db)
    with db.connect() as conn:
        row = conn.execute(
            "SELECT id FROM experiments WHERE manifest_hash = ?", (manifest.manifest_hash,)
        ).fetchone()
        exp_id = int(row[0]) if row else None
    if exp_id is None:
        return f"Experiment: {manifest.experiment.name}\nNo runs recorded yet.\n"
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT p.label,
                   COUNT(r.id) AS total_runs,
                   SUM(CASE WHEN r.status='completed' THEN 1 ELSE 0 END) AS completed_runs,
                   SUM(CASE WHEN r.status='failed' THEN 1 ELSE 0 END) AS failed_runs,
                   AVG(m.r_w_mu) AS r_w_mu_mean,
                   AVG(m.r_mu_c) AS r_mu_c_mean,
                   AVG(m.r_c_w) AS r_c_w_mean,
                   AVG(m.r_c_w_pre) AS r_c_w_pre_mean,
                   AVG(m.delta_r_c_w) AS delta_r_c_w_mean,
                   AVG(CASE WHEN qc.payload_json IS NULL THEN NULL ELSE json_extract(qc.payload_json, '$.compliance_ratio') END) AS compliance_mean
            FROM points p
            JOIN runs r ON r.point_id = p.id
            LEFT JOIN run_metrics m ON m.run_id = r.id
            LEFT JOIN questionnaires qc ON qc.run_id = r.id AND qc.questionnaire_type='discrimination_compliance_v2'
            WHERE p.experiment_id = ?
            GROUP BY p.id
            ORDER BY p.id
            """,
            (exp_id,),
        ).fetchall()
    lines = [
        f"Experiment: {manifest.experiment.name}",
        f"Database: {manifest.experiment.sqlite_path}",
        (
            "Ideology questionnaire: "
            f"{manifest.ideology_questionnaire.bank_version} "
            f"(mode={manifest.ideology_questionnaire.mode})"
        ),
        "",
    ]
    for row in rows:
        delta_part = (
            f" Δr_c_w={_fmt(row['delta_r_c_w_mean'])} (pre={_fmt(row['r_c_w_pre_mean'])})"
            if row["delta_r_c_w_mean"] is not None
            else ""
        )
        lines.append(
            f"{row['label']}: total={row['total_runs']} completed={row['completed_runs']} failed={row['failed_runs']} "
            f"r_w_mu={_fmt(row['r_w_mu_mean'])} r_mu_c={_fmt(row['r_mu_c_mean'])} r_c_w={_fmt(row['r_c_w_mean'])}"
            f"{delta_part} compliance={_fmt(row['compliance_mean'])}"
        )
    return "\n".join(lines) + "\n"


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    return f"{float(v):.3f}"
