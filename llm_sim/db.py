"""SQLite persistence for LLM simulator runs."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .manifest import (
    ExperimentPoint,
    LLMSimManifest,
    RunRecord,
    expand_points,
    expand_runs,
)
from .scheduler import ScheduledInteraction, schedule_interactions
from .state import AgentIdentity
from .text_state import (
    DirectedTrustAttitude,
    IssueStanceNarrative,
    LatentTraits,
    PersonaProfile,
    TextAgentState,
)


RUN_STATUSES = {"pending", "running", "completed", "failed"}


@dataclass(frozen=True)
class RunProgress:
    run_id: int
    point_id: int
    repetition: int
    seed: int
    status: str
    persisted_interactions: int
    expected_interactions: int
    next_interaction_index: int


@dataclass(frozen=True)
class SummaryRow:
    point_id: int
    config: int
    d_value: float
    fd_value: float
    num_issues: int
    total_runs: int
    completed_runs: int
    running_runs: int
    failed_runs: int
    pending_runs: int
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
        conn.execute("PRAGMA foreign_keys = ON")
        return conn


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def ensure_database(db: LLMSimDatabase) -> LLMSimDatabase:
    with db.connect() as conn:
        conn.executescript(
            """
            PRAGMA journal_mode=WAL;

            CREATE TABLE IF NOT EXISTS llm_experiments (
                id INTEGER PRIMARY KEY,
                manifest_hash TEXT NOT NULL UNIQUE,
                manifest_path TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT NOT NULL,
                notes TEXT NOT NULL,
                sqlite_path TEXT NOT NULL,
                status TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                response_format_version TEXT NOT NULL,
                prompt_template_version TEXT,
                prompt_template_hash TEXT,
                issue_bank_version TEXT NOT NULL,
                replay_mode TEXT NOT NULL,
                runner_version TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                manifest_content TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS llm_points (
                id INTEGER PRIMARY KEY,
                experiment_id INTEGER NOT NULL REFERENCES llm_experiments(id) ON DELETE CASCADE,
                config INTEGER NOT NULL,
                config_index INTEGER NOT NULL,
                d_index INTEGER NOT NULL,
                d_value REAL NOT NULL,
                fd_index INTEGER NOT NULL,
                fd_value REAL NOT NULL,
                num_issues INTEGER NOT NULL,
                issues_index INTEGER NOT NULL,
                repetitions INTEGER NOT NULL,
                num_discriminators INTEGER NOT NULL,
                label TEXT NOT NULL DEFAULT '',
                expected_phase TEXT NOT NULL DEFAULT '',
                UNIQUE(experiment_id, config, d_index, fd_index, num_issues)
            );

            CREATE TABLE IF NOT EXISTS llm_runs (
                id INTEGER PRIMARY KEY,
                experiment_id INTEGER NOT NULL REFERENCES llm_experiments(id) ON DELETE CASCADE,
                point_id INTEGER NOT NULL REFERENCES llm_points(id) ON DELETE CASCADE,
                repetition INTEGER NOT NULL,
                seed INTEGER NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending', 'running', 'completed', 'failed')),
                replay_mode TEXT NOT NULL,
                replay_fixture_key TEXT,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                run_seed INTEGER NOT NULL,
                expected_interactions INTEGER NOT NULL,
                started_at TEXT,
                updated_at TEXT NOT NULL,
                finished_at TEXT,
                elapsed_seconds REAL,
                error_text TEXT,
                UNIQUE(experiment_id, point_id, repetition, seed)
            );

            CREATE TABLE IF NOT EXISTS llm_agents (
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                agent_id INTEGER NOT NULL,
                group_label TEXT NOT NULL CHECK(group_label IN ('A', 'B')),
                discriminator INTEGER NOT NULL CHECK(discriminator IN (0, 1)),
                initial_stances_json TEXT,
                initial_trust_json TEXT,
                PRIMARY KEY(run_id, agent_id)
            );

            CREATE TABLE IF NOT EXISTS llm_interactions (
                id INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                interaction_index INTEGER NOT NULL,
                macro_step INTEGER NOT NULL,
                order_index INTEGER NOT NULL,
                receptor_id INTEGER NOT NULL,
                emitter_id INTEGER NOT NULL,
                issue_id TEXT NOT NULL,
                emitter_stance_label TEXT,
                emitter_stance_value REAL,
                emitter_utterance TEXT,
                receptor_stance_before REAL,
                receptor_stance_after REAL,
                trust_before REAL,
                trust_after REAL,
                receptor_reaction TEXT,
                bias_direction TEXT,
                bias_strength REAL,
                provider TEXT,
                model TEXT,
                prompt_template_version TEXT,
                prompt_template_hash TEXT,
                response_format_version TEXT,
                replay_fixture_key TEXT,
                raw_request_json TEXT,
                raw_response_json TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, interaction_index),
                UNIQUE(run_id, macro_step, order_index)
            );

            CREATE TABLE IF NOT EXISTS llm_issue_stances_final (
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                agent_id INTEGER NOT NULL,
                issue_id TEXT NOT NULL,
                stance_value REAL NOT NULL,
                stance_label TEXT,
                PRIMARY KEY(run_id, agent_id, issue_id)
            );

            CREATE TABLE IF NOT EXISTS llm_trust_final (
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                receptor_id INTEGER NOT NULL,
                emitter_id INTEGER NOT NULL,
                trust_value REAL NOT NULL,
                PRIMARY KEY(run_id, receptor_id, emitter_id)
            );

            CREATE TABLE IF NOT EXISTS llm_run_metrics (
                run_id INTEGER PRIMARY KEY REFERENCES llm_runs(id) ON DELETE CASCADE,
                metric_status TEXT NOT NULL DEFAULT 'pending',
                r_w_mu REAL,
                r_mu_c REAL,
                r_c_w REAL,
                balance_affective REAL,
                balance_ideological REAL,
                rho_json TEXT,
                eta_json TEXT,
                parties_json TEXT,
                computed_by TEXT,
                computed_at TEXT
            );

            CREATE TABLE IF NOT EXISTS llm_text_agent_personas (
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                agent_id INTEGER NOT NULL,
                group_label TEXT NOT NULL CHECK(group_label IN ('A', 'B')),
                discriminator INTEGER NOT NULL CHECK(discriminator IN (0, 1)),
                value_priorities_json TEXT NOT NULL,
                communication_style TEXT NOT NULL,
                certainty_tendency TEXT NOT NULL,
                openness_to_disagreement TEXT NOT NULL,
                self_description TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                profile_version TEXT NOT NULL,
                generation_mode TEXT NOT NULL,
                replay_path TEXT NOT NULL,
                cache_key TEXT NOT NULL DEFAULT '',
                cache_hit INTEGER NOT NULL DEFAULT 0 CHECK(cache_hit IN (0, 1)),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(run_id, agent_id)
            );

            CREATE TABLE IF NOT EXISTS llm_text_persona_cache (
                cache_key TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                profile_version TEXT NOT NULL,
                generation_mode TEXT NOT NULL,
                replay_path TEXT NOT NULL,
                persona_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS llm_text_latent_agent_traits (
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                agent_id INTEGER NOT NULL,
                archetype_label TEXT NOT NULL,
                in_group_affinity REAL NOT NULL,
                out_group_openness REAL NOT NULL,
                conviction_rigidity REAL NOT NULL,
                reasoning_responsiveness REAL NOT NULL,
                trust_plasticity REAL NOT NULL,
                expressive_style TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(run_id, agent_id)
            );

            CREATE TABLE IF NOT EXISTS llm_text_issue_stance_history (
                id INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                interaction_index INTEGER NOT NULL,
                agent_id INTEGER NOT NULL,
                issue_id TEXT NOT NULL,
                stance_label TEXT NOT NULL,
                position_summary TEXT NOT NULL,
                rationale TEXT NOT NULL,
                confidence_label TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, interaction_index, agent_id, issue_id)
            );

            CREATE TABLE IF NOT EXISTS llm_text_issue_stances_final (
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                agent_id INTEGER NOT NULL,
                issue_id TEXT NOT NULL,
                stance_label TEXT NOT NULL,
                position_summary TEXT NOT NULL,
                rationale TEXT NOT NULL,
                confidence_label TEXT NOT NULL,
                last_updated_interaction INTEGER,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(run_id, agent_id, issue_id)
            );

            CREATE TABLE IF NOT EXISTS llm_text_latent_issue_history (
                id INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                interaction_index INTEGER NOT NULL,
                agent_id INTEGER NOT NULL,
                issue_id TEXT NOT NULL,
                stance_value REAL NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, interaction_index, agent_id, issue_id)
            );

            CREATE TABLE IF NOT EXISTS llm_text_latent_issue_final (
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                agent_id INTEGER NOT NULL,
                issue_id TEXT NOT NULL,
                stance_value REAL NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(run_id, agent_id, issue_id)
            );

            CREATE TABLE IF NOT EXISTS llm_text_trust_history (
                id INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                interaction_index INTEGER NOT NULL,
                receptor_id INTEGER NOT NULL,
                emitter_id INTEGER NOT NULL,
                trust_attitude_label TEXT NOT NULL,
                trust_rationale TEXT NOT NULL,
                confidence_label TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, interaction_index, receptor_id, emitter_id)
            );

            CREATE TABLE IF NOT EXISTS llm_text_trust_final (
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                receptor_id INTEGER NOT NULL,
                emitter_id INTEGER NOT NULL,
                trust_attitude_label TEXT NOT NULL,
                trust_rationale TEXT NOT NULL,
                confidence_label TEXT NOT NULL,
                last_updated_interaction INTEGER,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(run_id, receptor_id, emitter_id)
            );

            CREATE TABLE IF NOT EXISTS llm_text_latent_trust_history (
                id INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                interaction_index INTEGER NOT NULL,
                receptor_id INTEGER NOT NULL,
                emitter_id INTEGER NOT NULL,
                trust_value REAL NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, interaction_index, receptor_id, emitter_id)
            );

            CREATE TABLE IF NOT EXISTS llm_text_latent_trust_final (
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                receptor_id INTEGER NOT NULL,
                emitter_id INTEGER NOT NULL,
                trust_value REAL NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(run_id, receptor_id, emitter_id)
            );

            CREATE TABLE IF NOT EXISTS llm_text_interactions (
                id INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                interaction_index INTEGER NOT NULL,
                macro_step INTEGER NOT NULL,
                order_index INTEGER NOT NULL,
                receptor_id INTEGER NOT NULL,
                emitter_id INTEGER NOT NULL,
                issue_id TEXT NOT NULL,
                emitter_stance_label TEXT,
                emitter_confidence_label TEXT,
                emitter_position_summary TEXT,
                emitter_utterance TEXT,
                receptor_stance_label_before TEXT,
                receptor_stance_label_after TEXT,
                trust_attitude_before TEXT,
                trust_attitude_after TEXT,
                stance_update_direction TEXT,
                trust_update_direction TEXT,
                policy_application_label TEXT,
                policy_direction TEXT,
                policy_strength REAL,
                memory_summary TEXT,
                provider TEXT,
                model TEXT,
                prompt_template_version TEXT,
                prompt_template_hash TEXT,
                response_format_version TEXT,
                replay_mode TEXT,
                replay_fixture_key TEXT,
                raw_request_json TEXT,
                raw_response_json TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, interaction_index),
                UNIQUE(run_id, macro_step, order_index)
            );

            CREATE TABLE IF NOT EXISTS llm_text_run_checkpoints (
                run_id INTEGER PRIMARY KEY REFERENCES llm_runs(id) ON DELETE CASCADE,
                interaction_index INTEGER NOT NULL,
                state_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS llm_text_projection_sources (
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                projection_method TEXT NOT NULL,
                projection_version TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                replay_mode TEXT NOT NULL,
                replay_path TEXT NOT NULL,
                source_state_hash TEXT,
                created_at TEXT NOT NULL,
                PRIMARY KEY(run_id, projection_method, projection_version)
            );

            CREATE TABLE IF NOT EXISTS llm_text_projection_metrics (
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                projection_role TEXT NOT NULL,
                projection_method TEXT NOT NULL,
                projection_version TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                replay_mode TEXT NOT NULL,
                replay_path TEXT NOT NULL,
                r_w_mu REAL NOT NULL,
                r_mu_c REAL NOT NULL,
                r_c_w REAL NOT NULL,
                source_state_hash TEXT,
                computed_at TEXT NOT NULL,
                PRIMARY KEY(run_id, projection_role, projection_method, projection_version)
            );

            CREATE TABLE IF NOT EXISTS llm_text_projection_cache (
                cache_key TEXT PRIMARY KEY,
                projection_method TEXT NOT NULL,
                projection_version TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                replay_mode TEXT NOT NULL,
                replay_path TEXT NOT NULL,
                source_state_hash TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS llm_deferred_jobs (
                run_id INTEGER NOT NULL REFERENCES llm_runs(id) ON DELETE CASCADE,
                job_type TEXT NOT NULL,
                status TEXT NOT NULL,
                details TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                PRIMARY KEY(run_id, job_type)
            );

            CREATE TABLE IF NOT EXISTS llm_text_metric_diagnostics (
                run_id INTEGER PRIMARY KEY REFERENCES llm_runs(id) ON DELETE CASCADE,
                latent_r_w_mu REAL NOT NULL,
                latent_r_mu_c REAL NOT NULL,
                latent_r_c_w REAL NOT NULL,
                projected_r_w_mu REAL,
                projected_r_mu_c REAL,
                projected_r_c_w REAL,
                max_abs_gap REAL,
                status TEXT NOT NULL,
                computed_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_llm_points_experiment ON llm_points (experiment_id);
            CREATE INDEX IF NOT EXISTS idx_llm_runs_experiment_status ON llm_runs (experiment_id, status);
            CREATE INDEX IF NOT EXISTS idx_llm_runs_point ON llm_runs (point_id);
            CREATE INDEX IF NOT EXISTS idx_llm_interactions_run ON llm_interactions (run_id, interaction_index);
            CREATE INDEX IF NOT EXISTS idx_llm_text_interactions_run
                ON llm_text_interactions (run_id, interaction_index);
            CREATE INDEX IF NOT EXISTS idx_llm_text_stances_final_run
                ON llm_text_issue_stances_final (run_id, agent_id, issue_id);
            CREATE INDEX IF NOT EXISTS idx_llm_text_trust_final_run
                ON llm_text_trust_final (run_id, receptor_id, emitter_id);

            CREATE VIEW IF NOT EXISTS llm_point_metrics AS
            SELECT
                p.experiment_id,
                p.id AS point_id,
                p.config,
                p.d_value,
                p.fd_value,
                p.num_issues,
                COUNT(
                    CASE
                        WHEN r.status = 'completed' AND m.metric_status = 'completed'
                        THEN 1
                    END
                ) AS completed_runs,
                AVG(
                    CASE
                        WHEN r.status = 'completed' AND m.metric_status = 'completed'
                        THEN m.r_w_mu
                    END
                ) AS r_w_mu_mean,
                AVG(
                    CASE
                        WHEN r.status = 'completed' AND m.metric_status = 'completed'
                        THEN m.r_mu_c
                    END
                ) AS r_mu_c_mean,
                AVG(
                    CASE
                        WHEN r.status = 'completed' AND m.metric_status = 'completed'
                        THEN m.r_c_w
                    END
                ) AS r_c_w_mean
            FROM llm_points p
            LEFT JOIN llm_runs r ON r.point_id = p.id
            LEFT JOIN llm_run_metrics m ON m.run_id = r.id
            GROUP BY p.id;
            """
        )
        _ensure_column(conn, "llm_points", "label", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "llm_points", "expected_phase", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "llm_text_interactions", "stance_update_direction", "TEXT")
        _ensure_column(conn, "llm_text_interactions", "trust_update_direction", "TEXT")
        _ensure_column(conn, "llm_text_interactions", "policy_application_label", "TEXT")
        _ensure_column(conn, "llm_text_interactions", "policy_direction", "TEXT")
        _ensure_column(conn, "llm_text_interactions", "policy_strength", "REAL")
        _ensure_column(conn, "llm_text_agent_personas", "cache_key", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "llm_text_agent_personas", "cache_hit", "INTEGER NOT NULL DEFAULT 0 CHECK(cache_hit IN (0, 1))")
    return db


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    columns = {str(row["name"]) for row in conn.execute(f"PRAGMA table_info({table})")}
    if column not in columns:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def upsert_experiment(db: LLMSimDatabase, manifest: LLMSimManifest, status: str) -> int:
    timestamp = utc_now()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO llm_experiments (
                manifest_hash, manifest_path, name, description, notes, sqlite_path,
                status, provider, model, response_format_version, prompt_template_version,
                prompt_template_hash, issue_bank_version, replay_mode, runner_version,
                started_at, finished_at, manifest_content
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
            ON CONFLICT(manifest_hash) DO UPDATE SET
                manifest_path = excluded.manifest_path,
                name = excluded.name,
                description = excluded.description,
                notes = excluded.notes,
                sqlite_path = excluded.sqlite_path,
                status = excluded.status,
                provider = excluded.provider,
                model = excluded.model,
                response_format_version = excluded.response_format_version,
                issue_bank_version = excluded.issue_bank_version,
                replay_mode = excluded.replay_mode,
                manifest_content = excluded.manifest_content,
                finished_at = CASE
                    WHEN excluded.status IN ('completed', 'failed') THEN excluded.started_at
                    ELSE NULL
                END
            """,
            (
                manifest.manifest_hash,
                manifest.path,
                manifest.experiment.name,
                manifest.experiment.description,
                manifest.experiment.notes,
                manifest.experiment.sqlite_path,
                status,
                manifest.llm.provider,
                manifest.llm.model,
                manifest.llm.response_format_version,
                None,
                None,
                manifest.issues.bank_version,
                manifest.runtime.replay_mode,
                "0.1.0",
                timestamp,
                manifest.raw_content,
            ),
        )
        row = conn.execute(
            "SELECT id FROM llm_experiments WHERE manifest_hash = ?",
            (manifest.manifest_hash,),
        ).fetchone()
    return int(row["id"])


def set_experiment_status(db: LLMSimDatabase, experiment_id: int, status: str) -> None:
    finished_at = utc_now() if status in {"completed", "failed"} else None
    with db.connect() as conn:
        conn.execute(
            "UPDATE llm_experiments SET status = ?, finished_at = ? WHERE id = ?",
            (status, finished_at, experiment_id),
        )


def upsert_points(db: LLMSimDatabase, experiment_id: int, points: Iterable[ExperimentPoint]) -> None:
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_points (
                experiment_id, config, config_index, d_index, d_value, fd_index,
                fd_value, num_issues, issues_index, repetitions, num_discriminators,
                label, expected_phase
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(experiment_id, config, d_index, fd_index, num_issues) DO UPDATE SET
                config_index = excluded.config_index,
                d_value = excluded.d_value,
                fd_value = excluded.fd_value,
                issues_index = excluded.issues_index,
                repetitions = excluded.repetitions,
                num_discriminators = excluded.num_discriminators,
                label = excluded.label,
                expected_phase = excluded.expected_phase
            """,
            [
                (
                    experiment_id,
                    point.config,
                    point.config_index,
                    point.d_index,
                    point.d_value,
                    point.fd_index,
                    point.fd_value,
                    point.num_issues,
                    point.issues_index,
                    point.repetitions,
                    point.num_discriminators,
                    point.label,
                    point.expected_phase,
                )
                for point in points
            ],
        )


def load_point_ids(db: LLMSimDatabase, experiment_id: int) -> dict[tuple[int, int, int, int], int]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT id, config, d_index, fd_index, num_issues
            FROM llm_points
            WHERE experiment_id = ?
            """,
            (experiment_id,),
        ).fetchall()
    return {
        (int(row["config"]), int(row["d_index"]), int(row["fd_index"]), int(row["num_issues"])): int(row["id"])
        for row in rows
    }


def register_manifest(db: LLMSimDatabase, manifest: LLMSimManifest, *, status: str) -> int:
    ensure_database(db)
    experiment_id = upsert_experiment(db, manifest, status)
    points = expand_points(manifest)
    upsert_points(db, experiment_id, points)
    return experiment_id


def expected_interaction_count(manifest: LLMSimManifest) -> int:
    return (
        manifest.population.interaction_steps
        * manifest.population.num_agents
        * (manifest.population.num_agents - 1)
    )


def _point_id_for_run(point_ids: dict[tuple[int, int, int, int], int], run: RunRecord) -> int:
    return point_ids[(run.point.config, run.point.d_index, run.point.fd_index, run.point.num_issues)]


def upsert_planned_runs(db: LLMSimDatabase, manifest: LLMSimManifest, experiment_id: int) -> None:
    point_ids = load_point_ids(db, experiment_id)
    timestamp = utc_now()
    expected = expected_interaction_count(manifest)
    run_rows = []
    for run in expand_runs(manifest):
        run_rows.append(
            (
                experiment_id,
                _point_id_for_run(point_ids, run),
                run.repetition,
                run.seed,
                "pending",
                manifest.runtime.replay_mode,
                None,
                manifest.llm.provider,
                manifest.llm.model,
                run.seed,
                expected,
                timestamp,
            )
        )
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_runs (
                experiment_id, point_id, repetition, seed, status, replay_mode,
                replay_fixture_key, provider, model, run_seed, expected_interactions, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(experiment_id, point_id, repetition, seed) DO UPDATE SET
                provider = excluded.provider,
                model = excluded.model,
                expected_interactions = excluded.expected_interactions,
                updated_at = excluded.updated_at
            """,
            run_rows,
        )
        conn.executemany(
            """
            INSERT OR IGNORE INTO llm_run_metrics (run_id, metric_status)
            SELECT id, 'pending'
            FROM llm_runs
            WHERE experiment_id = ? AND point_id = ? AND repetition = ? AND seed = ?
            """,
            [(experiment_id, row[1], row[2], row[3]) for row in run_rows],
        )


def assert_replay_mode_compatible(db: LLMSimDatabase, experiment_id: int, replay_mode: str) -> None:
    with db.connect() as conn:
        row = conn.execute(
            """
            SELECT replay_mode
            FROM llm_runs
            WHERE experiment_id = ?
            LIMIT 1
            """,
            (experiment_id,),
        ).fetchone()
    if row is not None and row["replay_mode"] != replay_mode:
        raise ValueError(
            "Existing LLM runs use replay_mode "
            f"{row['replay_mode']!r}; manifest requested {replay_mode!r}."
        )


def assert_text_modes_compatible(db: LLMSimDatabase, experiment_id: int, manifest: LLMSimManifest) -> None:
    """Reject text resume attempts that would mix provider/replay source modes."""

    with db.connect() as conn:
        persona_rows = conn.execute(
            """
            SELECT DISTINCT
                p.provider, p.model, p.profile_version, p.generation_mode, p.replay_path
            FROM llm_text_agent_personas p
            JOIN llm_runs r ON r.id = p.run_id
            WHERE r.experiment_id = ?
            """,
            (experiment_id,),
        ).fetchall()
        interaction_rows = conn.execute(
            """
            SELECT DISTINCT i.provider, i.model, i.replay_mode
            FROM llm_text_interactions i
            JOIN llm_runs r ON r.id = i.run_id
            WHERE r.experiment_id = ?
              AND (i.provider IS NOT NULL OR i.model IS NOT NULL OR i.replay_mode IS NOT NULL)
            """,
            (experiment_id,),
        ).fetchall()
        projection_rows = conn.execute(
            """
            SELECT DISTINCT
                p.projection_method, p.projection_version, p.provider, p.model,
                p.replay_mode, p.replay_path
            FROM llm_text_projection_sources p
            JOIN llm_runs r ON r.id = p.run_id
            WHERE r.experiment_id = ?
            """,
            (experiment_id,),
        ).fetchall()

    expected_persona = (
        manifest.text_persona.provider,
        manifest.text_persona.model,
        manifest.text_persona.profile_version,
        manifest.text_persona.generation_mode,
        manifest.text_persona.replay_path,
    )
    for row in persona_rows:
        actual = (
            row["provider"],
            row["model"],
            row["profile_version"],
            row["generation_mode"],
            row["replay_path"],
        )
        if actual != expected_persona:
            raise ValueError(
                "Existing text personas use provider/replay settings "
                f"{actual!r}; manifest requested {expected_persona!r}."
            )

    expected_interaction = (manifest.llm.provider, manifest.llm.model, manifest.runtime.replay_mode)
    for row in interaction_rows:
        actual = (row["provider"], row["model"], row["replay_mode"])
        if actual != expected_interaction:
            raise ValueError(
                "Existing text interactions use provider/replay settings "
                f"{actual!r}; manifest requested {expected_interaction!r}."
            )

    expected_projection = (
        manifest.projection.method,
        manifest.projection.version,
        manifest.projection.provider,
        manifest.projection.model,
        manifest.projection.replay_mode,
        manifest.projection.replay_path,
    )
    expected_projections = {expected_projection}
    if manifest.secondary_projection is not None:
        expected_projections.add(
            (
                manifest.secondary_projection.method,
                manifest.secondary_projection.version,
                manifest.secondary_projection.provider,
                manifest.secondary_projection.model,
                manifest.secondary_projection.replay_mode,
                manifest.secondary_projection.replay_path,
            )
        )
    for row in projection_rows:
        actual = (
            row["projection_method"],
            row["projection_version"],
            row["provider"],
            row["model"],
            row["replay_mode"],
            row["replay_path"],
        )
        if actual not in expected_projections:
            raise ValueError(
                "Existing text projection source metadata uses settings "
                f"{actual!r}; manifest requested one of {sorted(expected_projections)!r}."
            )


def set_run_status(
    db: LLMSimDatabase,
    run_id: int,
    status: str,
    *,
    error_text: str | None = None,
    elapsed_seconds: float | None = None,
) -> None:
    if status not in RUN_STATUSES:
        raise ValueError(f"unsupported run status {status!r}")
    timestamp = utc_now()
    started_at = timestamp if status == "running" else None
    finished_at = timestamp if status in {"completed", "failed"} else None
    with db.connect() as conn:
        conn.execute(
            """
            UPDATE llm_runs
            SET status = ?,
                started_at = COALESCE(started_at, ?),
                updated_at = ?,
                finished_at = ?,
                elapsed_seconds = COALESCE(?, elapsed_seconds),
                error_text = ?
            WHERE id = ?
            """,
            (status, started_at, timestamp, finished_at, elapsed_seconds, error_text, run_id),
        )


def interaction_schedule_for_run(manifest: LLMSimManifest, run: RunRecord) -> list[ScheduledInteraction]:
    agent_ids = list(range(1, manifest.population.num_agents + 1))
    issue_ids = [f"issue_{index}" for index in range(1, run.point.num_issues + 1)]
    return schedule_interactions(
        agent_ids=agent_ids,
        issue_ids=issue_ids,
        macro_steps=manifest.population.interaction_steps,
        seed=run.seed,
    )


def record_interaction_boundary(
    db: LLMSimDatabase,
    run_id: int,
    interaction_index: int,
    interaction: ScheduledInteraction,
    *,
    payload: dict[str, Any] | None = None,
) -> None:
    payload = dict(payload or {})
    timestamp = utc_now()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO llm_interactions (
                run_id, interaction_index, macro_step, order_index, receptor_id,
                emitter_id, issue_id, emitter_stance_label, emitter_stance_value,
                emitter_utterance, receptor_stance_before, receptor_stance_after,
                trust_before, trust_after, receptor_reaction, bias_direction,
                bias_strength, provider, model, prompt_template_version,
                prompt_template_hash, response_format_version, replay_fixture_key,
                raw_request_json, raw_response_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, interaction_index) DO UPDATE SET
                macro_step = excluded.macro_step,
                order_index = excluded.order_index,
                receptor_id = excluded.receptor_id,
                emitter_id = excluded.emitter_id,
                issue_id = excluded.issue_id,
                raw_request_json = excluded.raw_request_json,
                raw_response_json = excluded.raw_response_json
            """,
            (
                run_id,
                interaction_index,
                interaction.macro_step,
                interaction.order_index,
                interaction.receptor_id,
                interaction.emitter_id,
                interaction.issue_id,
                payload.get("emitter_stance_label"),
                payload.get("emitter_stance_value"),
                payload.get("emitter_utterance"),
                payload.get("receptor_stance_before"),
                payload.get("receptor_stance_after"),
                payload.get("trust_before"),
                payload.get("trust_after"),
                payload.get("receptor_reaction"),
                payload.get("bias_direction"),
                payload.get("bias_strength"),
                payload.get("provider"),
                payload.get("model"),
                payload.get("prompt_template_version"),
                payload.get("prompt_template_hash"),
                payload.get("response_format_version"),
                payload.get("replay_fixture_key"),
                _json_or_none(payload.get("raw_request")),
                _json_or_none(payload.get("raw_response")),
                timestamp,
            ),
        )


def store_final_issue_stances(
    db: LLMSimDatabase,
    run_id: int,
    rows: Iterable[tuple[int, str, float, str | None]],
) -> None:
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_issue_stances_final (run_id, agent_id, issue_id, stance_value, stance_label)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(run_id, agent_id, issue_id) DO UPDATE SET
                stance_value = excluded.stance_value,
                stance_label = excluded.stance_label
            """,
            [(run_id, agent_id, issue_id, stance_value, stance_label) for agent_id, issue_id, stance_value, stance_label in rows],
        )


def store_agents(
    db: LLMSimDatabase,
    run_id: int,
    rows: Iterable[tuple[int, str, bool, dict[str, Any], dict[int, float]]],
) -> None:
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_agents (
                run_id, agent_id, group_label, discriminator,
                initial_stances_json, initial_trust_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, agent_id) DO UPDATE SET
                group_label = excluded.group_label,
                discriminator = excluded.discriminator,
                initial_stances_json = excluded.initial_stances_json,
                initial_trust_json = excluded.initial_trust_json
            """,
            [
                (
                    run_id,
                    agent_id,
                    group_label,
                    1 if discriminator else 0,
                    json.dumps(initial_stances, sort_keys=True),
                    json.dumps(initial_trust, sort_keys=True),
                )
                for agent_id, group_label, discriminator, initial_stances, initial_trust in rows
            ],
        )


def store_final_trust(
    db: LLMSimDatabase,
    run_id: int,
    rows: Iterable[tuple[int, int, float]],
) -> None:
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_trust_final (run_id, receptor_id, emitter_id, trust_value)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(run_id, receptor_id, emitter_id) DO UPDATE SET
                trust_value = excluded.trust_value
            """,
            [(run_id, receptor_id, emitter_id, trust_value) for receptor_id, emitter_id, trust_value in rows],
        )


def store_text_agent_personas(
    db: LLMSimDatabase,
    run_id: int,
    agents: Iterable[TextAgentState],
    *,
    provider: str,
    model: str,
    profile_version: str,
    generation_mode: str,
    replay_path: str = "",
    cache_keys: dict[int, str] | None = None,
    cache_hits: dict[int, bool] | None = None,
) -> None:
    timestamp = utc_now()
    cache_keys = cache_keys or {}
    cache_hits = cache_hits or {}
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_text_agent_personas (
                run_id, agent_id, group_label, discriminator, value_priorities_json,
                communication_style, certainty_tendency, openness_to_disagreement,
                self_description, provider, model, profile_version, generation_mode,
                replay_path, cache_key, cache_hit, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, agent_id) DO UPDATE SET
                group_label = excluded.group_label,
                discriminator = excluded.discriminator,
                value_priorities_json = excluded.value_priorities_json,
                communication_style = excluded.communication_style,
                certainty_tendency = excluded.certainty_tendency,
                openness_to_disagreement = excluded.openness_to_disagreement,
                self_description = excluded.self_description,
                provider = excluded.provider,
                model = excluded.model,
                profile_version = excluded.profile_version,
                generation_mode = excluded.generation_mode,
                replay_path = excluded.replay_path,
                cache_key = excluded.cache_key,
                cache_hit = excluded.cache_hit,
                updated_at = excluded.updated_at
            """,
            [
                (
                    run_id,
                    agent.agent_id,
                    agent.group,
                    1 if agent.discriminator else 0,
                    json.dumps(list(agent.persona.value_priorities), sort_keys=True),
                    agent.persona.communication_style,
                    agent.persona.certainty_tendency,
                    agent.persona.openness_to_disagreement,
                    agent.persona.self_description,
                    provider,
                    model,
                    profile_version,
                    generation_mode,
                    replay_path,
                    cache_keys.get(agent.agent_id, ""),
                    1 if cache_hits.get(agent.agent_id, False) else 0,
                    timestamp,
                    timestamp,
                )
                for agent in agents
            ],
        )


def load_persona_cache_entry(db: LLMSimDatabase, cache_key: str) -> PersonaProfile | None:
    with db.connect() as conn:
        row = conn.execute(
            """
            SELECT persona_json
            FROM llm_text_persona_cache
            WHERE cache_key = ?
            """,
            (cache_key,),
        ).fetchone()
    if row is None:
        return None
    payload = json.loads(str(row["persona_json"]))
    return PersonaProfile(
        value_priorities=tuple(str(item) for item in payload["value_priorities"]),
        communication_style=str(payload["communication_style"]),
        certainty_tendency=str(payload["certainty_tendency"]),
        openness_to_disagreement=str(payload["openness_to_disagreement"]),
        self_description=str(payload["self_description"]),
    )


def store_persona_cache_entry(
    db: LLMSimDatabase,
    cache_key: str,
    persona: PersonaProfile,
    *,
    provider: str,
    model: str,
    profile_version: str,
    generation_mode: str,
    replay_path: str,
) -> None:
    timestamp = utc_now()
    payload = json.dumps(
        {
            "value_priorities": list(persona.value_priorities),
            "communication_style": persona.communication_style,
            "certainty_tendency": persona.certainty_tendency,
            "openness_to_disagreement": persona.openness_to_disagreement,
            "self_description": persona.self_description,
        },
        sort_keys=True,
    )
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO llm_text_persona_cache (
                cache_key, provider, model, profile_version, generation_mode,
                replay_path, persona_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                provider = excluded.provider,
                model = excluded.model,
                profile_version = excluded.profile_version,
                generation_mode = excluded.generation_mode,
                replay_path = excluded.replay_path,
                persona_json = excluded.persona_json,
                updated_at = excluded.updated_at
            """,
            (
                cache_key,
                provider,
                model,
                profile_version,
                generation_mode,
                replay_path,
                payload,
                timestamp,
                timestamp,
            ),
        )


def store_text_latent_traits(
    db: LLMSimDatabase,
    run_id: int,
    rows: Iterable[tuple[int, LatentTraits]],
) -> None:
    timestamp = utc_now()
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_text_latent_agent_traits (
                run_id, agent_id, archetype_label, in_group_affinity, out_group_openness,
                conviction_rigidity, reasoning_responsiveness, trust_plasticity,
                expressive_style, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, agent_id) DO UPDATE SET
                archetype_label = excluded.archetype_label,
                in_group_affinity = excluded.in_group_affinity,
                out_group_openness = excluded.out_group_openness,
                conviction_rigidity = excluded.conviction_rigidity,
                reasoning_responsiveness = excluded.reasoning_responsiveness,
                trust_plasticity = excluded.trust_plasticity,
                expressive_style = excluded.expressive_style,
                updated_at = excluded.updated_at
            """,
            [
                (
                    run_id,
                    agent_id,
                    traits.archetype_label,
                    traits.in_group_affinity,
                    traits.out_group_openness,
                    traits.conviction_rigidity,
                    traits.reasoning_responsiveness,
                    traits.trust_plasticity,
                    traits.expressive_style,
                    timestamp,
                    timestamp,
                )
                for agent_id, traits in rows
            ],
        )


def store_text_issue_stance_history(
    db: LLMSimDatabase,
    run_id: int,
    rows: Iterable[tuple[int, int, IssueStanceNarrative, str]],
) -> None:
    timestamp = utc_now()
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_text_issue_stance_history (
                run_id, interaction_index, agent_id, issue_id, stance_label,
                position_summary, rationale, confidence_label, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, interaction_index, agent_id, issue_id) DO UPDATE SET
                stance_label = excluded.stance_label,
                position_summary = excluded.position_summary,
                rationale = excluded.rationale,
                confidence_label = excluded.confidence_label,
                source = excluded.source
            """,
            [
                (
                    run_id,
                    interaction_index,
                    agent_id,
                    stance.issue_id,
                    stance.stance_label,
                    stance.position_summary,
                    stance.rationale,
                    stance.confidence_label,
                    source,
                    timestamp,
                )
                for interaction_index, agent_id, stance, source in rows
            ],
        )


def store_text_latent_issue_history(
    db: LLMSimDatabase,
    run_id: int,
    rows: Iterable[tuple[int, int, str, float, str]],
) -> None:
    timestamp = utc_now()
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_text_latent_issue_history (
                run_id, interaction_index, agent_id, issue_id, stance_value, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, interaction_index, agent_id, issue_id) DO UPDATE SET
                stance_value = excluded.stance_value,
                source = excluded.source
            """,
            [(run_id, interaction_index, agent_id, issue_id, stance_value, source, timestamp) for interaction_index, agent_id, issue_id, stance_value, source in rows],
        )


def store_final_text_issue_stances(
    db: LLMSimDatabase,
    run_id: int,
    rows: Iterable[tuple[int, IssueStanceNarrative]],
) -> None:
    timestamp = utc_now()
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_text_issue_stances_final (
                run_id, agent_id, issue_id, stance_label, position_summary, rationale,
                confidence_label, last_updated_interaction, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, agent_id, issue_id) DO UPDATE SET
                stance_label = excluded.stance_label,
                position_summary = excluded.position_summary,
                rationale = excluded.rationale,
                confidence_label = excluded.confidence_label,
                last_updated_interaction = excluded.last_updated_interaction,
                updated_at = excluded.updated_at
            """,
            [
                (
                    run_id,
                    agent_id,
                    stance.issue_id,
                    stance.stance_label,
                    stance.position_summary,
                    stance.rationale,
                    stance.confidence_label,
                    stance.last_updated_interaction,
                    timestamp,
                )
                for agent_id, stance in rows
            ],
        )


def store_final_text_latent_issue_stances(
    db: LLMSimDatabase,
    run_id: int,
    rows: Iterable[tuple[int, str, float]],
) -> None:
    timestamp = utc_now()
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_text_latent_issue_final (
                run_id, agent_id, issue_id, stance_value, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(run_id, agent_id, issue_id) DO UPDATE SET
                stance_value = excluded.stance_value,
                updated_at = excluded.updated_at
            """,
            [(run_id, agent_id, issue_id, stance_value, timestamp) for agent_id, issue_id, stance_value in rows],
        )


def store_text_trust_history(
    db: LLMSimDatabase,
    run_id: int,
    rows: Iterable[tuple[int, DirectedTrustAttitude, str]],
) -> None:
    timestamp = utc_now()
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_text_trust_history (
                run_id, interaction_index, receptor_id, emitter_id, trust_attitude_label,
                trust_rationale, confidence_label, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, interaction_index, receptor_id, emitter_id) DO UPDATE SET
                trust_attitude_label = excluded.trust_attitude_label,
                trust_rationale = excluded.trust_rationale,
                confidence_label = excluded.confidence_label,
                source = excluded.source
            """,
            [
                (
                    run_id,
                    interaction_index,
                    trust.receptor_id,
                    trust.emitter_id,
                    trust.trust_attitude_label,
                    trust.trust_rationale,
                    trust.confidence_label,
                    source,
                    timestamp,
                )
                for interaction_index, trust, source in rows
            ],
        )


def store_text_latent_trust_history(
    db: LLMSimDatabase,
    run_id: int,
    rows: Iterable[tuple[int, int, int, float, str]],
) -> None:
    timestamp = utc_now()
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_text_latent_trust_history (
                run_id, interaction_index, receptor_id, emitter_id, trust_value, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, interaction_index, receptor_id, emitter_id) DO UPDATE SET
                trust_value = excluded.trust_value,
                source = excluded.source
            """,
            [(run_id, interaction_index, receptor_id, emitter_id, trust_value, source, timestamp) for interaction_index, receptor_id, emitter_id, trust_value, source in rows],
        )


def store_final_text_trust(
    db: LLMSimDatabase,
    run_id: int,
    rows: Iterable[DirectedTrustAttitude],
) -> None:
    timestamp = utc_now()
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_text_trust_final (
                run_id, receptor_id, emitter_id, trust_attitude_label, trust_rationale,
                confidence_label, last_updated_interaction, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, receptor_id, emitter_id) DO UPDATE SET
                trust_attitude_label = excluded.trust_attitude_label,
                trust_rationale = excluded.trust_rationale,
                confidence_label = excluded.confidence_label,
                last_updated_interaction = excluded.last_updated_interaction,
                updated_at = excluded.updated_at
            """,
            [
                (
                    run_id,
                    trust.receptor_id,
                    trust.emitter_id,
                    trust.trust_attitude_label,
                    trust.trust_rationale,
                    trust.confidence_label,
                    trust.last_updated_interaction,
                    timestamp,
                )
                for trust in rows
            ],
        )


def store_final_text_latent_trust(
    db: LLMSimDatabase,
    run_id: int,
    rows: Iterable[tuple[int, int, float]],
) -> None:
    timestamp = utc_now()
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_text_latent_trust_final (
                run_id, receptor_id, emitter_id, trust_value, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(run_id, receptor_id, emitter_id) DO UPDATE SET
                trust_value = excluded.trust_value,
                updated_at = excluded.updated_at
            """,
            [(run_id, receptor_id, emitter_id, trust_value, timestamp) for receptor_id, emitter_id, trust_value in rows],
        )


def record_text_interaction_boundary(
    db: LLMSimDatabase,
    run_id: int,
    interaction_index: int,
    interaction: ScheduledInteraction,
    *,
    payload: dict[str, Any] | None = None,
) -> None:
    payload = dict(payload or {})
    timestamp = utc_now()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO llm_text_interactions (
                run_id, interaction_index, macro_step, order_index, receptor_id,
                emitter_id, issue_id, emitter_stance_label, emitter_confidence_label,
                emitter_position_summary, emitter_utterance, receptor_stance_label_before,
                receptor_stance_label_after, trust_attitude_before, trust_attitude_after,
                stance_update_direction, trust_update_direction, policy_application_label,
                policy_direction, policy_strength, memory_summary, provider, model,
                prompt_template_version, prompt_template_hash, response_format_version,
                replay_mode, replay_fixture_key, raw_request_json, raw_response_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, interaction_index) DO UPDATE SET
                macro_step = excluded.macro_step,
                order_index = excluded.order_index,
                receptor_id = excluded.receptor_id,
                emitter_id = excluded.emitter_id,
                issue_id = excluded.issue_id,
                raw_request_json = excluded.raw_request_json,
                raw_response_json = excluded.raw_response_json
            """,
            (
                run_id,
                interaction_index,
                interaction.macro_step,
                interaction.order_index,
                interaction.receptor_id,
                interaction.emitter_id,
                interaction.issue_id,
                payload.get("emitter_stance_label"),
                payload.get("emitter_confidence_label"),
                payload.get("emitter_position_summary"),
                payload.get("emitter_utterance"),
                payload.get("receptor_stance_label_before"),
                payload.get("receptor_stance_label_after"),
                payload.get("trust_attitude_before"),
                payload.get("trust_attitude_after"),
                payload.get("stance_update_direction"),
                payload.get("trust_update_direction"),
                payload.get("policy_application_label"),
                payload.get("policy_direction"),
                payload.get("policy_strength"),
                payload.get("memory_summary"),
                payload.get("provider"),
                payload.get("model"),
                payload.get("prompt_template_version"),
                payload.get("prompt_template_hash"),
                payload.get("response_format_version"),
                payload.get("replay_mode"),
                payload.get("replay_fixture_key"),
                _json_or_none(payload.get("raw_request")),
                _json_or_none(payload.get("raw_response")),
                timestamp,
            ),
        )


def record_text_interaction_boundaries(
    db: LLMSimDatabase,
    run_id: int,
    rows: Iterable[tuple[ScheduledInteraction, dict[str, Any]]],
) -> None:
    timestamp = utc_now()
    payload_rows = list(rows)
    with db.connect() as conn:
        conn.executemany(
            """
            INSERT INTO llm_text_interactions (
                run_id, interaction_index, macro_step, order_index, receptor_id,
                emitter_id, issue_id, emitter_stance_label, emitter_confidence_label,
                emitter_position_summary, emitter_utterance, receptor_stance_label_before,
                receptor_stance_label_after, trust_attitude_before, trust_attitude_after,
                stance_update_direction, trust_update_direction, policy_application_label,
                policy_direction, policy_strength, memory_summary, provider, model,
                prompt_template_version, prompt_template_hash, response_format_version,
                replay_mode, replay_fixture_key, raw_request_json, raw_response_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, interaction_index) DO UPDATE SET
                macro_step = excluded.macro_step,
                order_index = excluded.order_index,
                receptor_id = excluded.receptor_id,
                emitter_id = excluded.emitter_id,
                issue_id = excluded.issue_id,
                raw_request_json = excluded.raw_request_json,
                raw_response_json = excluded.raw_response_json
            """,
            [
                (
                    run_id,
                    int(payload["interaction_index"]),
                    interaction.macro_step,
                    interaction.order_index,
                    interaction.receptor_id,
                    interaction.emitter_id,
                    interaction.issue_id,
                    payload.get("emitter_stance_label"),
                    payload.get("emitter_confidence_label"),
                    payload.get("emitter_position_summary"),
                    payload.get("emitter_utterance"),
                    payload.get("receptor_stance_label_before"),
                    payload.get("receptor_stance_label_after"),
                    payload.get("trust_attitude_before"),
                    payload.get("trust_attitude_after"),
                    payload.get("stance_update_direction"),
                    payload.get("trust_update_direction"),
                    payload.get("policy_application_label"),
                    payload.get("policy_direction"),
                    payload.get("policy_strength"),
                    payload.get("memory_summary"),
                    payload.get("provider"),
                    payload.get("model"),
                    payload.get("prompt_template_version"),
                    payload.get("prompt_template_hash"),
                    payload.get("response_format_version"),
                    payload.get("replay_mode"),
                    payload.get("replay_fixture_key"),
                    _json_or_none(payload.get("raw_request")),
                    _json_or_none(payload.get("raw_response")),
                    timestamp,
                )
                for interaction, payload in payload_rows
            ],
        )


def store_text_projection_source(
    db: LLMSimDatabase,
    run_id: int,
    *,
    projection_method: str,
    projection_version: str,
    provider: str,
    model: str,
    replay_mode: str,
    replay_path: str = "",
    source_state_hash: str | None = None,
) -> None:
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO llm_text_projection_sources (
                run_id, projection_method, projection_version, provider, model,
                replay_mode, replay_path, source_state_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, projection_method, projection_version) DO UPDATE SET
                provider = excluded.provider,
                model = excluded.model,
                replay_mode = excluded.replay_mode,
                replay_path = excluded.replay_path,
                source_state_hash = excluded.source_state_hash,
                created_at = excluded.created_at
            """,
            (
                run_id,
                projection_method,
                projection_version,
                provider,
                model,
                replay_mode,
                replay_path,
                source_state_hash,
                utc_now(),
            ),
        )


def store_text_projection_metrics(
    db: LLMSimDatabase,
    run_id: int,
    *,
    projection_role: str,
    projection_method: str,
    projection_version: str,
    provider: str,
    model: str,
    replay_mode: str,
    replay_path: str,
    r_w_mu: float,
    r_mu_c: float,
    r_c_w: float,
    source_state_hash: str | None,
) -> None:
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO llm_text_projection_metrics (
                run_id, projection_role, projection_method, projection_version,
                provider, model, replay_mode, replay_path, r_w_mu, r_mu_c, r_c_w,
                source_state_hash, computed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, projection_role, projection_method, projection_version) DO UPDATE SET
                provider = excluded.provider,
                model = excluded.model,
                replay_mode = excluded.replay_mode,
                replay_path = excluded.replay_path,
                r_w_mu = excluded.r_w_mu,
                r_mu_c = excluded.r_mu_c,
                r_c_w = excluded.r_c_w,
                source_state_hash = excluded.source_state_hash,
                computed_at = excluded.computed_at
            """,
            (
                run_id,
                projection_role,
                projection_method,
                projection_version,
                provider,
                model,
                replay_mode,
                replay_path,
                r_w_mu,
                r_mu_c,
                r_c_w,
                source_state_hash,
                utc_now(),
            ),
        )


def store_text_metric_diagnostic(
    db: LLMSimDatabase,
    run_id: int,
    *,
    latent_r_w_mu: float,
    latent_r_mu_c: float,
    latent_r_c_w: float,
    projected_r_w_mu: float | None,
    projected_r_mu_c: float | None,
    projected_r_c_w: float | None,
    max_abs_gap: float | None,
    status: str,
) -> None:
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO llm_text_metric_diagnostics (
                run_id, latent_r_w_mu, latent_r_mu_c, latent_r_c_w,
                projected_r_w_mu, projected_r_mu_c, projected_r_c_w,
                max_abs_gap, status, computed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                latent_r_w_mu = excluded.latent_r_w_mu,
                latent_r_mu_c = excluded.latent_r_mu_c,
                latent_r_c_w = excluded.latent_r_c_w,
                projected_r_w_mu = excluded.projected_r_w_mu,
                projected_r_mu_c = excluded.projected_r_mu_c,
                projected_r_c_w = excluded.projected_r_c_w,
                max_abs_gap = excluded.max_abs_gap,
                status = excluded.status,
                computed_at = excluded.computed_at
            """,
            (
                run_id,
                latent_r_w_mu,
                latent_r_mu_c,
                latent_r_c_w,
                projected_r_w_mu,
                projected_r_mu_c,
                projected_r_c_w,
                max_abs_gap,
                status,
                utc_now(),
            ),
        )


def load_projection_cache_entry(db: LLMSimDatabase, cache_key: str) -> dict[str, Any] | None:
    with db.connect() as conn:
        row = conn.execute(
            """
            SELECT result_json
            FROM llm_text_projection_cache
            WHERE cache_key = ?
            """,
            (cache_key,),
        ).fetchone()
    if row is None:
        return None
    return json.loads(str(row["result_json"]))


def store_projection_cache_entry(
    db: LLMSimDatabase,
    cache_key: str,
    *,
    projection_method: str,
    projection_version: str,
    provider: str,
    model: str,
    replay_mode: str,
    replay_path: str,
    source_state_hash: str,
    result_payload: dict[str, Any],
) -> None:
    timestamp = utc_now()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO llm_text_projection_cache (
                cache_key, projection_method, projection_version, provider, model,
                replay_mode, replay_path, source_state_hash, result_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                projection_method = excluded.projection_method,
                projection_version = excluded.projection_version,
                provider = excluded.provider,
                model = excluded.model,
                replay_mode = excluded.replay_mode,
                replay_path = excluded.replay_path,
                source_state_hash = excluded.source_state_hash,
                result_json = excluded.result_json,
                updated_at = excluded.updated_at
            """,
            (
                cache_key,
                projection_method,
                projection_version,
                provider,
                model,
                replay_mode,
                replay_path,
                source_state_hash,
                json.dumps(result_payload, sort_keys=True),
                timestamp,
                timestamp,
            ),
        )


def set_deferred_job_status(
    db: LLMSimDatabase,
    run_id: int,
    *,
    job_type: str,
    status: str,
    details: str = "",
) -> None:
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO llm_deferred_jobs (run_id, job_type, status, details, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(run_id, job_type) DO UPDATE SET
                status = excluded.status,
                details = excluded.details,
                updated_at = excluded.updated_at
            """,
            (run_id, job_type, status, details, utc_now()),
        )


def deferred_job_status(db: LLMSimDatabase, run_id: int, *, job_type: str) -> str | None:
    with db.connect() as conn:
        row = conn.execute(
            "SELECT status FROM llm_deferred_jobs WHERE run_id = ? AND job_type = ?",
            (run_id, job_type),
        ).fetchone()
    return None if row is None else str(row["status"])


def load_run_ids(db: LLMSimDatabase, experiment_id: int) -> dict[tuple[int, int, int, int, int, int], int]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT
                r.id,
                p.config,
                p.d_index,
                p.fd_index,
                p.num_issues,
                r.repetition,
                r.seed
            FROM llm_runs r
            JOIN llm_points p ON p.id = r.point_id
            WHERE r.experiment_id = ?
            """,
            (experiment_id,),
        ).fetchall()
    return {
        (
            int(row["config"]),
            int(row["d_index"]),
            int(row["fd_index"]),
            int(row["num_issues"]),
            int(row["repetition"]),
            int(row["seed"]),
        ): int(row["id"])
        for row in rows
    }


def load_completed_run_ids(db: LLMSimDatabase, experiment_id: int) -> list[int]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT id
            FROM llm_runs
            WHERE experiment_id = ? AND status = 'completed'
            ORDER BY id
            """,
            (experiment_id,),
        ).fetchall()
    return [int(row["id"]) for row in rows]


def store_metric_placeholder(
    db: LLMSimDatabase,
    run_id: int,
    *,
    metric_status: str = "pending",
    matrices: dict[str, Any] | None = None,
) -> None:
    matrices = matrices or {}
    timestamp = utc_now() if metric_status != "pending" else None
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO llm_run_metrics (
                run_id, metric_status, rho_json, eta_json, parties_json, computed_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                metric_status = excluded.metric_status,
                rho_json = COALESCE(excluded.rho_json, llm_run_metrics.rho_json),
                eta_json = COALESCE(excluded.eta_json, llm_run_metrics.eta_json),
                parties_json = COALESCE(excluded.parties_json, llm_run_metrics.parties_json),
                computed_at = excluded.computed_at
            """,
            (
                run_id,
                metric_status,
                _json_or_none(matrices.get("rho")),
                _json_or_none(matrices.get("eta")),
                _json_or_none(matrices.get("parties")),
                timestamp,
            ),
        )


def store_text_run_checkpoint(
    db: LLMSimDatabase,
    run_id: int,
    *,
    interaction_index: int,
    state_json: str,
) -> None:
    timestamp = utc_now()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO llm_text_run_checkpoints (run_id, interaction_index, state_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                interaction_index = excluded.interaction_index,
                state_json = excluded.state_json,
                updated_at = excluded.updated_at
            """,
            (run_id, interaction_index, state_json, timestamp),
        )
        conn.execute(
            "UPDATE llm_runs SET updated_at = ? WHERE id = ?",
            (timestamp, run_id),
        )


def load_text_run_checkpoint(db: LLMSimDatabase, run_id: int) -> tuple[int, str] | None:
    with db.connect() as conn:
        row = conn.execute(
            """
            SELECT interaction_index, state_json
            FROM llm_text_run_checkpoints
            WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()
    if row is None:
        return None
    return int(row["interaction_index"]), str(row["state_json"])


def get_run_progress(db: LLMSimDatabase, run_id: int) -> RunProgress:
    with db.connect() as conn:
        row = conn.execute(
            """
            SELECT
                r.id,
                r.point_id,
                r.repetition,
                r.seed,
                r.status,
                r.expected_interactions,
                COUNT(i.id) AS persisted_interactions
            FROM llm_runs r
            LEFT JOIN llm_interactions i ON i.run_id = r.id
            WHERE r.id = ?
            GROUP BY r.id
            """,
            (run_id,),
        ).fetchone()
    if row is None:
        raise ValueError(f"unknown run_id {run_id}")
    persisted = int(row["persisted_interactions"])
    expected = int(row["expected_interactions"])
    return RunProgress(
        run_id=int(row["id"]),
        point_id=int(row["point_id"]),
        repetition=int(row["repetition"]),
        seed=int(row["seed"]),
        status=str(row["status"]),
        persisted_interactions=persisted,
        expected_interactions=expected,
        next_interaction_index=min(persisted + 1, expected + 1),
    )


def get_text_run_progress(db: LLMSimDatabase, run_id: int) -> RunProgress:
    with db.connect() as conn:
        run_row = conn.execute(
            """
            SELECT id, point_id, repetition, seed, status, expected_interactions
            FROM llm_runs
            WHERE id = ?
            """,
            (run_id,),
        ).fetchone()
        checkpoint_row = conn.execute(
            """
            SELECT interaction_index
            FROM llm_text_run_checkpoints
            WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()
        interaction_rows = conn.execute(
            """
            SELECT interaction_index
            FROM llm_text_interactions
            WHERE run_id = ?
            ORDER BY interaction_index
            """,
            (run_id,),
        ).fetchall()
    if run_row is None:
        raise ValueError(f"unknown run_id {run_id}")

    expected = int(run_row["expected_interactions"])
    persisted_indexes = {int(row["interaction_index"]) for row in interaction_rows}
    checkpoint_index = 0 if checkpoint_row is None else int(checkpoint_row["interaction_index"])
    next_missing = max(1, checkpoint_index + 1)
    while next_missing <= expected and next_missing in persisted_indexes:
        next_missing += 1

    return RunProgress(
        run_id=int(run_row["id"]),
        point_id=int(run_row["point_id"]),
        repetition=int(run_row["repetition"]),
        seed=int(run_row["seed"]),
        status=str(run_row["status"]),
        persisted_interactions=max(len(persisted_indexes), checkpoint_index),
        expected_interactions=expected,
        next_interaction_index=next_missing,
    )


def load_text_agent_profiles(db: LLMSimDatabase, run_id: int) -> dict[int, tuple[AgentIdentity, PersonaProfile]]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT
                agent_id, group_label, discriminator, value_priorities_json,
                communication_style, certainty_tendency, openness_to_disagreement,
                self_description
            FROM llm_text_agent_personas
            WHERE run_id = ?
            ORDER BY agent_id
            """,
            (run_id,),
        ).fetchall()
    return {
        int(row["agent_id"]): (
            AgentIdentity(
                agent_id=int(row["agent_id"]),
                group=row["group_label"],
                discriminator=bool(row["discriminator"]),
            ),
            PersonaProfile(
                value_priorities=tuple(_json_loads(row["value_priorities_json"])),
                communication_style=row["communication_style"],
                certainty_tendency=row["certainty_tendency"],
                openness_to_disagreement=row["openness_to_disagreement"],
                self_description=row["self_description"],
            ),
        )
        for row in rows
    }


def load_final_text_issue_stances(
    db: LLMSimDatabase,
    run_id: int,
) -> dict[tuple[int, str], IssueStanceNarrative]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT
                agent_id, issue_id, stance_label, position_summary, rationale,
                confidence_label, last_updated_interaction
            FROM llm_text_issue_stances_final
            WHERE run_id = ?
            ORDER BY agent_id, issue_id
            """,
            (run_id,),
        ).fetchall()
    return {
        (int(row["agent_id"]), row["issue_id"]): IssueStanceNarrative(
            issue_id=row["issue_id"],
            stance_label=row["stance_label"],
            position_summary=row["position_summary"],
            rationale=row["rationale"],
            confidence_label=row["confidence_label"],
            last_updated_interaction=(
                None if row["last_updated_interaction"] is None else int(row["last_updated_interaction"])
            ),
        )
        for row in rows
    }


def load_final_text_trust(db: LLMSimDatabase, run_id: int) -> dict[tuple[int, int], DirectedTrustAttitude]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT
                receptor_id, emitter_id, trust_attitude_label, trust_rationale,
                confidence_label, last_updated_interaction
            FROM llm_text_trust_final
            WHERE run_id = ?
            ORDER BY receptor_id, emitter_id
            """,
            (run_id,),
        ).fetchall()
    return {
        (int(row["receptor_id"]), int(row["emitter_id"])): DirectedTrustAttitude(
            receptor_id=int(row["receptor_id"]),
            emitter_id=int(row["emitter_id"]),
            trust_attitude_label=row["trust_attitude_label"],
            trust_rationale=row["trust_rationale"],
            confidence_label=row["confidence_label"],
            last_updated_interaction=(
                None if row["last_updated_interaction"] is None else int(row["last_updated_interaction"])
            ),
        )
        for row in rows
    }


def load_text_interaction_transcripts(db: LLMSimDatabase, run_id: int) -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM llm_text_interactions
            WHERE run_id = ?
            ORDER BY interaction_index
            """,
            (run_id,),
        ).fetchall()
    transcripts: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["raw_request"] = _json_loads(item.pop("raw_request_json"))
        item["raw_response"] = _json_loads(item.pop("raw_response_json"))
        transcripts.append(item)
    return transcripts


def resumable_runs(db: LLMSimDatabase, experiment_id: int) -> list[RunProgress]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT id
            FROM llm_runs
            WHERE experiment_id = ?
              AND status != 'completed'
            ORDER BY point_id, repetition, seed
            """,
            (experiment_id,),
        ).fetchall()
    return [get_run_progress(db, int(row["id"])) for row in rows]


def summarize_experiment(db: LLMSimDatabase, experiment_id: int) -> list[SummaryRow]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT
                p.id AS point_id,
                p.config,
                p.d_value,
                p.fd_value,
                p.num_issues,
                COUNT(r.id) AS total_runs,
                SUM(CASE WHEN r.status = 'completed' THEN 1 ELSE 0 END) AS completed_runs,
                SUM(CASE WHEN r.status = 'running' THEN 1 ELSE 0 END) AS running_runs,
                SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END) AS failed_runs,
                SUM(CASE WHEN r.status = 'pending' THEN 1 ELSE 0 END) AS pending_runs,
                AVG(CASE WHEN r.status = 'completed' THEN m.r_w_mu END) AS r_w_mu_mean,
                AVG(CASE WHEN r.status = 'completed' THEN m.r_mu_c END) AS r_mu_c_mean,
                AVG(CASE WHEN r.status = 'completed' THEN m.r_c_w END) AS r_c_w_mean
            FROM llm_points p
            LEFT JOIN llm_runs r ON r.point_id = p.id
            LEFT JOIN llm_run_metrics m ON m.run_id = r.id
            WHERE p.experiment_id = ?
            GROUP BY p.id
            ORDER BY p.num_issues, p.config, p.d_index, p.fd_index
            """,
            (experiment_id,),
        ).fetchall()
    return [
        SummaryRow(
            point_id=int(row["point_id"]),
            config=int(row["config"]),
            d_value=float(row["d_value"]),
            fd_value=float(row["fd_value"]),
            num_issues=int(row["num_issues"]),
            total_runs=int(row["total_runs"] or 0),
            completed_runs=int(row["completed_runs"] or 0),
            running_runs=int(row["running_runs"] or 0),
            failed_runs=int(row["failed_runs"] or 0),
            pending_runs=int(row["pending_runs"] or 0),
            r_w_mu_mean=_optional_float(row["r_w_mu_mean"]),
            r_mu_c_mean=_optional_float(row["r_mu_c_mean"]),
            r_c_w_mean=_optional_float(row["r_c_w_mean"]),
        )
        for row in rows
    ]


def render_summary(db: LLMSimDatabase, manifest: LLMSimManifest) -> str:
    experiment_id = register_manifest(db, manifest, status="inspected")
    rows = summarize_experiment(db, experiment_id)
    lines = [
        f"Experiment: {manifest.experiment.name}",
        f"Database: {manifest.experiment.sqlite_path}",
        f"Points: {len(rows)}",
    ]
    for row in rows:
        lines.append(
            "config={config} d={d:g} f_d={fd:g} issues={issues} "
            "runs={completed}/{total} pending={pending} running={running} failed={failed} "
            "r_w_mu={r_w_mu} r_mu_c={r_mu_c} r_c_w={r_c_w}".format(
                config=row.config,
                d=row.d_value,
                fd=row.fd_value,
                issues=row.num_issues,
                completed=row.completed_runs,
                total=row.total_runs,
                pending=row.pending_runs,
                running=row.running_runs,
                failed=row.failed_runs,
                r_w_mu=_format_optional(row.r_w_mu_mean),
                r_mu_c=_format_optional(row.r_mu_c_mean),
                r_c_w=_format_optional(row.r_c_w_mean),
            )
        )
    return "\n".join(lines) + "\n"


def initialize_manifest_runs(db: LLMSimDatabase, manifest: LLMSimManifest, *, status: str) -> int:
    experiment_id = register_manifest(db, manifest, status=status)
    assert_replay_mode_compatible(db, experiment_id, manifest.runtime.replay_mode)
    if manifest.agent_state_mode == "text":
        assert_text_modes_compatible(db, experiment_id, manifest)
    upsert_planned_runs(db, manifest, experiment_id)
    return experiment_id


def _json_or_none(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, sort_keys=True)


def _json_loads(value: str | None) -> Any:
    if value is None:
        return None
    return json.loads(value)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _format_optional(value: float | None) -> str:
    if value is None:
        return "pending"
    return f"{value:.6g}"
