"""Text-first questionnaire-driven execution orchestrator (v2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import random

from .db import (
    LLMSimDatabase,
    initialize_manifest_runs,
    insert_interaction,
    pending_runs,
    set_experiment_status,
    set_run_status,
    store_final_state,
    store_metrics,
    store_questionnaire,
)
from .issues import JsonIssueLoader
from .likert import get_likert_profile
from .manifest import LLMSimManifest
from .text_questionnaires import aggregate_issue_scores, aggregate_trust_scores


@dataclass(frozen=True)
class ExecutionReport:
    experiment_id: int
    planned_runs: int
    completed_runs: int
    skipped_runs: int
    failed_runs: int
    db_path: str


def execute_manifest(manifest: LLMSimManifest, *, resume: bool = False) -> ExecutionReport:
    db = LLMSimDatabase(manifest.experiment.sqlite_path)
    experiment_id = initialize_manifest_runs(db, manifest, status="running")
    rows = pending_runs(db, experiment_id)
    completed = 0
    failed = 0
    skipped = 0
    bank = JsonIssueLoader().load(manifest.issues.bank_path, expected_version=manifest.issues.bank_version)

    for row in rows:
        run_id = int(row["id"])
        try:
            _run_one(db, manifest, run_id, int(row["seed"]), bank.issue_ids[: int(row["num_issues"])])
            completed += 1
        except Exception as exc:
            set_run_status(db, run_id, "failed", error_text=str(exc))
            failed += 1

    set_experiment_status(db, experiment_id, "failed" if failed else "completed")
    return ExecutionReport(
        experiment_id=experiment_id,
        planned_runs=len(rows),
        completed_runs=completed,
        skipped_runs=skipped,
        failed_runs=failed,
        db_path=manifest.experiment.sqlite_path,
    )


def finalize_manifest(manifest: LLMSimManifest) -> ExecutionReport:
    db = LLMSimDatabase(manifest.experiment.sqlite_path)
    experiment_id = initialize_manifest_runs(db, manifest, status="completed")
    return ExecutionReport(experiment_id, 0, 0, 0, 0, manifest.experiment.sqlite_path)


def _run_one(db: LLMSimDatabase, manifest: LLMSimManifest, run_id: int, seed: int, issue_ids: tuple[str, ...]) -> None:
    set_run_status(db, run_id, "running")
    rng = random.Random(seed)
    n = manifest.population.num_agents
    profile = get_likert_profile(manifest.issues.likert_profile)
    stance_labels = [l.label for l in profile.stance_levels]
    trust_labels = [l.label for l in profile.trust_levels]

    issue_state: dict[tuple[int, str], str] = {}
    trust_state: dict[tuple[int, int], str] = {}
    for a in range(1, n + 1):
        for issue in issue_ids:
            issue_state[(a, issue)] = rng.choice(stance_labels)
        for b in range(1, n + 1):
            if a == b:
                continue
            trust_state[(a, b)] = rng.choice(trust_labels)

    i = 0
    for _step in range(manifest.population.interaction_steps):
        for receptor in range(1, n + 1):
            emitters = [x for x in range(1, n + 1) if x != receptor]
            emitter = rng.choice(emitters)
            issue = rng.choice(issue_ids)
            i += 1
            # text-only update rule: receptor probabilistically shifts toward emitter stance
            emitter_stance = issue_state[(emitter, issue)]
            current = issue_state[(receptor, issue)]
            if rng.random() < 0.55:
                issue_state[(receptor, issue)] = emitter_stance
            # trust update
            if current == emitter_stance and rng.random() < 0.6:
                trust_state[(receptor, emitter)] = trust_labels[min(len(trust_labels) - 1, trust_labels.index(trust_state[(receptor, emitter)]) + 1)]
            elif rng.random() < 0.35:
                trust_state[(receptor, emitter)] = trust_labels[max(0, trust_labels.index(trust_state[(receptor, emitter)]) - 1)]
            insert_interaction(db, run_id, i, receptor, emitter, issue, f"Discussed {issue}")

    issue_rows = [(a, issue, label) for (a, issue), label in issue_state.items()]
    trust_rows = [(r, e, label) for (r, e), label in trust_state.items()]
    store_final_state(db, run_id, issue_rows, trust_rows)

    issue_q = {
        "responses": [
            {"agent_id": a, "issue_id": issue, "stance_label": label, "confidence_label": "medium", "rationale_tag": "values"}
            for (a, issue), label in issue_state.items()
        ]
    }
    trust_q = {
        "responses": [
            {"agent_id": r, "target_agent_id": e, "trust_label": label, "rationale_tag": "consistency"}
            for (r, e), label in trust_state.items()
        ]
    }
    store_questionnaire(db, run_id, "issue", issue_q)
    store_questionnaire(db, run_id, "trust", trust_q)

    issue_scores = aggregate_issue_scores(issue_q["responses"], manifest.issues.likert_profile)
    trust_scores = aggregate_trust_scores(trust_q["responses"], manifest.issues.likert_profile)
    r_w_mu = float(trust_scores["trust_mean"])
    r_mu_c = float(issue_scores["issue_mean"])
    r_c_w = (r_w_mu + r_mu_c) / 2.0
    store_metrics(db, run_id, r_w_mu, r_mu_c, r_c_w, "text_questionnaire_v2")
    set_run_status(db, run_id, "completed")
