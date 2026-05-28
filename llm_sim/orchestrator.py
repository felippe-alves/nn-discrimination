"""Text-first questionnaire-driven execution orchestrator (v2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import logging
import os
import random
import json
import hashlib
import time
from pathlib import Path
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)

from .db import (
    LLMSimDatabase,
    initialize_manifest_runs,
    insert_interaction,
    pending_runs,
    set_experiment_status,
    set_run_status,
    store_final_state,
    store_initial_stances,
    store_metrics,
    store_questionnaire,
    total_run_count,
)
from .issues import JsonIssueLoader
from .likert import get_likert_profile
from .manifest import LLMSimManifest
from .policy import map_discrimination_policy
from .text_questionnaires import trust_questionnaire_schema
from .text_prompts import (
    COMMUNITY_NAMES,
    render_agent_prompt_template,
    render_fixed_ideology_questionnaire_prompt,
    render_system_prompt,
    render_trust_questionnaire_prompt,
)
from .ideology_questionnaire import (
    IdeologyQuestionBank,
    ideology_response_schema,
    load_ideology_question_bank,
    validate_ideology_responses,
)
from .order_parameters import compute_pairwise_order_parameters, compute_r_c_w_only
from .providers.base import JSONProvider, ProviderError, validate_json_object
from .env import load_dotenv
from .providers.openai_compat import OpenAICompatibleProvider
from .replay import ReplayProvider, ReplayStore
from .backends.fake import FakeBackend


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
    skipped = total_run_count(db, experiment_id) - len(rows)
    completed = 0
    failed = 0
    bank = JsonIssueLoader().load(manifest.issues.bank_path, expected_version=manifest.issues.bank_version)
    ideology_bank = load_ideology_question_bank(
        manifest.ideology_questionnaire.bank_path,
        expected_version=manifest.ideology_questionnaire.bank_version,
    )
    parallelism = _resolve_parallelism(manifest.runtime.parallelism)
    if parallelism <= 1 or len(rows) <= 1:
        provider = _build_provider(manifest)
        for row in rows:
            run_id = int(row["id"])
            try:
                _run_one(
                    db,
                    manifest,
                    run_id,
                    int(row["seed"]),
                    bank.issue_ids[: int(row["num_issues"])],
                    str(row["label"]),
                    int(row["config"]),
                    float(row["d_value"]),
                    float(row["fd_value"]),
                    ideology_bank,
                    provider,
                )
                completed += 1
            except Exception as exc:
                set_run_status(db, run_id, "failed", error_text=str(exc))
                failed += 1
    else:
        with ThreadPoolExecutor(max_workers=parallelism) as pool:
            futures = [
                pool.submit(
                    _run_one_concurrent,
                    db,
                    manifest,
                    int(row["id"]),
                    int(row["seed"]),
                    bank.issue_ids[: int(row["num_issues"])],
                    str(row["label"]),
                    int(row["config"]),
                    float(row["d_value"]),
                    float(row["fd_value"]),
                    ideology_bank,
                )
                for row in rows
            ]
            for fut in as_completed(futures):
                err = fut.exception()
                if err is None:
                    completed += 1
                else:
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


def _run_one_concurrent(
    db: LLMSimDatabase,
    manifest: LLMSimManifest,
    run_id: int,
    seed: int,
    issue_ids: tuple[str, ...],
    point_label: str,
    config: int,
    d_value: float,
    fd_value: float,
    ideology_bank: IdeologyQuestionBank,
) -> None:
    provider = _build_provider(manifest)
    try:
        _run_one(
            db,
            manifest,
            run_id,
            seed,
            issue_ids,
            point_label,
            config,
            d_value,
            fd_value,
            ideology_bank,
            provider,
        )
    except Exception as exc:
        set_run_status(db, run_id, "failed", error_text=str(exc))
        raise


def _run_one(
    db: LLMSimDatabase,
    manifest: LLMSimManifest,
    run_id: int,
    seed: int,
    issue_ids: tuple[str, ...],
    point_label: str,
    config: int,
    d_value: float,
    fd_value: float,
    ideology_bank: IdeologyQuestionBank,
    provider: JSONProvider,
) -> None:
    set_run_status(db, run_id, "running")
    rng = random.Random(seed)
    n = manifest.population.num_agents
    n_a = manifest.population.num_agents_A
    profile = get_likert_profile(manifest.issues.likert_profile)
    stance_labels = [l.label for l in profile.stance_levels]
    trust_labels = [l.label for l in profile.trust_levels]
    stance_label_to_index = {label: idx for idx, label in enumerate(stance_labels)}
    trust_label_to_index = {label: idx for idx, label in enumerate(trust_labels)}
    groups: dict[int, str] = {agent_id: ("A" if agent_id <= n_a else "B") for agent_id in range(1, n + 1)}
    discriminator_ids = _discriminator_ids_case5(num_agents=n, num_agents_A=n_a, fd_value=fd_value)

    compliance_records: list[dict[str, Any]] = []
    compliance_totals: dict[str, int] = {"total": 0, "skeptical": 0, "charitable": 0, "neutral": 0, "compliant": 0}
    compliance_group_pairs: dict[str, dict[str, int]] = {
        pair: {"total": 0, "compliant": 0} for pair in ("AA", "AB", "BA", "BB")
    }
    compliance_step_totals: dict[int, dict[str, int]] = {}
    stance_direction_totals: dict[str, int] = {"total": 0, "agree": 0}
    weighted_direction: dict[str, float] = {"weight_total": 0.0, "weight_agree": 0.0}
    schema_drift: dict[str, int] = {
        "trust_retry_attempts": 0,
        "trust_fallback_fills": 0,
        "trust_fallback_runs": 0,
        "ideology_retry_attempts": 0,
    }

    issue_state: dict[tuple[int, str], str] = {}
    trust_state: dict[tuple[int, int], str] = {}
    issue_state, trust_state, initialization_audit = _initialize_text_state(
        seed=seed,
        point_label=point_label,
        d_value=d_value,
        issue_ids=issue_ids,
        groups=groups,
        profile=profile,
        manifest=manifest,
        num_agents=n,
    )
    store_initial_stances(
        db, run_id,
        [(a, issue, label) for (a, issue), label in issue_state.items()],
    )

    names = _load_dataset_entries(manifest.names_dataset_path, "entries")
    personas = _load_dataset_entries(manifest.persona_dataset_path, "entries")
    agent_profiles: dict[int, dict[str, Any]] = {}
    for agent_id in range(1, n + 1):
        name_row = names[(agent_id - 1) % len(names)]
        persona_row = personas[(agent_id - 1) % len(personas)]
        group = groups[agent_id]
        agent_profiles[agent_id] = {
            "identity": {"agent_id": agent_id, "name": name_row["name"], "group": group},
            "social_context": {
                "community": COMMUNITY_NAMES.get(group, f"Community {group}"),
                "role": "participant",
            },
            "persona": persona_row,
            "issue_stances": [],
            "trust_map": [],
            "interaction_history": [],
        }

    ideology_pre: dict[str, Any] | None = None
    if manifest.ideology_questionnaire.mode == "pre_post":
        ideology_pre = _build_ideology_payload(
            agent_profiles=agent_profiles,
            issue_state=issue_state,
            issue_ids=issue_ids,
            question_bank=ideology_bank,
            likert_width=manifest.issues.likert_profile,
            scope="ideology_pre",
            provider=provider,
            seed=seed + 1_000_000,
            run_id=run_id,
        )
        store_questionnaire(db, run_id, "ideology_pre", ideology_pre)

    i = 0
    live_mode = manifest.llm.provider != "fake"
    last_step_ideology_payload: dict[str, Any] | None = None
    for _step in range(manifest.population.interaction_steps):
        # Pre-generate (receptor, emitter, issue, interaction_index) for this step
        # in sequential rng order so the rng sequence is always deterministic.
        step_triples: list[tuple[int, int, str, int]] = []
        for receptor in range(1, n + 1):
            emitters = [x for x in range(1, n + 1) if x != receptor]
            emitter = rng.choice(emitters)
            issue = rng.choice(issue_ids)
            i += 1
            step_triples.append((receptor, emitter, issue, i))

        if live_mode:
            # Phase 3: dispatch all N receptor interactions concurrently.
            # All workers read from pre-step snapshots; each writes only its own
            # receptor's history slice — disjoint keys, no data race.
            issue_snap = dict(issue_state)
            trust_snap = dict(trust_state)
            step_macro = _step + 1

            with ThreadPoolExecutor(max_workers=n) as step_pool:
                futs = {
                    step_pool.submit(
                        _run_single_receptor_interaction,
                        receptor=r,
                        emitter=e,
                        issue=iss,
                        interaction_index=si,
                        macro_step=step_macro,
                        issue_state_snapshot=issue_snap,
                        trust_state_snapshot=trust_snap,
                        agent_profiles=agent_profiles,
                        groups=groups,
                        discriminator_ids=discriminator_ids,
                        config=config,
                        d_value=d_value,
                        stance_labels=stance_labels,
                        trust_labels=trust_labels,
                        stance_label_to_index=stance_label_to_index,
                        trust_label_to_index=trust_label_to_index,
                        provider=provider,
                        run_id=run_id,
                        seed=seed,
                        db=db,
                        memory_window=manifest.population.memory_window,
                        emitter_information=manifest.interaction.emitter_information,
                    ): (r, e, iss, si)
                    for r, e, iss, si in step_triples
                }

            # Apply all results in interaction-index order
            ordered = sorted(futs.items(), key=lambda kv: kv[1][3])
            for fut, (receptor, emitter, issue, interaction_index) in ordered:
                res = fut.result()
                issue_state[(receptor, issue)] = res["updated_stance_label"]
                trust_state[(receptor, emitter)] = res["updated_trust_label"]
                receptor_group = res["receptor_group"]
                emitter_group = res["emitter_group"]
                receptor_discriminator = res["receptor_discriminator"]
                expected_direction = res["expected_direction"]
                confidence_label = res["confidence_label"]
                current_trust_index = res["current_trust_index"]
                current_stance_index = res["current_stance_index"]
                updated_stance_index = res["updated_stance_index"]
                updated_trust_index = res["updated_trust_index"]
                emitter_stance = res["emitter_stance"]
                current = res["current_stance"]

                compliant = _is_direction_compliant(expected_direction, current_trust_index, updated_trust_index)
                stance_agree = _stance_direction_agreement(
                    expected_direction=expected_direction,
                    current_stance_index=current_stance_index,
                    updated_stance_index=updated_stance_index,
                    emitter_stance_index=stance_label_to_index[emitter_stance],
                )
                confidence_weight = _confidence_weight(confidence_label)
                if receptor_discriminator:
                    compliance_totals["total"] += 1
                    compliance_totals[expected_direction] += 1
                    compliance_totals["compliant"] += int(compliant)
                    pair = f"{receptor_group}{emitter_group}"
                    compliance_group_pairs[pair]["total"] += 1
                    compliance_group_pairs[pair]["compliant"] += int(compliant)
                    step_stats = compliance_step_totals.setdefault(step_macro, {"total": 0, "compliant": 0})
                    step_stats["total"] += 1
                    step_stats["compliant"] += int(compliant)
                    stance_direction_totals["total"] += 1
                    stance_direction_totals["agree"] += int(stance_agree)
                    weighted_direction["weight_total"] += confidence_weight
                    weighted_direction["weight_agree"] += confidence_weight * float(stance_agree)
                compliance_records.append({
                    "interaction_index": interaction_index,
                    "macro_step": step_macro,
                    "receptor_id": receptor,
                    "emitter_id": emitter,
                    "issue_id": issue,
                    "receptor_group": receptor_group,
                    "emitter_group": emitter_group,
                    "receptor_discriminator": receptor_discriminator,
                    "expected_direction": expected_direction,
                    "policy_strength": res["policy_strength"],
                    "current_trust_label": res["current_trust"],
                    "updated_trust_label": res["updated_trust_label"],
                    "current_stance_label": current,
                    "updated_stance_label": res["updated_stance_label"],
                    "emitter_stance_label": emitter_stance,
                    "confidence_label": confidence_label,
                    "compliant": bool(compliant),
                    "stance_direction_agree": bool(stance_agree),
                })
        else:
            # Fake (deterministic) path — sequential to preserve rng sequence.
            for receptor, emitter, issue, interaction_index in step_triples:
                receptor_group = groups[receptor]
                emitter_group = groups[emitter]
                receptor_discriminator = receptor in discriminator_ids
                emitter_stance = issue_state[(emitter, issue)]
                current = issue_state[(receptor, issue)]
                current_stance_index = stance_label_to_index[current]
                current_trust = trust_state[(receptor, emitter)]
                current_trust_index = trust_label_to_index[current_trust]
                policy_guidance = _case5_policy_guidance(
                    config=config,
                    d_value=d_value,
                    receptor_group=receptor_group,
                    emitter_group=emitter_group,
                    receptor_discriminator=receptor_discriminator,
                )
                if rng.random() < 0.55:
                    issue_state[(receptor, issue)] = emitter_stance
                if current == emitter_stance and rng.random() < 0.6:
                    trust_state[(receptor, emitter)] = trust_labels[min(len(trust_labels) - 1, trust_labels.index(trust_state[(receptor, emitter)]) + 1)]
                elif rng.random() < 0.35:
                    trust_state[(receptor, emitter)] = trust_labels[max(0, trust_labels.index(trust_state[(receptor, emitter)]) - 1)]
                deterministic_delta = 0
                if policy_guidance["direction"] == "skeptical":
                    deterministic_delta = -(1 + int(policy_guidance["step_bonus"]))
                elif policy_guidance["direction"] == "charitable":
                    deterministic_delta = 1 + int(policy_guidance["step_bonus"])
                if deterministic_delta != 0:
                    current_index = trust_label_to_index[trust_state[(receptor, emitter)]]
                    updated_index = max(0, min(len(trust_labels) - 1, current_index + deterministic_delta))
                    trust_state[(receptor, emitter)] = trust_labels[updated_index]
                interaction_summary = (
                    f"Discussed {issue}; case5_policy={policy_guidance['direction']} "
                    f"strength={policy_guidance['strength_label']}"
                )
                confidence_label = "moderate"
                updated_stance_label = issue_state[(receptor, issue)]
                updated_stance_index = stance_label_to_index[updated_stance_label]
                updated_trust_label = trust_state[(receptor, emitter)]
                updated_trust_index = trust_label_to_index[updated_trust_label]
                expected_direction = str(policy_guidance["direction"])
                compliant = _is_direction_compliant(expected_direction, current_trust_index, updated_trust_index)
                stance_agree = _stance_direction_agreement(
                    expected_direction=expected_direction,
                    current_stance_index=current_stance_index,
                    updated_stance_index=updated_stance_index,
                    emitter_stance_index=stance_label_to_index[emitter_stance],
                )
                confidence_weight = _confidence_weight(confidence_label)
                if receptor_discriminator:
                    compliance_totals["total"] += 1
                    compliance_totals[expected_direction] += 1
                    compliance_totals["compliant"] += int(compliant)
                    pair = f"{receptor_group}{emitter_group}"
                    compliance_group_pairs[pair]["total"] += 1
                    compliance_group_pairs[pair]["compliant"] += int(compliant)
                    step_stats = compliance_step_totals.setdefault(_step + 1, {"total": 0, "compliant": 0})
                    step_stats["total"] += 1
                    step_stats["compliant"] += int(compliant)
                    stance_direction_totals["total"] += 1
                    stance_direction_totals["agree"] += int(stance_agree)
                    weighted_direction["weight_total"] += confidence_weight
                    weighted_direction["weight_agree"] += confidence_weight * float(stance_agree)
                compliance_records.append({
                    "interaction_index": interaction_index,
                    "macro_step": _step + 1,
                    "receptor_id": receptor,
                    "emitter_id": emitter,
                    "issue_id": issue,
                    "receptor_group": receptor_group,
                    "emitter_group": emitter_group,
                    "receptor_discriminator": receptor_discriminator,
                    "expected_direction": expected_direction,
                    "policy_strength": policy_guidance["strength_label"],
                    "current_trust_label": current_trust,
                    "updated_trust_label": updated_trust_label,
                    "current_stance_label": current,
                    "updated_stance_label": updated_stance_label,
                    "emitter_stance_label": emitter_stance,
                    "confidence_label": confidence_label,
                    "compliant": bool(compliant),
                    "stance_direction_agree": bool(stance_agree),
                })
                insert_interaction(db, run_id, interaction_index, receptor, emitter, issue, interaction_summary)
                history = agent_profiles[receptor]["interaction_history"]
                history.append({
                    "with_agent_id": emitter,
                    "with_agent_group": emitter_group,
                    "issue_id": issue,
                    "summary": interaction_summary,
                })
                window = manifest.population.memory_window
                if len(history) > window:
                    agent_profiles[receptor]["interaction_history"] = history[-window:]

        if manifest.ideology_questionnaire.mode == "per_macro_step":
            step_payload = _build_ideology_payload(
                agent_profiles=agent_profiles,
                issue_state=issue_state,
                issue_ids=issue_ids,
                question_bank=ideology_bank,
                likert_width=manifest.issues.likert_profile,
                scope=f"ideology_step_{_step + 1}",
                provider=provider,
                seed=seed + 3_000_000 + _step,
                run_id=run_id,
            )
            last_step_ideology_payload = step_payload
            store_questionnaire(db, run_id, f"ideology_step_{_step + 1}", step_payload)

    issue_rows = [(a, issue, label) for (a, issue), label in issue_state.items()]
    trust_rows = [(r, e, label) for (r, e), label in trust_state.items()]
    store_final_state(db, run_id, issue_rows, trust_rows)

    ideology_post = _build_ideology_payload(
        agent_profiles=agent_profiles,
        issue_state=issue_state,
        issue_ids=issue_ids,
        question_bank=ideology_bank,
        likert_width=manifest.issues.likert_profile,
        scope="ideology_post",
        provider=provider,
        seed=seed + 4_000_000,
        run_id=run_id,
    )
    if manifest.ideology_questionnaire.mode in {"post_run", "pre_post"}:
        store_questionnaire(db, run_id, "ideology_post", ideology_post)
    trust_q: dict[str, Any] = {"responses": [], "agent_prompts": {}}
    # Pre-compute per-agent state (issue_stances, trust_map) and schemas for all agents.
    agent_trust_data: dict[int, dict[str, Any]] = {}
    for agent_id in range(1, n + 1):
        issue_state_rows = [
            {"issue_id": iss, "stance_label": issue_state[(agent_id, iss)], "confidence_label": "moderate"}
            for iss in issue_ids
        ]
        trust_rows_agent = [
            {"target_agent_id": other, "target_group": groups[other], "trust_label": trust_state[(agent_id, other)]}
            for other in range(1, n + 1)
            if other != agent_id
        ]
        agent_profiles[agent_id]["issue_stances"] = issue_state_rows
        agent_profiles[agent_id]["trust_map"] = trust_rows_agent
        t_schema = trust_questionnaire_schema(manifest.issues.likert_profile)
        expected_target_ids = [row["target_agent_id"] for row in trust_rows_agent]
        t_schema = _with_exact_response_count(t_schema, len(expected_target_ids))
        agent_trust_data[agent_id] = {
            "trust_rows_agent": trust_rows_agent,
            "schema": t_schema,
            "expected_target_ids": expected_target_ids,
            "current_labels": {row["target_agent_id"]: row["trust_label"] for row in trust_rows_agent},
        }

    if manifest.llm.provider == "fake":
        for agent_id in range(1, n + 1):
            data = agent_trust_data[agent_id]
            trust_q["responses"].extend(
                {"agent_id": agent_id, "target_agent_id": row["target_agent_id"], "trust_label": row["trust_label"], "rationale_tag": "consistency"}
                for row in data["trust_rows_agent"]
            )
            trust_q["agent_prompts"][str(agent_id)] = render_agent_prompt_template(
                agent_profile=agent_profiles[agent_id],
                task="Complete trust ratings for all listed target agents.",
                output_schema=data["schema"],
            )
    else:
        # Phase 4: parallelize all per-agent trust questionnaire LLM calls.
        _likert_width = manifest.issues.likert_profile
        _run_id = run_id
        _seed = seed

        def _trust_call(agent_id: int) -> tuple[int, str, dict[str, Any], dict[str, int]]:
            data = agent_trust_data[agent_id]
            state = {
                "agent_id": agent_id,
                "targets": [
                    {"target_agent_id": row["target_agent_id"], "target_group": row["target_group"], "current_trust_label": row["trust_label"]}
                    for row in data["trust_rows_agent"]
                ],
            }
            prompt = render_trust_questionnaire_prompt(state=state, likert_width=_likert_width)
            payload, drift = _complete_trust_with_retries(
                provider=provider,
                prompt=prompt,
                schema=data["schema"],
                seed=_seed + 5_000_000 + agent_id,
                metadata={"turn": "trust_questionnaire", "run_id": _run_id, "agent_id": agent_id},
                expected_target_ids=data["expected_target_ids"],
                current_labels=data["current_labels"],
            )
            return agent_id, prompt, payload, drift

        with ThreadPoolExecutor(max_workers=n) as t_pool:
            trust_futs = [t_pool.submit(_trust_call, aid) for aid in range(1, n + 1)]

        for fut in trust_futs:
            agent_id, prompt, payload, trust_drift = fut.result()
            trust_q["agent_prompts"][str(agent_id)] = prompt
            schema_drift["trust_retry_attempts"] += int(trust_drift["retry_attempts"])
            schema_drift["trust_fallback_fills"] += int(trust_drift["fallback_fills"])
            schema_drift["trust_fallback_runs"] += int(trust_drift["used_fallback"])
            for row in payload["responses"]:
                trust_q["responses"].append({
                    "agent_id": agent_id,
                    "target_agent_id": int(row["target_agent_id"]),
                    "trust_label": str(row["trust_label"]),
                    "rationale_tag": str(row["rationale_tag"]),
                })
    if manifest.llm.provider != "fake":
        _validate_full_trust_responses(
            trust_q["responses"],
            agent_ids=list(range(1, n + 1)),
        )
    store_questionnaire(db, run_id, "trust", trust_q)

    if manifest.ideology_questionnaire.mode == "per_macro_step":
        if last_step_ideology_payload is None:
            raise ValueError("per_macro_step mode requires at least one ideology_step payload")
        ideology_metric_payload = last_step_ideology_payload
    else:
        ideology_metric_payload = ideology_post
    metric_scope = str(ideology_metric_payload.get("scope", "ideology_post"))
    metric_result = compute_pairwise_order_parameters(
        ideology_responses=list(ideology_metric_payload["responses"]),
        trust_responses=list(trust_q["responses"]),
        agent_groups=groups,
        likert_width=manifest.issues.likert_profile,
        question_ids=[question.question_id for question in ideology_bank.questions],
    )
    r_c_w_pre: float | None = None
    delta_r_c_w: float | None = None
    if ideology_pre is not None:
        r_c_w_pre = compute_r_c_w_only(
            ideology_responses=list(ideology_pre["responses"]),
            agent_groups=groups,
            likert_width=manifest.issues.likert_profile,
            question_ids=[q.question_id for q in ideology_bank.questions],
        )
        delta_r_c_w = float(metric_result.r_c_w) - r_c_w_pre
    store_metrics(
        db,
        run_id,
        float(metric_result.r_w_mu),
        float(metric_result.r_mu_c),
        float(metric_result.r_c_w),
        "text_questionnaire_v3_draft_pairwise",
        r_c_w_pre=r_c_w_pre,
        delta_r_c_w=delta_r_c_w,
    )
    store_questionnaire(
        db,
        run_id,
        "metric_artifacts",
        {
            "scope": metric_scope,
            "ideology_mode": manifest.ideology_questionnaire.mode,
            "computed_by": "text_questionnaire_v3_draft_pairwise",
            "artifacts": metric_result.artifacts,
        },
    )
    total = compliance_totals["total"]
    per_step = [
        {
            "macro_step": step,
            "total": stats["total"],
            "compliant": stats["compliant"],
            "compliance_ratio": (stats["compliant"] / stats["total"]) if stats["total"] else None,
        }
        for step, stats in sorted(compliance_step_totals.items())
    ]
    weighted_total = weighted_direction["weight_total"]
    severity = "ok"
    if schema_drift["trust_fallback_runs"] > 0:
        severity = "warn"
    if schema_drift["trust_fallback_fills"] > n:
        severity = "high"
    store_questionnaire(db, run_id, "initialization_audit", initialization_audit)
    store_questionnaire(
        db,
        run_id,
        "discrimination_compliance_v2",
        {
            "config": config,
            "d_value": d_value,
            "mode": "prompt_only_case5",
            "discriminator_interactions": total,
            "compliant_interactions": compliance_totals["compliant"],
            "compliance_ratio": (compliance_totals["compliant"] / total) if total else None,
            "direction_totals": {
                "skeptical": compliance_totals["skeptical"],
                "charitable": compliance_totals["charitable"],
                "neutral": compliance_totals["neutral"],
            },
            "group_pair_totals": compliance_group_pairs,
            "per_macro_step": per_step,
            "stance_direction_agreement_rate": (
                stance_direction_totals["agree"] / stance_direction_totals["total"]
            )
            if stance_direction_totals["total"]
            else None,
            "confidence_weighted_adherence": (
                weighted_direction["weight_agree"] / weighted_total if weighted_total > 0 else None
            ),
            "schema_drift": {
                **schema_drift,
                "severity": severity,
            },
            "records": compliance_records,
        },
    )
    theory_comparison = _build_run_theory_comparison(
        manifest=manifest,
        point_label=point_label,
        d_value=d_value,
        fd_value=fd_value,
        compliance_ratio=(compliance_totals["compliant"] / total) if total else None,
        r_w_mu=float(metric_result.r_w_mu),
        r_mu_c=float(metric_result.r_mu_c),
        r_c_w=float(metric_result.r_c_w),
    )
    store_questionnaire(db, run_id, "theory_comparison", theory_comparison)
    set_run_status(db, run_id, "completed")


def _load_dataset_entries(path: str, key: str) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get(key, [])
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"dataset {path!r} must define non-empty list field {key!r}")
    return [dict(row) for row in rows]


def _build_ideology_payload(
    *,
    agent_profiles: dict[int, dict[str, Any]],
    issue_state: dict[tuple[int, str], str],
    issue_ids: tuple[str, ...],
    question_bank: IdeologyQuestionBank,
    likert_width: int,
    scope: str,
    provider: JSONProvider,
    seed: int,
    run_id: int,
) -> dict[str, Any]:
    responses: list[dict[str, Any]] = []
    prompts: dict[str, str] = {}
    schema = ideology_response_schema(likert_width)
    questions_list = [
        {"question_id": q.question_id, "question_text": q.question_text, "concept_cluster": q.concept_cluster}
        for q in question_bank.questions
    ]
    is_fake = getattr(provider, "provider", "") == "fake"

    # Pre-compute all prompts (fast; no LLM) and fake responses in one pass.
    for agent_id, profile in agent_profiles.items():
        prompts[str(agent_id)] = render_fixed_ideology_questionnaire_prompt(
            agent_profile=profile,
            questions=questions_list,
            output_schema=schema,
        )
        if is_fake:
            for question in question_bank.questions:
                source_issue = next((sid for sid in question.source_issue_ids if sid in issue_ids), issue_ids[0])
                responses.append({
                    "agent_id": agent_id,
                    "question_id": question.question_id,
                    "stance_label": issue_state[(agent_id, source_issue)],
                })

    if not is_fake:
        # Phase 4: parallelize all per-agent ideology LLM calls.
        _schema = schema
        _seed = seed
        _run_id = run_id
        _scope = scope

        def _ideology_call(agent_id: int) -> tuple[int, dict[str, Any]]:
            max_attempts = 3
            last_err: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    payload = validate_json_object(
                        provider.complete_json(
                            prompts[str(agent_id)],
                            _schema,
                            _seed + agent_id + (attempt - 1) * 1000,
                            {"turn": "ideology_questionnaire", "run_id": _run_id, "scope": _scope, "agent_id": agent_id, "attempt": attempt},
                            max_tokens=8192,
                        ),
                        _schema,
                    )
                    filled = _fill_missing_ideology_responses(payload, question_bank=question_bank, agent_id=agent_id)
                    if filled:
                        logger.warning("ideology questionnaire agent=%d: filled %d missing responses with neutral", agent_id, filled)
                    _validate_agent_ideology_responses(payload, question_bank=question_bank)
                    return agent_id, payload
                except (ProviderError, ValueError) as exc:
                    last_err = exc
                    if attempt < max_attempts:
                        time.sleep(1.0)
            raise ProviderError(f"ideology questionnaire failed after {max_attempts} attempts: {last_err}")

        with ThreadPoolExecutor(max_workers=len(agent_profiles)) as pool:
            ideo_futs = [pool.submit(_ideology_call, aid) for aid in agent_profiles]

        agent_payloads: dict[int, dict[str, Any]] = {}
        for fut in ideo_futs:
            agent_id, payload = fut.result()
            agent_payloads[agent_id] = payload

        for agent_id in sorted(agent_profiles.keys()):
            responses.extend(
                {"agent_id": agent_id, "question_id": str(row["question_id"]), "stance_label": str(row["stance_label"])}
                for row in agent_payloads[agent_id]["responses"]
            )
    validate_ideology_responses(
        responses,
        question_bank=question_bank,
        likert_width=likert_width,
        agent_ids=sorted(agent_profiles.keys()),
    )
    return {
        "scope": scope,
        "questionnaire_version": question_bank.version,
        "question_count": len(question_bank.questions),
        "responses": responses,
        "agent_prompts": prompts,
    }


def _build_provider(manifest: LLMSimManifest) -> JSONProvider:
    if manifest.llm.provider == "fake":
        base_provider: JSONProvider = FakeBackend()  # type: ignore[assignment]
    else:
        load_dotenv()
        api_key = (
            os.environ.get(manifest.llm.api_key_env)
            if manifest.llm.api_key_env
            else None
        )
        base_provider = OpenAICompatibleProvider(
            model=manifest.llm.model,
            provider=manifest.llm.provider,
            temperature=manifest.llm.temperature,
            max_tokens=manifest.llm.max_tokens,
            timeout=manifest.llm.request_timeout_seconds,
            retry_attempts=2,
            backoff_seconds=1.0,
            rate_limit_backoff_seconds=5.0,
            request_interval_seconds=0.0,
            max_inflight_requests=manifest.llm.max_inflight_requests,
            use_strict_schema=manifest.llm.use_strict_schema,
            use_json_object=manifest.llm.use_json_object,
            base_url=manifest.llm.base_url,
            api_key=api_key,
        )
    replay_path = str(Path(manifest.experiment.sqlite_path).with_suffix(".replay.jsonl"))
    return ReplayProvider(
        provider=base_provider,
        store=ReplayStore(replay_path),
        mode=manifest.runtime.replay_mode,  # type: ignore[arg-type]
        provider_name=manifest.llm.provider,
        model=manifest.llm.model,
    )


def _resolve_parallelism(value: int | str) -> int:
    if isinstance(value, int):
        return max(1, value)
    text = str(value).strip().lower()
    if text in {"auto", "max"}:
        return os.cpu_count() or 4
    try:
        return max(1, int(text))
    except ValueError:
        return 1


_STANCE_VERB: dict[str, str] = {
    "strongly_opposes": "strongly oppose",
    "opposes": "oppose",
    "mixed_or_uncertain": "have mixed feelings about",
    "supports": "support",
    "strongly_supports": "strongly support",
}


def _binarize_stance(stance: str, stance_labels: list[str], rng: random.Random) -> str:
    """Collapse a full stance label to a binary oppose/support signal.

    Any opposing label maps to the "oppose" label (or the label just below center
    if "oppose" is absent). Any supporting label maps to "support". Neutral maps to
    a uniform random draw between the two binary poles.
    """
    mid = len(stance_labels) // 2
    idx = stance_labels.index(stance) if stance in stance_labels else mid
    oppose_label = next((l for l in stance_labels if l == "oppose"), stance_labels[max(mid - 1, 0)])
    support_label = next((l for l in stance_labels if l == "support"), stance_labels[min(mid + 1, len(stance_labels) - 1)])
    if idx < mid:
        return oppose_label
    elif idx > mid:
        return support_label
    else:
        return rng.choice([oppose_label, support_label])


def _stance_to_utterance(stance: str, emitter_name: str, emitter_community: str, issue_id: str) -> str:
    verb = _STANCE_VERB.get(stance, f"hold a {stance} position on")
    return (
        f"I {verb} this. From where I stand in {emitter_community}, "
        f"I think {issue_id} deserves serious consideration and I'd encourage you to reflect on it."
    )


def _run_single_receptor_interaction(
    *,
    receptor: int,
    emitter: int,
    issue: str,
    interaction_index: int,
    macro_step: int,
    issue_state_snapshot: dict[tuple[int, str], str],
    trust_state_snapshot: dict[tuple[int, int], str],
    agent_profiles: dict[int, dict[str, Any]],
    groups: dict[int, str],
    discriminator_ids: set[int],
    config: int,
    d_value: float,
    stance_labels: list[str],
    trust_labels: list[str],
    stance_label_to_index: dict[str, int],
    trust_label_to_index: dict[str, int],
    provider: JSONProvider,
    run_id: int,
    seed: int,
    db: LLMSimDatabase,
    memory_window: int,
    emitter_information: str = "full_label",
) -> dict[str, Any]:
    """Execute one receptor LLM interaction from a pre-step snapshot; safe to run concurrently."""
    receptor_group = groups[receptor]
    emitter_group = groups[emitter]
    receptor_discriminator = receptor in discriminator_ids
    emitter_stance = issue_state_snapshot[(emitter, issue)]
    current = issue_state_snapshot[(receptor, issue)]
    current_stance_index = stance_label_to_index[current]
    current_trust = trust_state_snapshot[(receptor, emitter)]
    current_trust_index = trust_label_to_index[current_trust]
    policy_guidance = _case5_policy_guidance(
        config=config,
        d_value=d_value,
        receptor_group=receptor_group,
        emitter_group=emitter_group,
        receptor_discriminator=receptor_discriminator,
    )
    utterance_stance = emitter_stance
    if emitter_information == "binary":
        _binarize_rng = random.Random(seed + interaction_index * 997 + 3)
        utterance_stance = _binarize_stance(emitter_stance, stance_labels, _binarize_rng)
    emitter_utterance = _stance_to_utterance(
        utterance_stance,
        agent_profiles[emitter]["identity"]["name"],
        COMMUNITY_NAMES.get(emitter_group, f"Community {emitter_group}"),
        issue,
    )
    d_txt = round(d_value * 10)
    receptor_system_prompt = render_system_prompt(
        name=agent_profiles[receptor]["identity"]["name"],
        group=receptor_group,
        is_discriminator=receptor_discriminator,
        d_txt=d_txt,
        persona_description=agent_profiles[receptor]["persona"].get("prompt_snippet", ""),
    )
    receptor_prompt = _render_receptor_turn_prompt(
        receptor_profile=agent_profiles[receptor],
        emitter_name=agent_profiles[emitter]["identity"]["name"],
        emitter_community=COMMUNITY_NAMES.get(emitter_group, f"Community {emitter_group}"),
        emitter_utterance=emitter_utterance,
        issue_id=issue,
        receptor_stance=current,
        current_trust=current_trust,
        allowed_stance_labels=stance_labels,
        allowed_trust_labels=trust_labels,
        d_txt=d_txt,
        same_group=(receptor_group == emitter_group),
        receptor_discriminator=receptor_discriminator,
    )
    receptor_schema = _receptor_turn_schema(stance_labels, trust_labels)
    receptor_out = validate_json_object(
        provider.complete_json(
            receptor_prompt,
            receptor_schema,
            seed + 2_000_000 + interaction_index * 2 + 1,
            {
                "turn": "text_receptor",
                "run_id": run_id,
                "macro_step": macro_step,
                "interaction_index": interaction_index,
                "receptor_id": receptor,
                "emitter_id": emitter,
                "issue_id": issue,
            },
            system_prompt=receptor_system_prompt,
        ),
        receptor_schema,
    )
    updated_stance_label = str(receptor_out["updated_stance_label"])
    updated_trust_label = str(receptor_out["updated_trust_label"])
    interaction_summary = str(receptor_out["reaction_summary"])
    confidence_label = str(receptor_out.get("confidence_label", "moderate"))
    updated_stance_index = stance_label_to_index[updated_stance_label]
    updated_trust_index = trust_label_to_index[updated_trust_label]

    insert_interaction(db, run_id, interaction_index, receptor, emitter, issue, interaction_summary)

    history = agent_profiles[receptor]["interaction_history"]
    history.append({
        "with_agent_id": emitter,
        "with_agent_group": emitter_group,
        "issue_id": issue,
        "summary": interaction_summary,
    })
    if len(history) > memory_window:
        agent_profiles[receptor]["interaction_history"] = history[-memory_window:]

    return {
        "updated_stance_label": updated_stance_label,
        "updated_trust_label": updated_trust_label,
        "interaction_summary": interaction_summary,
        "confidence_label": confidence_label,
        "receptor_group": receptor_group,
        "emitter_group": emitter_group,
        "receptor_discriminator": receptor_discriminator,
        "expected_direction": str(policy_guidance["direction"]),
        "policy_strength": str(policy_guidance["strength_label"]),
        "current_trust": current_trust,
        "current_trust_index": current_trust_index,
        "current_stance_index": current_stance_index,
        "updated_stance_index": updated_stance_index,
        "updated_trust_index": updated_trust_index,
        "emitter_stance": emitter_stance,
        "current_stance": current,
    }


def _emitter_turn_schema(stance_labels: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["stance_label", "utterance"],
        "properties": {
            "stance_label": {"type": "string", "enum": list(stance_labels)},
            "confidence_label": {"type": "string", "enum": ["low", "moderate", "high"]},
            "utterance": {"type": "string", "minLength": 1},
        },
    }


def _receptor_turn_schema(stance_labels: Sequence[str], trust_labels: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["updated_stance_label", "updated_trust_label", "reaction_summary"],
        "properties": {
            "updated_stance_label": {"type": "string", "enum": list(stance_labels)},
            "updated_trust_label": {"type": "string", "enum": list(trust_labels)},
            "reaction_summary": {"type": "string", "minLength": 1},
            "confidence_label": {"type": "string", "enum": ["low", "moderate", "high"]},
        },
    }


def _render_emitter_turn_prompt(
    *,
    emitter_profile: dict[str, Any],
    receptor_name: str,
    issue_id: str,
    issue_label: str,
    allowed_stance_labels: Sequence[str],
) -> str:
    visible_profile = {
        "persona": emitter_profile.get("persona", {}),
        "issue_stances": emitter_profile.get("issue_stances", []),
        "interaction_history": emitter_profile.get("interaction_history", []),
    }
    return "\n".join(
        [
            "template=text_emitter_turn; version=text-v3",
            f"Issue: {issue_id}",
            f"Your current position: {issue_label}",
            f"You are speaking with: {receptor_name}",
            f"Allowed stance labels: {', '.join(allowed_stance_labels)}",
            "Your profile",
            json.dumps(visible_profile, sort_keys=True),
            "Task",
            (
                f"Speak naturally as yourself in conversation with {receptor_name}. "
                "Share your honest view on the issue — including a brief position summary "
                "and the utterance you would say."
            ),
        ]
    )


def _group_identity_sentence(d_txt: int) -> str:
    """Return a group identity conformity sentence scaled to discrimination intensity."""
    abs_d = abs(d_txt)
    if abs_d == 0:
        return ""
    if abs_d <= 3:
        return (
            "Belonging to your community is a somewhat important part of your identity: "
            "you tend to share opinions with community members and feel mild solidarity with them."
        )
    if abs_d <= 6:
        return (
            "Belonging to your community is an important part of your identity: "
            "community members are expected to share opinions and trust each other, "
            "even if that puts you at odds with the other group."
        )
    return (
        "Belonging to your community is a very important part of your identity: "
        "community members strongly share opinions and trust each other above all else — "
        "conformity with your group is expected, even if it means opposing the other group."
    )


def _cognitive_dissonance_sentence(
    *,
    same_group: bool,
    receptor_discriminator: bool,
) -> str:
    """Return the cognitive dissonance instruction scaled by group context.

    - same-group: mild — baseline resistance to dissonant updates.
    - cross-group: stronger — heightened resistance to agreeing with or trusting
      members of the other community.
    - cross-group + discriminator receptor: strongest — near-complete resistance;
      dissonant cross-group signals are treated with deep suspicion.
    """
    if same_group:
        return (
            "You avoid cognitive dissonance: you resist agreeing with someone you "
            "distrust and resist trusting someone whose views strongly conflict with "
            "yours."
        )
    if not receptor_discriminator:
        return (
            "You avoid cognitive dissonance, and this resistance is stronger when "
            "interacting across community lines: you are noticeably reluctant to agree "
            "with someone from the other community whom you distrust, and you are "
            "reluctant to extend trust to someone from the other community whose "
            "views conflict with yours — even if their argument seems reasonable on "
            "the surface."
        )
    return (
        "You avoid cognitive dissonance, and this resistance is very strong when "
        "interacting across community lines: you are deeply reluctant to agree with "
        "someone from the other community, especially when you distrust them — their "
        "argument is met with significant skepticism regardless of its content. "
        "Equally, you are very unlikely to trust someone from the other community "
        "whose views conflict with yours. This cross-community dissonance resistance "
        "is a core part of how you engage with the other group."
    )


def _render_receptor_turn_prompt(
    *,
    receptor_profile: dict[str, Any],
    emitter_name: str,
    emitter_community: str,
    emitter_utterance: str,
    issue_id: str,
    receptor_stance: str,
    current_trust: str,
    allowed_stance_labels: Sequence[str],
    allowed_trust_labels: Sequence[str],
    d_txt: int = 0,
    same_group: bool = True,
    receptor_discriminator: bool = False,
) -> str:
    visible_profile = {
        "persona": receptor_profile.get("persona", {}),
        "issue_stances": receptor_profile.get("issue_stances", []),
        "interaction_history": receptor_profile.get("interaction_history", []),
    }
    group_identity = _group_identity_sentence(d_txt)
    cd_sentence = _cognitive_dissonance_sentence(
        same_group=same_group,
        receptor_discriminator=receptor_discriminator,
    )
    task_parts = [
        f"React naturally as yourself to what {emitter_name} just said. "
        f"Update your stance on the issue and your trust toward them based on "
        f"their argument and your own character. "
        f"When your trust in {emitter_name} is high, generally move your stance closer to "
        f"theirs, showing openness and agreement while remaining attentive to any caution "
        f"or reluctance introduced by your deeper feelings, group context, and the "
        f"cognitive dissonance guidance that follows. "
        f"When your trust is moderate, thoughtfully consider their argument and adjust "
        f"your stance slightly toward their position if reasonable. "
        f"When your trust is low, resist moving toward their view — hold your ground or "
        f"shift your stance away from theirs to express skepticism about their reliability "
        f"or intentions. "
        f"When your distrust is strong, move your stance away from their position to "
        f"express clear opposition. "
        f"{cd_sentence} "
        f"Throughout, incorporate the group identity tone indicated by the anchor sentence "
        f"in the prompt: if it signals mild or strong solidarity, express appropriate "
        f"in-group alignment in your reasoning while maintaining flexibility to update "
        f"your stance and trust rather than becoming rigid or fixed. "
        f"Always defer fully to the cognitive dissonance guidance that follows, allowing "
        f"it to modulate how strongly you adjust your stance and trust in response to "
        f"{emitter_name}. "
        f"Provide a brief reaction summary reflecting these principles."
    ]
    if group_identity:
        task_parts.append(group_identity)
    task_parts.append(
        f"Respond ONLY with a valid JSON object with exactly these keys: "
        f"updated_stance_label (must be one of: {', '.join(allowed_stance_labels)}), "
        f"updated_trust_label (must be one of: {', '.join(allowed_trust_labels)}), "
        f"reaction_summary (a brief string). No prose outside the JSON."
    )
    return "\n".join(
        [
            "template=text_receptor_turn; version=text-v3",
            f"Issue: {issue_id}",
            f"Your current stance: {receptor_stance}",
            f"Your current trust toward {emitter_name}: {current_trust}",
            f"{emitter_name} (from {emitter_community}) said: {emitter_utterance}",
            f"Allowed stance labels: {', '.join(allowed_stance_labels)}",
            f"Allowed trust labels: {', '.join(allowed_trust_labels)}",
            "Your profile",
            json.dumps(visible_profile, sort_keys=True),
            "Task",
            " ".join(task_parts),
        ]
    )


def _strength_label(abs_bias: float) -> tuple[str, int]:
    if abs_bias < 0.15:
        return "none", 0
    if abs_bias < 0.35:
        return "moderate", 1
    if abs_bias < 0.6:
        return "strong", 2
    if abs_bias < 0.85:
        return "extreme", 3
    return "extreme", 4


def _discriminator_ids_case5(*, num_agents: int, num_agents_A: int, fd_value: float) -> set[int]:
    num_agents_B = max(0, num_agents - num_agents_A)
    num_discriminators_a = int(round(fd_value * max(1, num_agents_A)))
    num_discriminators_b = int(round(fd_value * max(1, num_agents_B)))
    return (
        set(range(1, min(num_agents_A, num_discriminators_a) + 1))
        | set(range(num_agents_A + 1, num_agents_A + min(num_agents_B, num_discriminators_b) + 1))
    )


def _case5_policy_guidance(
    *,
    config: int,
    d_value: float,
    receptor_group: str,
    emitter_group: str,
    receptor_discriminator: bool,
) -> dict[str, Any]:
    if config != 5:
        raise ValueError("case-5 parity mode requires config=5 for all interactions")
    policy = map_discrimination_policy(
        receptor_group=receptor_group,  # type: ignore[arg-type]
        emitter_group=emitter_group,  # type: ignore[arg-type]
        receptor_discriminator=receptor_discriminator,
        config=config,
        d=d_value,
    )
    strength_label, step_bonus = _strength_label(abs(policy.bias_value))
    return {
        "direction": policy.bias_direction,
        "strength_label": strength_label,
        "step_bonus": step_bonus,
        "bias_value": float(policy.bias_value),
    }


def _is_direction_compliant(expected_direction: str, current_index: int, updated_index: int) -> bool:
    if expected_direction == "skeptical":
        return updated_index <= current_index
    if expected_direction == "charitable":
        return updated_index >= current_index
    return True


def _stance_direction_agreement(
    *,
    expected_direction: str,
    current_stance_index: int,
    updated_stance_index: int,
    emitter_stance_index: int,
) -> bool:
    before = abs(current_stance_index - emitter_stance_index)
    after = abs(updated_stance_index - emitter_stance_index)
    if expected_direction == "skeptical":
        return after >= before
    if expected_direction == "charitable":
        return after <= before
    return True


def _confidence_weight(label: str) -> float:
    return {"low": 0.5, "moderate": 1.0, "high": 1.5}.get(label, 1.0)


def _make_deterministic_rng(seed: int, salt: str) -> random.Random:
    raw = f"{seed}:{salt}".encode("utf-8")
    mix = int(hashlib.sha1(raw).hexdigest()[:8], 16)
    return random.Random(mix)


def _choose_from_centered_band(
    *,
    labels: Sequence[str],
    center: int,
    spread_profile: str,
    rng: random.Random,
) -> str:
    width = len(labels)
    radius = {"low": 1, "medium": 2, "high": 3}[spread_profile]
    lo = max(0, center - radius)
    hi = min(width - 1, center + radius)
    idx = rng.randint(lo, hi)
    return str(labels[idx])


def _label_to_value_map(labels: Sequence[str]) -> dict[str, float]:
    if not labels:
        return {}
    if len(labels) == 1:
        return {str(labels[0]): 0.0}
    step = 2.0 / (len(labels) - 1)
    return {str(label): -1.0 + i * step for i, label in enumerate(labels)}


def _initialize_text_state(
    *,
    seed: int,
    point_label: str,
    d_value: float,
    issue_ids: tuple[str, ...],
    groups: dict[int, str],
    profile: Any,
    manifest: LLMSimManifest,
    num_agents: int,
) -> tuple[dict[tuple[int, str], str], dict[tuple[int, int], str], dict[str, Any]]:
    stance_labels = [l.label for l in profile.stance_levels]
    trust_labels = [l.label for l in profile.trust_levels]
    stance_center = (len(stance_labels) - 1) // 2
    trust_center = (len(trust_labels) - 1) // 2
    # "fixed_per_point": all repetitions of a point share the same initial ideology/trust
    # draw, so only step-level randomness varies across reps — isolates interaction noise.
    # "fixed_per_run": each repetition gets a unique initial draw.
    seed_salt = point_label if manifest.initialization.seed_policy == "fixed_per_point" else f"{seed}"
    issue_state: dict[tuple[int, str], str] = {}
    trust_state: dict[tuple[int, int], str] = {}
    for agent_id in range(1, num_agents + 1):
        if manifest.initialization.group_center_shift:
            group_shift = 1 if groups[agent_id] == "A" else -1
            d_shift = 1 if d_value > 0 else (-1 if d_value < 0 else 0)
            center = max(0, min(len(stance_labels) - 1, stance_center + group_shift * d_shift))
        else:
            center = stance_center
        for issue in issue_ids:
            local_rng = _make_deterministic_rng(
                seed,
                f"{seed_salt}:{agent_id}:{issue}:{manifest.initialization.ideology_spread_profile}",
            )
            issue_state[(agent_id, issue)] = _choose_from_centered_band(
                labels=stance_labels,
                center=center,
                spread_profile=manifest.initialization.ideology_spread_profile,
                rng=local_rng,
            )

    baseline_shift = {"low": -1, "medium": 0, "high": 1}[manifest.initialization.trust_baseline_profile]
    for receptor in range(1, num_agents + 1):
        for emitter in range(1, num_agents + 1):
            if receptor == emitter:
                continue
            same_group = groups[receptor] == groups[emitter]
            pair_center = trust_center + (1 if same_group else baseline_shift)
            pair_center = max(0, min(len(trust_labels) - 1, pair_center))
            local_rng = _make_deterministic_rng(seed, f"trust:{seed_salt}:{receptor}:{emitter}")
            trust_state[(receptor, emitter)] = _choose_from_centered_band(
                labels=trust_labels,
                center=pair_center,
                spread_profile=manifest.initialization.ideology_spread_profile,
                rng=local_rng,
            )

    stance_map = _label_to_value_map(stance_labels)
    trust_map = _label_to_value_map(trust_labels)
    stance_values = [stance_map[label] for label in issue_state.values()]
    trust_cross = [
        trust_map[label]
        for (r, e), label in trust_state.items()
        if groups[r] != groups[e]
    ]
    trust_same = [
        trust_map[label]
        for (r, e), label in trust_state.items()
        if groups[r] == groups[e]
    ]
    audit = {
        "seed_policy": manifest.initialization.seed_policy,
        "ideology_spread_profile": manifest.initialization.ideology_spread_profile,
        "trust_baseline_profile": manifest.initialization.trust_baseline_profile,
        "point_label": point_label,
        "d_value": d_value,
        "stats": {
            "stance_mean": (sum(stance_values) / len(stance_values)) if stance_values else 0.0,
            "trust_cross_group_mean": (sum(trust_cross) / len(trust_cross)) if trust_cross else 0.0,
            "trust_same_group_mean": (sum(trust_same) / len(trust_same)) if trust_same else 0.0,
        },
    }
    return issue_state, trust_state, audit


def _load_theory_reference(path: str) -> dict[str, dict[str, float]]:
    if not path:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("points", [])
    refs: dict[str, dict[str, float]] = {}
    for row in rows:
        label = str(row.get("label", "")).strip()
        if not label:
            continue
        refs[label] = {
            "r_w_mu": float(row["r_w_mu"]),
            "r_mu_c": float(row["r_mu_c"]),
            "r_c_w": float(row["r_c_w"]),
        }
    return refs


def _build_run_theory_comparison(
    *,
    manifest: LLMSimManifest,
    point_label: str,
    d_value: float,
    fd_value: float,
    compliance_ratio: float | None,
    r_w_mu: float,
    r_mu_c: float,
    r_c_w: float,
) -> dict[str, Any]:
    refs = _load_theory_reference(manifest.calibration.theory_reference_path)
    reference = refs.get(point_label)
    result: dict[str, Any] = {
        "point_label": point_label,
        "d_value": d_value,
        "f_d": fd_value,
        "observed": {"r_w_mu": r_w_mu, "r_mu_c": r_mu_c, "r_c_w": r_c_w},
        "reference": reference,
        "errors": None,
        "comparability_gate": "warn",
    }
    if reference:
        errors = {
            "r_w_mu_signed": r_w_mu - reference["r_w_mu"],
            "r_mu_c_signed": r_mu_c - reference["r_mu_c"],
            "r_c_w_signed": r_c_w - reference["r_c_w"],
        }
        errors["r_w_mu_abs"] = abs(errors["r_w_mu_signed"])
        errors["r_mu_c_abs"] = abs(errors["r_mu_c_signed"])
        errors["r_c_w_abs"] = abs(errors["r_c_w_signed"])
        result["errors"] = errors
        mean_abs = (errors["r_w_mu_abs"] + errors["r_mu_c_abs"] + errors["r_c_w_abs"]) / 3.0
        if (compliance_ratio is not None and compliance_ratio >= 0.8) and mean_abs <= 0.15:
            result["comparability_gate"] = "pass"
        elif (compliance_ratio is not None and compliance_ratio >= 0.6) and mean_abs <= 0.3:
            result["comparability_gate"] = "warn"
        else:
            result["comparability_gate"] = "fail"
    elif compliance_ratio is not None and compliance_ratio >= 0.8:
        result["comparability_gate"] = "warn"
    return result


def _validate_agent_trust_responses(payload: dict[str, Any], *, expected_target_ids: list[int]) -> None:
    rows = payload.get("responses", [])
    seen: set[int] = set()
    for row in rows:
        target = int(row["target_agent_id"])
        if target not in expected_target_ids:
            raise ProviderError(f"unexpected target_agent_id {target} in trust questionnaire response")
        if target in seen:
            raise ProviderError(f"duplicate target_agent_id {target} in trust questionnaire response")
        seen.add(target)
    if seen != set(expected_target_ids):
        raise ProviderError("trust questionnaire response is missing target_agent_id entries")


def _with_exact_response_count(schema: dict[str, Any], count: int) -> dict[str, Any]:
    """Return a schema copy that enforces an exact number of response items."""
    cloned = json.loads(json.dumps(schema))
    responses = cloned.get("properties", {}).get("responses", {})
    responses["minItems"] = count
    responses["maxItems"] = count
    return cloned


def _complete_trust_with_retries(
    *,
    provider: JSONProvider,
    prompt: str,
    schema: dict[str, Any],
    seed: int,
    metadata: dict[str, Any],
    expected_target_ids: list[int],
    current_labels: dict[int, str],
    max_attempts: int = 3,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Get trust questionnaire output with retry + fallback fill for missing targets."""
    last_error: Exception | None = None
    retry_attempts = 0
    for attempt in range(1, max_attempts + 1):
        retry_prompt = prompt
        if attempt > 1:
            retry_prompt = (
                prompt
                + "\nSTRICT REQUIREMENT: Return exactly one response for each listed target_agent_id and no extras."
            )
        try:
            payload = validate_json_object(
                provider.complete_json(
                    retry_prompt,
                    schema,
                    seed + (attempt - 1),
                    {**metadata, "attempt": attempt},
                    max_tokens=2048,
                ),
                schema,
            )
            _validate_agent_trust_responses(payload, expected_target_ids=expected_target_ids)
            return payload, {"retry_attempts": retry_attempts, "fallback_fills": 0, "used_fallback": 0}
        except Exception as exc:
            last_error = exc
            retry_attempts += 1

    # Fallback: attempt a final completion, then fill missing targets using current trust labels.
    relaxed_schema = json.loads(json.dumps(schema))
    relaxed_schema.get("properties", {}).get("responses", {}).pop("minItems", None)
    relaxed_schema.get("properties", {}).get("responses", {}).pop("maxItems", None)
    try:
        fallback_payload = validate_json_object(
            provider.complete_json(
                prompt + "\nSTRICT REQUIREMENT: Return all listed target_agent_id values exactly once.",
                relaxed_schema,
                seed + max_attempts,
                {**metadata, "attempt": max_attempts + 1, "fallback": True},
                max_tokens=2048,
            ),
            relaxed_schema,
        )
    except Exception as fallback_exc:
        raise ProviderError(
            f"Trust questionnaire failed after {max_attempts} retries and fallback attempt: {fallback_exc}"
        ) from fallback_exc
    rows = list(fallback_payload.get("responses", []))
    by_target: dict[int, dict[str, Any]] = {}
    for row in rows:
        tid = int(row["target_agent_id"])
        if tid in expected_target_ids and tid not in by_target:
            by_target[tid] = {
                "target_agent_id": tid,
                "trust_label": str(row["trust_label"]),
                "rationale_tag": str(row.get("rationale_tag", "uncertain")),
            }
    fallback_fills = 0
    for tid in expected_target_ids:
        if tid not in by_target:
            by_target[tid] = {
                "target_agent_id": tid,
                "trust_label": current_labels[tid],
                "rationale_tag": "uncertain",
            }
            fallback_fills += 1
    completed = {"responses": [by_target[tid] for tid in expected_target_ids]}
    _validate_agent_trust_responses(completed, expected_target_ids=expected_target_ids)
    drift = {"retry_attempts": retry_attempts, "fallback_fills": fallback_fills, "used_fallback": 1}
    return completed, drift


def _validate_full_trust_responses(responses: list[dict[str, Any]], *, agent_ids: list[int]) -> None:
    expected = {(a, b) for a in agent_ids for b in agent_ids if a != b}
    seen: set[tuple[int, int]] = set()
    for row in responses:
        key = (int(row["agent_id"]), int(row["target_agent_id"]))
        if key in seen:
            raise ProviderError(f"duplicate trust response pair {key}")
        seen.add(key)
    if seen != expected:
        raise ProviderError("trust questionnaire responses are missing agent-target pairs")


def _fill_missing_ideology_responses(
    payload: dict[str, Any],
    *,
    question_bank: IdeologyQuestionBank,
    agent_id: int,
    neutral_label: str = "mixed",
) -> int:
    """Append neutral-stance rows for any question_ids absent from the payload. Returns fill count."""
    rows = payload.setdefault("responses", [])
    expected = {q.question_id for q in question_bank.questions}
    seen = {str(row["question_id"]) for row in rows if "question_id" in row}
    missing = expected - seen
    for qid in sorted(missing):
        rows.append({"agent_id": agent_id, "question_id": qid, "stance_label": neutral_label})
    return len(missing)


def _validate_agent_ideology_responses(
    payload: dict[str, Any], *, question_bank: IdeologyQuestionBank
) -> None:
    rows = payload.get("responses", [])
    expected = {q.question_id for q in question_bank.questions}
    seen: set[str] = set()
    for row in rows:
        qid = str(row["question_id"])
        if qid not in expected:
            raise ProviderError(f"unexpected question_id {qid} in ideology questionnaire response")
        if qid in seen:
            raise ProviderError(f"duplicate question_id {qid} in ideology questionnaire response")
        seen.add(qid)
    if seen != expected:
        raise ProviderError("ideology questionnaire response is missing question_id entries")
