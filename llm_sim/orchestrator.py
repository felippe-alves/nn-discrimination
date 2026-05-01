"""End-to-end fake/replay-compatible LLM simulation orchestration."""

from __future__ import annotations

import hashlib
import json
import os
import time
from copy import deepcopy
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any

from .backends.fake import FakeBackend, FakeTextEmbeddingProvider, FakeTextProjectionJudge
from .db import (
    LLMSimDatabase,
    get_run_progress,
    get_text_run_progress,
    initialize_manifest_runs,
    interaction_schedule_for_run,
    deferred_job_status,
    load_completed_run_ids,
    load_persona_cache_entry,
    load_run_ids,
    load_text_interaction_transcripts,
    load_text_run_checkpoint,
    record_interaction_boundary,
    record_text_interaction_boundaries,
    set_experiment_status,
    set_deferred_job_status,
    set_run_status,
    store_persona_cache_entry,
    store_agents,
    store_final_issue_stances,
    store_final_trust,
    store_final_text_issue_stances,
    store_final_text_latent_issue_stances,
    store_final_text_latent_trust,
    store_final_text_trust,
    store_metric_placeholder,
    store_text_agent_personas,
    store_text_issue_stance_history,
    store_text_latent_issue_history,
    store_text_latent_traits,
    store_text_latent_trust_history,
    store_text_metric_diagnostic,
    store_text_run_checkpoint,
    store_text_trust_history,
)
from .interaction import InteractionResult, run_interaction
from .env import load_dotenv
from .issues import Issue, JsonIssueLoader
from .julia_bridge import compute_llm_metrics, compute_missing_completed_run_metrics
from .manifest import LLMSimManifest, RunRecord, expand_runs
from .projection import ProviderTextProjectionJudge, project_text_run, project_text_run_secondary
from .projection import _metrics_from_projection
from .providers.openai_compat import OpenAICompatibleProvider
from .prompts import PROMPT_TEMPLATE_VERSION, render_initialization_prompt
from .schemas import INITIALIZATION_SCHEMA, validate_initialization_output
from .scale import label_for_value
from .state import AgentState, build_agent_identities, build_population
from .text_interaction import TextInteractionResult, run_text_interaction
from .text_prompts import (
    TEXT_PROMPT_TEMPLATE_VERSION,
    render_text_initial_stance_prompt,
    render_text_persona_prompt,
)
from .text_schemas import (
    TEXT_INITIAL_STANCE_SCHEMA,
    TEXT_PERSONA_SCHEMA,
    validate_text_initial_stance_output,
    validate_text_persona_output,
)
from .text_state import (
    DirectedTrustAttitude,
    IssueStanceNarrative,
    LatentTraits,
    PersonaProfile,
    TextAgentState,
    TextMemoryEntry,
    build_text_population,
    controlled_initial_stance,
    deterministic_latent_traits,
    label_for_latent_stance,
    label_for_latent_trust,
)


@dataclass(frozen=True)
class ExecutionReport:
    experiment_id: int
    planned_runs: int
    completed_runs: int
    skipped_runs: int
    failed_runs: int
    db_path: str


_TEXT_AGENT_TEMPLATE_CACHE: dict[str, list[TextAgentState]] = {}


def execute_manifest(manifest: LLMSimManifest, *, resume: bool = False) -> ExecutionReport:
    db = LLMSimDatabase(manifest.experiment.sqlite_path)
    experiment_id = initialize_manifest_runs(db, manifest, status="running")
    run_ids = load_run_ids(db, experiment_id)
    runs = expand_runs(manifest)

    completed = 0
    skipped = 0
    failed = 0
    workers = _parallelism_for_manifest(manifest)
    pending: list[tuple[RunRecord, int, int]] = []
    for index, run in enumerate(runs):
        run_id = _run_id_for(run_ids, run)
        progress = get_text_run_progress(db, run_id) if manifest.agent_state_mode == "text" else get_run_progress(db, run_id)
        if progress.status == "completed":
            skipped += 1
            continue
        pending.append((run, run_id, index))

    if workers == 1:
        for run, run_id, _index in pending:
            status = _execute_manifest_run(db, manifest, run, run_id)
            if status == "completed":
                completed += 1
            else:
                failed += 1
                if manifest.runtime.fatal_threshold and failed >= manifest.runtime.fatal_threshold:
                    break
    else:
        future_to_run: dict[Future[str], tuple[RunRecord, int]] = {}
        next_index = 0
        with ThreadPoolExecutor(max_workers=workers) as executor:
            while next_index < len(pending) and len(future_to_run) < workers:
                run, run_id, _index = pending[next_index]
                future_to_run[executor.submit(_execute_manifest_run, db, manifest, run, run_id)] = (run, run_id)
                next_index += 1
            while future_to_run:
                done, _not_done = wait(future_to_run, return_when=FIRST_COMPLETED)
                for future in done:
                    _run, _run_id = future_to_run.pop(future)
                    status = future.result()
                    if status == "completed":
                        completed += 1
                    else:
                        failed += 1
                if manifest.runtime.fatal_threshold and failed >= manifest.runtime.fatal_threshold:
                    for future in future_to_run:
                        future.cancel()
                    break
                while next_index < len(pending) and len(future_to_run) < workers:
                    run, run_id, _index = pending[next_index]
                    future_to_run[executor.submit(_execute_manifest_run, db, manifest, run, run_id)] = (run, run_id)
                    next_index += 1

    set_experiment_status(db, experiment_id, "failed" if failed else "completed")
    return ExecutionReport(
        experiment_id=experiment_id,
        planned_runs=len(runs),
        completed_runs=completed,
        skipped_runs=skipped,
        failed_runs=failed,
        db_path=manifest.experiment.sqlite_path,
    )


def finalize_manifest(manifest: LLMSimManifest) -> ExecutionReport:
    db = LLMSimDatabase(manifest.experiment.sqlite_path)
    experiment_id = initialize_manifest_runs(db, manifest, status="running")
    completed_run_ids = load_completed_run_ids(db, experiment_id)
    if manifest.runtime.compute_metrics == "post_batch":
        compute_missing_completed_run_metrics(manifest.experiment.sqlite_path)
    completed_secondary = 0
    failed_secondary = 0
    if manifest.secondary_projection is not None and os.environ.get("LLM_SIM_SKIP_SECONDARY", "").strip() != "1":
        for run_id in completed_run_ids:
            status = deferred_job_status(db, run_id, job_type="secondary_projection")
            if manifest.runtime.secondary_projection_mode != "post_batch" and status != "pending":
                continue
            if status == "completed":
                continue
            try:
                project_text_run_secondary(
                    db,
                    run_id,
                    manifest.secondary_projection,
                    judge=(
                        _projection_judge_for_config(manifest, manifest.secondary_projection)
                        if manifest.secondary_projection.method == "judge"
                        else None
                    ),
                    embedding_provider=FakeTextEmbeddingProvider() if manifest.secondary_projection.method == "embedding" else None,
                    seed=manifest.runtime.base_seed + run_id + 1000003,
                    use_cache=manifest.runtime.enable_projection_cache,
                )
                set_deferred_job_status(db, run_id, job_type="secondary_projection", status="completed")
                completed_secondary += 1
            except Exception as exc:
                set_deferred_job_status(db, run_id, job_type="secondary_projection", status="failed", details=str(exc))
                failed_secondary += 1
    final_status = "failed" if failed_secondary else "completed"
    set_experiment_status(db, experiment_id, final_status)
    return ExecutionReport(
        experiment_id=experiment_id,
        planned_runs=len(expand_runs(manifest)),
        completed_runs=completed_secondary,
        skipped_runs=0,
        failed_runs=failed_secondary,
        db_path=manifest.experiment.sqlite_path,
    )


def _parallelism_for_manifest(manifest: LLMSimManifest) -> int:
    override = os.environ.get("LLM_SIM_PARALLELISM", "").strip()
    if override:
        try:
            return max(1, int(override))
        except ValueError as exc:
            raise ValueError("`LLM_SIM_PARALLELISM` must be a positive integer.") from exc
    if manifest.runtime.parallelism == "auto":
        return max(1, min(4, os.cpu_count() or 1))
    return max(1, int(manifest.runtime.parallelism))


def _execute_manifest_run(
    db: LLMSimDatabase,
    manifest: LLMSimManifest,
    run: RunRecord,
    run_id: int,
) -> str:
    try:
        progress = get_text_run_progress(db, run_id) if manifest.agent_state_mode == "text" else get_run_progress(db, run_id)
        if manifest.agent_state_mode == "text":
            _execute_text_run(
                db,
                manifest,
                run,
                run_id,
                next_interaction_index=progress.next_interaction_index,
            )
        else:
            _execute_run(db, manifest, run, run_id, persisted_interactions=progress.persisted_interactions)
        return "completed"
    except Exception as exc:
        set_run_status(db, run_id, "failed", error_text=str(exc))
        return "failed"


def _execute_run(
    db: LLMSimDatabase,
    manifest: LLMSimManifest,
    run: RunRecord,
    run_id: int,
    *,
    persisted_interactions: int,
) -> None:
    started = time.monotonic()
    set_run_status(db, run_id, "running")
    bank = JsonIssueLoader().load(manifest.issues.bank_path, expected_version=manifest.issues.bank_version)
    issues = list(bank.issues[: run.point.num_issues])
    if len(issues) < run.point.num_issues:
        raise ValueError("issue bank does not contain enough issues for run point.")

    provider = _provider_for_manifest(manifest)
    agents = _initialize_agents(manifest, run, issues, provider)
    schedule = interaction_schedule_for_run(manifest, run)
    issue_prompts = {issue.issue_id: issue.prompt for issue in issues}

    for interaction_index, scheduled in enumerate(schedule, start=1):
        receptor = _find_agent(agents, scheduled.receptor_id)
        stance_before = receptor.issue_stances[scheduled.issue_id]
        trust_before = receptor.trust_out[scheduled.emitter_id]
        result = run_interaction(
            agents=agents,
            receptor_id=scheduled.receptor_id,
            emitter_id=scheduled.emitter_id,
            issue_id=scheduled.issue_id,
            issue_prompt=issue_prompts[scheduled.issue_id],
            config=run.point.config,
            d=run.point.d_value,
            provider=provider,
            seed=run.seed + interaction_index * 2,
            step=interaction_index,
        )
        if interaction_index > persisted_interactions:
            record_interaction_boundary(
                db,
                run_id,
                interaction_index,
                scheduled,
                payload=_interaction_payload(
                    manifest,
                    result,
                    stance_before=stance_before,
                    trust_before=trust_before,
                ),
            )

    _store_final_state(db, run_id, agents)
    store_metric_placeholder(db, run_id, metric_status="pending")
    set_run_status(db, run_id, "completed", elapsed_seconds=time.monotonic() - started)


def _execute_text_run(
    db: LLMSimDatabase,
    manifest: LLMSimManifest,
    run: RunRecord,
    run_id: int,
    *,
    next_interaction_index: int,
) -> None:
    started = time.monotonic()
    set_run_status(db, run_id, "running")
    bank = JsonIssueLoader().load(manifest.issues.bank_path, expected_version=manifest.issues.bank_version)
    issues = list(bank.issues[: run.point.num_issues])
    if len(issues) < run.point.num_issues:
        raise ValueError("issue bank does not contain enough issues for run point.")

    provider = _provider_for_manifest(manifest)
    persona_provider = _provider_for_text_persona(manifest)
    agents = _initialize_text_agents(db, manifest, run, run_id, issues, provider, persona_provider)
    schedule = interaction_schedule_for_run(manifest, run)
    issue_prompts = {issue.issue_id: issue.prompt for issue in issues}
    if next_interaction_index > 1:
        checkpoint = load_text_run_checkpoint(db, run_id)
        if checkpoint is not None and checkpoint[0] >= next_interaction_index - 1:
            _restore_text_state_from_checkpoint(agents, checkpoint[1])
        else:
            _restore_text_state_from_transcripts(
                agents,
                load_text_interaction_transcripts(db, run_id),
                before_interaction_index=next_interaction_index,
            )

    batched_interactions: list[tuple[Any, dict[str, Any]]] = []
    batched_stances: list[tuple[int, int, IssueStanceNarrative, str]] = []
    batched_latent_stances: list[tuple[int, int, str, float, str]] = []
    batched_trust: list[tuple[int, DirectedTrustAttitude, str]] = []
    batched_latent_trust: list[tuple[int, int, int, float, str]] = []
    active_macro_step: int | None = None

    def flush_macro_step() -> None:
        nonlocal batched_interactions, batched_stances, batched_latent_stances, batched_trust, batched_latent_trust
        if not batched_interactions:
            return
        record_text_interaction_boundaries(db, run_id, batched_interactions)
        store_text_issue_stance_history(db, run_id, batched_stances)
        store_text_latent_issue_history(db, run_id, batched_latent_stances)
        store_text_trust_history(db, run_id, batched_trust)
        store_text_latent_trust_history(db, run_id, batched_latent_trust)
        batched_interactions = []
        batched_stances = []
        batched_latent_stances = []
        batched_trust = []
        batched_latent_trust = []

    for interaction_index, scheduled in enumerate(schedule, start=1):
        if interaction_index < next_interaction_index:
            continue
        if active_macro_step is None:
            active_macro_step = scheduled.macro_step
        elif scheduled.macro_step != active_macro_step:
            flush_macro_step()
            active_macro_step = scheduled.macro_step
        receptor = _find_text_agent(agents, scheduled.receptor_id)
        stance_before = receptor.issue_stances[scheduled.issue_id]
        trust_before = receptor.trust_out[scheduled.emitter_id]
        result = run_text_interaction(
            agents=agents,
            receptor_id=scheduled.receptor_id,
            emitter_id=scheduled.emitter_id,
            issue_id=scheduled.issue_id,
            issue_prompt=issue_prompts[scheduled.issue_id],
            config=run.point.config,
            d=run.point.d_value,
            provider=provider,
            seed=run.seed + interaction_index * 2,
            step=interaction_index,
        )
        payload = _text_interaction_payload(
            manifest,
            result,
            stance_before=stance_before,
            trust_before=trust_before,
        )
        payload["interaction_index"] = interaction_index
        batched_interactions.append((scheduled, payload))
        batched_stances.append(
            (interaction_index, scheduled.receptor_id, receptor.issue_stances[scheduled.issue_id], "interaction")
        )
        batched_latent_stances.append(
            (
                interaction_index,
                scheduled.receptor_id,
                scheduled.issue_id,
                receptor.latent_issue_stances[scheduled.issue_id],
                "interaction",
            )
        )
        batched_trust.append((interaction_index, receptor.trust_out[scheduled.emitter_id], "interaction"))
        batched_latent_trust.append(
            (
                interaction_index,
                receptor.agent_id,
                scheduled.emitter_id,
                receptor.latent_trust_out[scheduled.emitter_id],
                "interaction",
            )
        )
        store_text_run_checkpoint(
            db,
            run_id,
            interaction_index=interaction_index,
            state_json=_serialize_text_agents(agents),
        )

    flush_macro_step()

    _store_final_text_state(db, run_id, agents)
    projection_result = project_text_run(
        db,
        run_id,
        manifest.projection,
        judge=_projection_judge_for_manifest(manifest) if manifest.projection.method == "judge" else None,
        embedding_provider=FakeTextEmbeddingProvider() if manifest.projection.method == "embedding" else None,
        seed=run.seed,
        use_cache=manifest.runtime.enable_projection_cache,
    )
    projected_metrics = _projected_metrics_from_result(projection_result)
    secondary_enabled = (
        manifest.secondary_projection is not None
        and os.environ.get("LLM_SIM_SKIP_SECONDARY", "").strip() != "1"
    )
    if secondary_enabled and manifest.runtime.secondary_projection_mode == "inline":
        try:
            project_text_run_secondary(
                db,
                run_id,
                manifest.secondary_projection,
                judge=(
                    _projection_judge_for_config(manifest, manifest.secondary_projection)
                    if manifest.secondary_projection.method == "judge"
                    else None
                ),
                embedding_provider=FakeTextEmbeddingProvider() if manifest.secondary_projection.method == "embedding" else None,
                seed=run.seed + 1000003,
                use_cache=manifest.runtime.enable_projection_cache,
            )
            set_deferred_job_status(db, run_id, job_type="secondary_projection", status="completed")
        except Exception:
            set_deferred_job_status(db, run_id, job_type="secondary_projection", status="failed")
    elif secondary_enabled:
        set_deferred_job_status(db, run_id, job_type="secondary_projection", status="pending")

    store_metric_placeholder(db, run_id, metric_status="pending")
    if manifest.runtime.compute_metrics == "per_run":
        latent_metrics = compute_llm_metrics(manifest.experiment.sqlite_path, run_id, write=True)
        max_gap = max(
            abs(latent_metrics.r_w_mu - projected_metrics["r_w_mu"]),
            abs(latent_metrics.r_mu_c - projected_metrics["r_mu_c"]),
            abs(latent_metrics.r_c_w - projected_metrics["r_c_w"]),
        )
        store_text_metric_diagnostic(
            db,
            run_id,
            latent_r_w_mu=latent_metrics.r_w_mu,
            latent_r_mu_c=latent_metrics.r_mu_c,
            latent_r_c_w=latent_metrics.r_c_w,
            projected_r_w_mu=projected_metrics["r_w_mu"],
            projected_r_mu_c=projected_metrics["r_mu_c"],
            projected_r_c_w=projected_metrics["r_c_w"],
            max_abs_gap=max_gap,
            status="ok" if max_gap <= 0.35 else "calibration_failure",
        )
    set_run_status(db, run_id, "completed", elapsed_seconds=time.monotonic() - started)


def _initialize_agents(
    manifest: LLMSimManifest,
    run: RunRecord,
    issues: list[Issue],
    provider: FakeBackend,
) -> list[AgentState]:
    issue_ids = [issue.issue_id for issue in issues]
    identities = build_agent_identities(
        num_agents=manifest.population.num_agents,
        num_agents_A=manifest.population.num_agents_A,
        num_discriminators=run.point.num_discriminators,
    )
    agents = build_population(
        identities=identities,
        issue_ids=issue_ids,
        memory_window=manifest.population.memory_window,
    )
    issue_payload = [{"id": issue.issue_id, "prompt": issue.prompt} for issue in issues]
    for agent in agents:
        prompt = render_initialization_prompt(
            agent={
                "agent_id": agent.agent_id,
                "group": agent.group,
                "discriminator": agent.discriminator,
            },
            issues=issue_payload,
        )
        raw = provider.complete_json(
            prompt,
            INITIALIZATION_SCHEMA,
            run.seed + agent.agent_id,
            {"turn": "initialization", "agent_id": agent.agent_id},
        )
        agent.issue_stances.update(validate_initialization_output(raw, expected_issue_ids=issue_ids))
    return agents


def _initialize_text_agents(
    db: LLMSimDatabase,
    manifest: LLMSimManifest,
    run: RunRecord,
    run_id: int,
    issues: list[Issue],
    provider: FakeBackend,
    persona_provider: Any,
) -> list[TextAgentState]:
    issue_ids = [issue.issue_id for issue in issues]
    template_key = _text_agent_template_cache_key(manifest, run, issue_ids)
    if manifest.text_initialization.mode == "controlled" and template_key in _TEXT_AGENT_TEMPLATE_CACHE:
        agents = deepcopy(_TEXT_AGENT_TEMPLATE_CACHE[template_key])
    else:
        identities = build_agent_identities(
            num_agents=manifest.population.num_agents,
            num_agents_A=manifest.population.num_agents_A,
            num_discriminators=run.point.num_discriminators,
        )
        agents = build_text_population(
            identities=identities,
            issue_ids=issue_ids,
            memory_window=manifest.population.memory_window,
            persona_seed=run.seed,
        )
        if manifest.text_persona.generation_mode == "provider":
            for agent in agents:
                cache_key = _persona_cache_key(manifest, agent)
                cached_persona = (
                    load_persona_cache_entry(db, cache_key)
                    if manifest.runtime.enable_persona_cache
                    else None
                )
                if cached_persona is not None:
                    agent.persona = cached_persona
                else:
                    prompt = render_text_persona_prompt(
                        agent={
                            "agent_id": agent.agent_id,
                            "group": agent.group,
                            "discriminator": agent.discriminator,
                        },
                    )
                    raw = persona_provider.complete_json(
                        prompt,
                        TEXT_PERSONA_SCHEMA,
                        manifest.runtime.base_seed + agent.agent_id,
                        {"turn": "text_persona", "agent_id": agent.agent_id},
                    )
                    persona = validate_text_persona_output(raw)
                    agent.persona = PersonaProfile(
                        value_priorities=persona["value_priorities"],
                        communication_style=persona["communication_style"],
                        certainty_tendency=persona["certainty_tendency"],
                        openness_to_disagreement=persona["openness_to_disagreement"],
                        self_description=persona["self_description"],
                    )
                    if manifest.runtime.enable_persona_cache:
                        store_persona_cache_entry(
                            db,
                            cache_key,
                            agent.persona,
                            provider=manifest.text_persona.provider,
                            model=manifest.text_persona.model,
                            profile_version=manifest.text_persona.profile_version,
                            generation_mode=manifest.text_persona.generation_mode,
                            replay_path=manifest.text_persona.replay_path,
                        )
                agent.latent_traits = deterministic_latent_traits(agent.identity, seed=manifest.runtime.base_seed)
        elif manifest.text_persona.generation_mode not in {"fake", "replay"}:
            raise ValueError(f"unsupported text persona generation mode {manifest.text_persona.generation_mode!r}.")
        if manifest.text_initialization.mode == "controlled":
            for agent in agents:
                for issue_id in issue_ids:
                    stance = controlled_initial_stance(
                        agent.identity,
                        issue_id,
                        seed=manifest.runtime.base_seed,
                    )
                    agent.issue_stances[issue_id] = stance
                    agent.latent_issue_stances[issue_id] = _latent_stance_from_label(stance.stance_label)
            _TEXT_AGENT_TEMPLATE_CACHE[template_key] = deepcopy(agents)
        else:
            issue_payload = [{"issue_id": issue.issue_id, "prompt": issue.prompt} for issue in issues]
            for agent in agents:
                prompt = render_text_initial_stance_prompt(
                    agent={
                        "agent_id": agent.agent_id,
                        "group": agent.group,
                        "discriminator": agent.discriminator,
                    },
                    persona=agent.persona.to_dict(),
                    issues=issue_payload,
                )
                raw = provider.complete_json(
                    prompt,
                    TEXT_INITIAL_STANCE_SCHEMA,
                    run.seed + agent.agent_id,
                    {"turn": "text_initialization", "agent_id": agent.agent_id},
                )
                stances = validate_text_initial_stance_output(raw, expected_issue_ids=issue_ids)
                for issue_id, stance in stances.items():
                    agent.issue_stances[issue_id] = IssueStanceNarrative(
                        issue_id=issue_id,
                        stance_label=stance["stance_label"],
                        position_summary=stance["position_summary"],
                        rationale=stance["rationale"],
                        confidence_label=stance["confidence_label"],
                        last_updated_interaction=0,
                    )
                    agent.latent_issue_stances[issue_id] = _latent_stance_from_label(stance["stance_label"])
    persona_cache_keys = {agent.agent_id: _persona_cache_key(manifest, agent) for agent in agents}
    persona_cache_hits = {
        agent.agent_id: bool(manifest.runtime.enable_persona_cache and load_persona_cache_entry(db, persona_cache_keys[agent.agent_id]) is not None)
        for agent in agents
    }
    store_text_agent_personas(
        db,
        run_id,
        agents,
        provider=manifest.text_persona.provider,
        model=manifest.text_persona.model,
        profile_version=manifest.text_persona.profile_version,
        generation_mode=manifest.text_persona.generation_mode,
        replay_path=manifest.text_persona.replay_path,
        cache_keys=persona_cache_keys,
        cache_hits=persona_cache_hits,
    )
    store_text_latent_traits(db, run_id, [(agent.agent_id, agent.latent_traits) for agent in agents])
    store_text_issue_stance_history(
        db,
        run_id,
        [
            (0, agent.agent_id, stance, "initialization")
            for agent in agents
            for stance in agent.issue_stances.values()
        ],
    )
    store_text_latent_issue_history(
        db,
        run_id,
        [
            (0, agent.agent_id, issue_id, agent.latent_issue_stances[issue_id], "initialization")
            for agent in agents
            for issue_id in issue_ids
        ],
    )
    store_text_latent_trust_history(
        db,
        run_id,
        [
            (0, agent.agent_id, emitter_id, agent.latent_trust_out[emitter_id], "initialization")
            for agent in agents
            for emitter_id in agent.latent_trust_out
        ],
    )
    return agents


def _restore_text_state_from_transcripts(
    agents: list[TextAgentState],
    transcripts: list[dict[str, Any]],
    *,
    before_interaction_index: int,
) -> None:
    for item in transcripts:
        interaction_index = int(item["interaction_index"])
        if interaction_index >= before_interaction_index:
            continue
        receptor = _find_text_agent(agents, int(item["receptor_id"]))
        emitter_id = int(item["emitter_id"])
        issue_id = str(item["issue_id"])
        raw_response = item.get("raw_response") or {}
        receptor_payload = raw_response.get("receptor") if isinstance(raw_response, dict) else None
        latent_payload = raw_response.get("latent_update") if isinstance(raw_response, dict) else None
        if not isinstance(receptor_payload, dict):
            receptor_payload = {}
        if not isinstance(latent_payload, dict):
            latent_payload = {}
        stance_label = str(
            receptor_payload.get("updated_stance_label")
            or item.get("receptor_stance_label_after")
            or receptor.issue_stances[issue_id].stance_label
        )
        trust_label = str(
            receptor_payload.get("updated_trust_attitude_label")
            or item.get("trust_attitude_after")
            or receptor.trust_out[emitter_id].trust_attitude_label
        )
        receptor.issue_stances[issue_id] = IssueStanceNarrative(
            issue_id=issue_id,
            stance_label=stance_label,
            position_summary=str(
                receptor_payload.get("updated_position_summary")
                or f"Restored persisted stance label {stance_label.replace('_', ' ')}."
            ),
            rationale=str(
                receptor_payload.get("updated_stance_rationale")
                or "Restored from persisted text interaction transcript."
            ),
            confidence_label=str(receptor_payload.get("stance_confidence_label") or "moderate"),
            last_updated_interaction=interaction_index,
        )
        receptor.trust_out[emitter_id] = DirectedTrustAttitude(
            receptor_id=receptor.agent_id,
            emitter_id=emitter_id,
            trust_attitude_label=trust_label,
            trust_rationale=str(
                receptor_payload.get("trust_rationale")
                or "Restored from persisted text interaction transcript."
            ),
            confidence_label=str(receptor_payload.get("trust_confidence_label") or "moderate"),
            last_updated_interaction=interaction_index,
        )
        if "stance_after" in latent_payload:
            receptor.latent_issue_stances[issue_id] = float(latent_payload["stance_after"])
        else:
            receptor.latent_issue_stances[issue_id] = _latent_stance_from_label(stance_label)
        if "trust_after" in latent_payload:
            receptor.latent_trust_out[emitter_id] = float(latent_payload["trust_after"])
        memory_summary = str(
            receptor_payload.get("memory_summary")
            or item.get("memory_summary")
            or "Restored persisted interaction."
        )
        receptor.remember(
            TextMemoryEntry(
                step=interaction_index,
                receptor_id=receptor.agent_id,
                emitter_id=emitter_id,
                issue_id=issue_id,
                summary=memory_summary,
            )
        )


def _restore_text_state_from_checkpoint(agents: list[TextAgentState], state_json: str) -> None:
    payload = json.loads(state_json)
    by_agent = {agent.agent_id: agent for agent in agents}
    for item in payload["agents"]:
        agent = by_agent[int(item["agent_id"])]
        agent.issue_stances = {
            str(issue_id): IssueStanceNarrative(**dict(value))
            for issue_id, value in dict(item["issue_stances"]).items()
        }
        agent.trust_out = {
            int(emitter_id): DirectedTrustAttitude(**dict(value))
            for emitter_id, value in dict(item["trust_out"]).items()
        }
        agent.latent_issue_stances = {
            str(issue_id): float(value)
            for issue_id, value in dict(item["latent_issue_stances"]).items()
        }
        agent.latent_trust_out = {
            int(emitter_id): float(value)
            for emitter_id, value in dict(item["latent_trust_out"]).items()
        }
        agent.memory.clear()
        for entry in item["memory"]:
            agent.remember(TextMemoryEntry(**dict(entry)))


def _provider_for_manifest(manifest: LLMSimManifest) -> Any:
    return _provider_for(
        provider_name=manifest.llm.provider,
        model=manifest.llm.model,
        temperature=manifest.llm.temperature,
        max_tokens=manifest.llm.max_tokens,
        retry_policy=manifest.llm.retry_policy,
        max_inflight_requests=manifest.runtime.max_inflight_requests,
    )


def _provider_for_text_persona(manifest: LLMSimManifest) -> Any:
    if manifest.text_persona.generation_mode != "provider":
        return FakeBackend()
    return _provider_for(
        provider_name=manifest.text_persona.provider,
        model=manifest.text_persona.model,
        temperature=manifest.llm.temperature,
        max_tokens=manifest.llm.max_tokens,
        retry_policy=manifest.llm.retry_policy,
        max_inflight_requests=manifest.runtime.max_inflight_requests,
    )


def _projection_judge_for_manifest(manifest: LLMSimManifest) -> Any:
    return _projection_judge_for_config(manifest, manifest.projection)


def _projection_judge_for_config(manifest: LLMSimManifest, projection: Any) -> Any:
    if projection.provider == "fake":
        return FakeTextProjectionJudge()
    return ProviderTextProjectionJudge(
        _provider_for(
            provider_name=projection.provider,
            model=projection.model,
            temperature=manifest.llm.temperature,
            max_tokens=manifest.llm.max_tokens,
            retry_policy=manifest.llm.retry_policy,
            max_inflight_requests=manifest.runtime.max_inflight_requests,
        )
    )


def _provider_for(
    *,
    provider_name: str,
    model: str,
    temperature: float,
    max_tokens: int,
    retry_policy: dict[str, Any] | None = None,
    max_inflight_requests: int = 1,
) -> Any:
    retry_policy = retry_policy or {}
    if provider_name == "fake":
        provider = FakeBackend()
        provider.model = model
        return provider
    if provider_name == "openai_compat":
        return OpenAICompatibleProvider(
            provider=provider_name,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            retry_attempts=_retry_int(retry_policy, "attempts", 1),
            backoff_seconds=_retry_float(retry_policy, "backoff_seconds", 0.0),
            rate_limit_backoff_seconds=_retry_float(retry_policy, "rate_limit_backoff_seconds", 30.0),
            request_interval_seconds=_retry_float(retry_policy, "request_interval_seconds", 0.0),
            max_inflight_requests=max_inflight_requests,
        )
    if provider_name == "openrouter":
        load_dotenv()
        return OpenAICompatibleProvider(
            provider=provider_name,
            model=model,
            api_key=os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1",
            temperature=temperature,
            max_tokens=max_tokens,
            retry_attempts=_retry_int(retry_policy, "attempts", 1),
            backoff_seconds=_retry_float(retry_policy, "backoff_seconds", 0.0),
            rate_limit_backoff_seconds=_retry_float(retry_policy, "rate_limit_backoff_seconds", 30.0),
            request_interval_seconds=_retry_float(retry_policy, "request_interval_seconds", 1.0),
            max_inflight_requests=max_inflight_requests,
        )
    raise ValueError(
        "end-to-end orchestration supports provider='fake', provider='openai_compat', "
        "or provider='openrouter'."
    )


def _retry_int(policy: dict[str, Any], key: str, default: int) -> int:
    value = policy.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return max(1, value)


def _retry_float(policy: dict[str, Any], key: str, default: float) -> float:
    value = policy.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return max(0.0, float(value))


def _store_final_state(db: LLMSimDatabase, run_id: int, agents: list[AgentState]) -> None:
    store_agents(
        db,
        run_id,
        [
            (
                agent.agent_id,
                agent.group,
                agent.discriminator,
                dict(agent.issue_stances),
                dict(agent.trust_out),
            )
            for agent in agents
        ],
    )
    store_final_issue_stances(
        db,
        run_id,
        [
            (agent.agent_id, issue_id, stance, label_for_value(stance))
            for agent in agents
            for issue_id, stance in agent.issue_stances.items()
        ],
    )
    store_final_trust(
        db,
        run_id,
        [
            (agent.agent_id, emitter_id, trust)
            for agent in agents
            for emitter_id, trust in agent.trust_out.items()
        ],
    )


def _store_final_text_state(db: LLMSimDatabase, run_id: int, agents: list[TextAgentState]) -> None:
    store_final_text_issue_stances(
        db,
        run_id,
        [
            (agent.agent_id, stance)
            for agent in agents
            for stance in agent.issue_stances.values()
        ],
    )
    store_final_text_trust(
        db,
        run_id,
        [
            trust
            for agent in agents
            for trust in agent.trust_out.values()
        ],
    )
    store_final_text_latent_issue_stances(
        db,
        run_id,
        [
            (agent.agent_id, issue_id, value)
            for agent in agents
            for issue_id, value in agent.latent_issue_stances.items()
        ],
    )
    store_final_text_latent_trust(
        db,
        run_id,
        [
            (agent.agent_id, emitter_id, value)
            for agent in agents
            for emitter_id, value in agent.latent_trust_out.items()
        ],
    )
    store_agents(
        db,
        run_id,
        [
            (
                agent.agent_id,
                agent.group,
                agent.discriminator,
                dict(agent.latent_issue_stances),
                dict(agent.latent_trust_out),
            )
            for agent in agents
        ],
    )
    store_final_issue_stances(
        db,
        run_id,
        [
            (agent.agent_id, issue_id, value, label_for_latent_stance(value))
            for agent in agents
            for issue_id, value in agent.latent_issue_stances.items()
        ],
    )
    store_final_trust(
        db,
        run_id,
        [
            (agent.agent_id, emitter_id, value)
            for agent in agents
            for emitter_id, value in agent.latent_trust_out.items()
        ],
    )


def _interaction_payload(
    manifest: LLMSimManifest,
    result: InteractionResult,
    *,
    stance_before: float,
    trust_before: float,
) -> dict[str, Any]:
    return {
        "emitter_stance_label": result.emitter_output["stance_label"],
        "emitter_stance_value": result.emitter_output["stance_value"],
        "emitter_utterance": result.emitter_output["utterance"],
        "receptor_stance_before": stance_before,
        "receptor_stance_after": result.receptor_output["updated_stance_value"],
        "trust_before": trust_before,
        "trust_after": result.receptor_output["updated_trust_score"],
        "receptor_reaction": result.receptor_output["reaction_summary"],
        "bias_direction": result.policy.bias_direction,
        "bias_strength": result.policy.bias_strength,
        "provider": manifest.llm.provider,
        "model": manifest.llm.model,
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "prompt_template_hash": _prompt_hash(result.emitter_prompt + "\n" + result.receptor_prompt),
        "response_format_version": manifest.llm.response_format_version,
        "raw_request": {
            "emitter_prompt_hash": _prompt_hash(result.emitter_prompt),
            "receptor_prompt_hash": _prompt_hash(result.receptor_prompt),
        },
        "raw_response": {
            "emitter": result.emitter_output,
            "receptor": result.receptor_output,
        },
    }


def _text_interaction_payload(
    manifest: LLMSimManifest,
    result: TextInteractionResult,
    *,
    stance_before: IssueStanceNarrative,
    trust_before: Any,
) -> dict[str, Any]:
    payload = {
        "emitter_stance_label": result.emitter_output["stance_label"],
        "emitter_confidence_label": result.emitter_output["confidence_label"],
        "emitter_position_summary": result.emitter_output["position_summary"],
        "emitter_utterance": result.emitter_output["utterance"],
        "receptor_stance_label_before": stance_before.stance_label,
        "receptor_stance_label_after": receptor_label_after(result),
        "trust_attitude_before": trust_before.trust_attitude_label,
        "trust_attitude_after": label_for_latent_trust(result.latent_update.trust_after),
        "stance_update_direction": result.receptor_output["stance_signal_label"],
        "trust_update_direction": result.receptor_output["trust_signal_label"],
        "policy_application_label": "applied_" + result.policy.bias_direction if result.policy.bias_direction != "neutral" else "applied_neutral",
        "policy_direction": result.policy.bias_direction,
        "policy_strength": result.policy.bias_strength,
        "memory_summary": result.receptor_output["memory_summary"],
        "provider": manifest.llm.provider,
        "model": manifest.llm.model,
        "prompt_template_version": TEXT_PROMPT_TEMPLATE_VERSION,
        "prompt_template_hash": _prompt_hash(result.emitter_prompt + "\n" + result.receptor_prompt),
        "response_format_version": manifest.llm.response_format_version,
        "replay_mode": manifest.runtime.replay_mode,
        "raw_request": {
            "emitter_prompt_hash": _prompt_hash(result.emitter_prompt),
            "receptor_prompt_hash": _prompt_hash(result.receptor_prompt),
        },
        "raw_response": {
            "emitter": result.emitter_output,
            "receptor": result.receptor_output,
            "latent_update": {
                "stance_before": result.latent_update.stance_before,
                "stance_after": result.latent_update.stance_after,
                "trust_before": result.latent_update.trust_before,
                "trust_after": result.latent_update.trust_after,
            },
        },
    }
    return _apply_transcript_verbosity(payload, manifest.runtime.transcript_verbosity)


def _run_id_for(run_ids: dict[tuple[int, int, int, int, int, int], int], run: RunRecord) -> int:
    return run_ids[
        (
            run.point.config,
            run.point.d_index,
            run.point.fd_index,
            run.point.num_issues,
            run.repetition,
            run.seed,
        )
    ]


def _find_agent(agents: list[AgentState], agent_id: int) -> AgentState:
    for agent in agents:
        if agent.agent_id == agent_id:
            return agent
    raise ValueError(f"unknown agent_id {agent_id}.")


def _find_text_agent(agents: list[TextAgentState], agent_id: int) -> TextAgentState:
    for agent in agents:
        if agent.agent_id == agent_id:
            return agent
    raise ValueError(f"unknown agent_id {agent_id}.")


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()


def _latent_stance_from_label(label: str) -> float:
    return {
        "strongly_opposes": -1.0,
        "opposes": -0.5,
        "mixed_or_uncertain": 0.0,
        "supports": 0.5,
        "strongly_supports": 1.0,
    }[label]


def receptor_label_after(result: TextInteractionResult) -> str:
    return label_for_latent_stance(result.latent_update.stance_after)


def _projected_metrics_from_result(result: Any) -> dict[str, float]:
    r_w_mu, r_mu_c, r_c_w = _metrics_from_projection(result)
    return {
        "r_w_mu": r_w_mu,
        "r_mu_c": r_mu_c,
        "r_c_w": r_c_w,
    }


def _apply_transcript_verbosity(payload: dict[str, Any], verbosity: str) -> dict[str, Any]:
    if verbosity != "compact":
        return payload
    compact = dict(payload)
    compact["raw_request"] = None
    compact["raw_response"] = None
    for key in ("emitter_position_summary", "emitter_utterance", "memory_summary"):
        value = compact.get(key)
        if isinstance(value, str) and len(value) > 240:
            compact[key] = value[:237].rstrip() + "..."
    return compact


def _persona_cache_key(manifest: LLMSimManifest, agent: TextAgentState) -> str:
    payload = {
        "provider": manifest.text_persona.provider,
        "model": manifest.text_persona.model,
        "profile_version": manifest.text_persona.profile_version,
        "generation_mode": manifest.text_persona.generation_mode,
        "replay_path": manifest.text_persona.replay_path,
        "base_seed": manifest.runtime.base_seed,
        "agent_id": agent.agent_id,
        "group": agent.group,
        "discriminator": agent.discriminator,
    }
    encoded = str(sorted(payload.items())).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _text_agent_template_cache_key(
    manifest: LLMSimManifest,
    run: RunRecord,
    issue_ids: list[str],
) -> str:
    payload = {
        "base_seed": manifest.runtime.base_seed,
        "num_agents": manifest.population.num_agents,
        "num_agents_A": manifest.population.num_agents_A,
        "num_discriminators": run.point.num_discriminators,
        "memory_window": manifest.population.memory_window,
        "issue_ids": issue_ids,
        "persona_provider": manifest.text_persona.provider,
        "persona_model": manifest.text_persona.model,
        "persona_profile_version": manifest.text_persona.profile_version,
        "generation_mode": manifest.text_persona.generation_mode,
        "initialization_mode": manifest.text_initialization.mode,
    }
    encoded = str(sorted(payload.items())).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _serialize_text_agents(agents: list[TextAgentState]) -> str:
    return json.dumps(
        {
            "agents": [
                {
                    "agent_id": agent.agent_id,
                    "issue_stances": {
                        issue_id: stance.to_dict()
                        for issue_id, stance in agent.issue_stances.items()
                    },
                    "trust_out": {
                        str(emitter_id): trust.to_dict()
                        for emitter_id, trust in agent.trust_out.items()
                    },
                    "latent_issue_stances": dict(agent.latent_issue_stances),
                    "latent_trust_out": dict(agent.latent_trust_out),
                    "memory": [entry.to_dict() for entry in agent.memory],
                }
                for agent in agents
            ]
        },
        sort_keys=True,
    )
