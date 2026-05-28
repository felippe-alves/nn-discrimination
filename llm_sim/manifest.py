"""Manifest parsing for text-first LLM simulator v2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import hashlib
try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    description: str
    sqlite_path: str
    notes: str


@dataclass(frozen=True)
class PopulationConfig:
    num_agents: int
    num_agents_A: int
    interaction_steps: int
    memory_window: int


@dataclass(frozen=True)
class SweepPointConfig:
    label: str
    d: float
    f_d: float
    expected_phase: str


@dataclass(frozen=True)
class SweepConfig:
    configs: tuple[int, ...]
    num_issues: int
    points: tuple[SweepPointConfig, ...]


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    temperature: float
    max_tokens: int
    response_format_version: str
    max_inflight_requests: int
    use_strict_schema: bool
    use_json_object: bool
    base_url: str | None
    api_key_env: str | None
    request_timeout_seconds: float


@dataclass(frozen=True)
class IssuesConfig:
    bank_path: str
    bank_version: str
    likert_profile: int


@dataclass(frozen=True)
class RuntimeConfig:
    repetitions: int
    base_seed: int
    parallelism: int | str
    replay_mode: str


@dataclass(frozen=True)
class IdeologyQuestionnaireConfig:
    mode: str
    bank_path: str
    bank_version: str


@dataclass(frozen=True)
class InitializationConfig:
    ideology_spread_profile: str
    trust_baseline_profile: str
    seed_policy: str
    group_center_shift: bool


@dataclass(frozen=True)
class CalibrationConfig:
    enabled: bool
    pilot_repetitions: int
    target_metric: str
    fit_method: str
    theory_reference_path: str


@dataclass(frozen=True)
class InteractionConfig:
    emitter_information: str  # "full_label" | "binary"


@dataclass(frozen=True)
class LLMSimManifest:
    path: str
    manifest_hash: str
    raw_content: str
    agent_state_mode: str
    experiment: ExperimentConfig
    population: PopulationConfig
    sweep: SweepConfig
    llm: LLMConfig
    issues: IssuesConfig
    runtime: RuntimeConfig
    ideology_questionnaire: IdeologyQuestionnaireConfig
    initialization: InitializationConfig
    calibration: CalibrationConfig
    interaction: InteractionConfig
    names_dataset_path: str
    persona_dataset_path: str


@dataclass(frozen=True)
class ExperimentPoint:
    config: int
    d_value: float
    fd_value: float
    num_issues: int
    repetitions: int
    num_discriminators: int
    label: str
    expected_phase: str


@dataclass(frozen=True)
class RunRecord:
    point: ExperimentPoint
    repetition: int
    seed: int


def load_manifest(path: str | Path) -> LLMSimManifest:
    if tomllib is None:  # pragma: no cover
        raise RuntimeError("Python 3.11+ required for TOML parsing")
    resolved = Path(path).expanduser().resolve()
    raw = resolved.read_text(encoding="utf-8")
    parsed = tomllib.loads(raw)

    exp = parsed["experiment"]
    pop = parsed["population"]
    sweep = parsed["sweep"]
    llm = parsed["llm"]
    issues = parsed["issues"]
    runtime = parsed["runtime"]
    ideology_questionnaire = parsed.get("ideology_questionnaire", {})
    initialization = parsed.get("initialization", {})
    calibration = parsed.get("calibration", {})
    interaction = parsed.get("interaction", {})

    points_raw = sweep.get("points", [])
    if not points_raw:
        raise ValueError("v2 requires explicit sweep.points")

    manifest = LLMSimManifest(
        path=str(resolved),
        manifest_hash=hashlib.sha1(raw.encode("utf-8")).hexdigest(),
        raw_content=raw,
        agent_state_mode=str(parsed.get("agent_state_mode", "text")),
        experiment=ExperimentConfig(
            name=str(exp["name"]),
            description=str(exp.get("description", "")),
            sqlite_path=str((resolved.parent / str(exp["sqlite_path"])).resolve()),
            notes=str(exp.get("notes", "")),
        ),
        population=PopulationConfig(
            num_agents=int(pop["num_agents"]),
            num_agents_A=int(pop["num_agents_A"]),
            interaction_steps=int(pop["interaction_steps"]),
            memory_window=int(pop["memory_window"]),
        ),
        sweep=SweepConfig(
            configs=tuple(int(x) for x in sweep.get("configs", [1])),
            num_issues=int(sweep.get("num_issues", 8)),
            points=tuple(
                SweepPointConfig(
                    label=str(p.get("label", "")),
                    d=float(p["d"]),
                    f_d=float(p["f_d"]),
                    expected_phase=str(p.get("expected_phase", "")),
                )
                for p in points_raw
            ),
        ),
        llm=LLMConfig(
            provider=str(llm.get("provider", "fake")),
            model=str(llm.get("model", "fake-v2")),
            temperature=float(llm.get("temperature", 0.0)),
            max_tokens=int(llm.get("max_tokens", 512)),
            response_format_version=str(llm.get("response_format_version", "text-v2")),
            max_inflight_requests=int(llm.get("max_inflight_requests", 1)),
            use_strict_schema=bool(llm.get("use_strict_schema", True)),
            use_json_object=bool(llm.get("use_json_object", False)),
            base_url=str(llm["base_url"]) if "base_url" in llm else None,
            api_key_env=str(llm["api_key_env"]) if "api_key_env" in llm else None,
            request_timeout_seconds=float(llm.get("request_timeout_seconds", 60.0)),
        ),
        issues=IssuesConfig(
            bank_path=str((resolved.parent / str(issues["bank_path"])).resolve()),
            bank_version=str(issues["bank_version"]),
            likert_profile=int(issues.get("likert_profile", 7)),
        ),
        runtime=RuntimeConfig(
            repetitions=int(runtime.get("repetitions", 1)),
            base_seed=int(runtime.get("base_seed", 1)),
            parallelism=runtime.get("parallelism", 1),
            replay_mode=str(runtime.get("replay_mode", "off")),
        ),
        ideology_questionnaire=IdeologyQuestionnaireConfig(
            mode=str(ideology_questionnaire.get("mode", "post_run")),
            bank_path=str(
                (
                    resolved.parent
                    / str(
                        ideology_questionnaire.get(
                            "bank_path",
                            "../data/ideology_questionnaire_realistic_v1_60.json",
                        )
                    )
                ).resolve()
            ),
            bank_version=str(
                ideology_questionnaire.get("bank_version", "ideology-realistic-v1-60")
            ),
        ),
        initialization=InitializationConfig(
            ideology_spread_profile=str(initialization.get("ideology_spread_profile", "medium")),
            trust_baseline_profile=str(initialization.get("trust_baseline_profile", "medium")),
            seed_policy=str(initialization.get("seed_policy", "fixed_per_run")),
            group_center_shift=bool(initialization.get("group_center_shift", True)),
        ),
        calibration=CalibrationConfig(
            enabled=bool(calibration.get("enabled", False)),
            pilot_repetitions=int(calibration.get("pilot_repetitions", 1)),
            target_metric=str(calibration.get("target_metric", "r_mu_c")),
            fit_method=str(calibration.get("fit_method", "monotone_abs_linear")),
            theory_reference_path=str(
                (
                    resolved.parent / str(calibration.get("theory_reference_path", ""))
                ).resolve()
            )
            if calibration.get("theory_reference_path")
            else "",
        ),
        interaction=InteractionConfig(
            emitter_information=str(interaction.get("emitter_information", "full_label")),
        ),
        names_dataset_path=str(
            (
                resolved.parent
                / str(parsed.get("names_dataset_path", runtime.get("names_dataset_path", "../data/llm_fake_names_v1.json")))
            ).resolve()
        ),
        persona_dataset_path=str(
            (
                resolved.parent
                / str(parsed.get("persona_dataset_path", runtime.get("persona_dataset_path", "../data/llm_persona_cards_v1.json")))
            ).resolve()
        ),
    )
    return validate_manifest(manifest)


def validate_manifest(manifest: LLMSimManifest) -> LLMSimManifest:
    if manifest.agent_state_mode != "text":
        raise ValueError("v2 supports only agent_state_mode='text'")
    if manifest.population.num_agents < 2:
        raise ValueError("population.num_agents must be >= 2")
    if manifest.population.interaction_steps < 1:
        raise ValueError("population.interaction_steps must be >= 1")
    if manifest.population.num_agents_A > manifest.population.num_agents:
        raise ValueError("num_agents_A must be <= num_agents")
    if manifest.issues.likert_profile not in {5, 7, 9}:
        raise ValueError("issues.likert_profile must be one of 5, 7, 9")
    if any(config != 5 for config in manifest.sweep.configs):
        raise ValueError("case-5 parity mode requires sweep.configs to contain only config 5")
    if manifest.ideology_questionnaire.mode not in {"post_run", "pre_post", "per_macro_step"}:
        raise ValueError(
            "ideology_questionnaire.mode must be one of post_run, pre_post, per_macro_step"
        )
    if manifest.initialization.ideology_spread_profile not in {"low", "medium", "high"}:
        raise ValueError("initialization.ideology_spread_profile must be one of low, medium, high")
    if manifest.initialization.trust_baseline_profile not in {"low", "medium", "high"}:
        raise ValueError("initialization.trust_baseline_profile must be one of low, medium, high")
    if manifest.initialization.seed_policy not in {"fixed_per_run", "fixed_per_point"}:
        raise ValueError("initialization.seed_policy must be fixed_per_run or fixed_per_point")
    if manifest.calibration.pilot_repetitions < 1:
        raise ValueError("calibration.pilot_repetitions must be >= 1")
    if manifest.calibration.target_metric not in {"r_w_mu", "r_mu_c", "r_c_w"}:
        raise ValueError("calibration.target_metric must be one of r_w_mu, r_mu_c, r_c_w")
    if manifest.calibration.fit_method not in {"monotone_abs_linear"}:
        raise ValueError("calibration.fit_method currently supports only monotone_abs_linear")
    if not manifest.sweep.points:
        raise ValueError("sweep.points must be non-empty")
    return manifest


def expand_points(manifest: LLMSimManifest) -> list[ExperimentPoint]:
    points: list[ExperimentPoint] = []
    n = manifest.population.num_agents
    n_a = manifest.population.num_agents_A
    n_b = n - n_a
    for p in manifest.sweep.points:
        num_discriminators = (
            min(n_a, int(round(p.f_d * max(1, n_a))))
            + min(n_b, int(round(p.f_d * max(1, n_b))))
        )
        for cfg in manifest.sweep.configs:
            points.append(
                ExperimentPoint(
                    config=cfg,
                    d_value=p.d,
                    fd_value=p.f_d,
                    num_issues=manifest.sweep.num_issues,
                    repetitions=manifest.runtime.repetitions,
                    num_discriminators=num_discriminators,
                    label=p.label,
                    expected_phase=p.expected_phase,
                )
            )
    return points


def expand_runs(manifest: LLMSimManifest) -> list[RunRecord]:
    runs: list[RunRecord] = []
    seed = manifest.runtime.base_seed
    for point in expand_points(manifest):
        for rep in range(1, point.repetitions + 1):
            runs.append(RunRecord(point=point, repetition=rep, seed=seed))
            seed += 1
    return runs
