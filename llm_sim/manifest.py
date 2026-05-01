"""TOML manifest parsing for LLM simulator experiments."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised only on Python < 3.11
    tomllib = None


@dataclass(frozen=True)
class LinspaceSpec:
    start: float
    stop: float
    count: int

    def values(self) -> list[float]:
        if self.count == 1:
            return [self.start]
        step = (self.stop - self.start) / (self.count - 1)
        return [self.start + step * index for index in range(self.count)]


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
    intensity_discrimination: LinspaceSpec | None
    f_d: LinspaceSpec | None
    num_issues: int | None
    points: tuple[SweepPointConfig, ...]


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    temperature: float
    max_tokens: int
    response_format_version: str
    retry_policy: dict[str, Any]


@dataclass(frozen=True)
class IssuesConfig:
    bank_path: str
    bank_version: str
    stance_scale: dict[str, float]


@dataclass(frozen=True)
class RuntimeConfig:
    repetitions: int
    base_seed: int
    parallelism: int | str
    chunk_size: int
    replay_mode: str
    fatal_threshold: int
    stage: str
    compute_metrics: str
    enable_persona_cache: bool
    enable_projection_cache: bool
    secondary_projection_mode: str
    max_inflight_requests: int
    transcript_verbosity: str


@dataclass(frozen=True)
class TextPersonaConfig:
    provider: str
    model: str
    profile_version: str
    generation_mode: str
    replay_path: str


@dataclass(frozen=True)
class TextInitializationConfig:
    mode: str
    profile_version: str


@dataclass(frozen=True)
class ProjectionConfig:
    method: str
    version: str
    provider: str
    model: str
    replay_mode: str
    replay_path: str


@dataclass(frozen=True)
class LatentConfig:
    archetype_family: str
    issue_suite: str
    interaction_evaluation: str
    metric_source: str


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
    text_persona: TextPersonaConfig
    text_initialization: TextInitializationConfig
    latent: LatentConfig
    projection: ProjectionConfig
    secondary_projection: ProjectionConfig | None


@dataclass(frozen=True)
class ExperimentPoint:
    config: int
    config_index: int
    d_value: float
    d_index: int
    fd_value: float
    fd_index: int
    num_issues: int
    issues_index: int
    repetitions: int
    num_discriminators: int
    label: str = ""
    expected_phase: str = ""


@dataclass(frozen=True)
class RunRecord:
    point: ExperimentPoint
    repetition: int
    seed: int


REQUIRED_TABLES = ("experiment", "population", "sweep", "llm", "issues", "runtime")


def load_manifest(path: str | os.PathLike[str]) -> LLMSimManifest:
    resolved = Path(path).expanduser().resolve()
    raw_content = resolved.read_text(encoding="utf-8")
    parsed = _loads_toml(raw_content)

    for table in REQUIRED_TABLES:
        _required_table(parsed, table)

    experiment = _required_table(parsed, "experiment")
    population = _required_table(parsed, "population")
    sweep = _required_table(parsed, "sweep")
    llm = _required_table(parsed, "llm")
    issues = _required_table(parsed, "issues")
    runtime = _required_table(parsed, "runtime")
    text_persona = _optional_table(parsed, "text_persona")
    text_initialization = _optional_table(parsed, "text_initialization")
    latent = _optional_table(parsed, "latent")
    projection = _optional_table(parsed, "projection")
    secondary_projection = _optional_table(parsed, "secondary_projection")

    sqlite_path = _as_string(_required(experiment, "sqlite_path"), "experiment.sqlite_path")
    bank_path = _as_string(_required(issues, "bank_path"), "issues.bank_path")
    runtime_replay_mode = _as_string(_required(runtime, "replay_mode"), "runtime.replay_mode")

    manifest = LLMSimManifest(
        path=str(resolved),
        manifest_hash=hashlib.sha1(raw_content.encode("utf-8")).hexdigest(),
        raw_content=raw_content,
        agent_state_mode=_as_string(parsed.get("agent_state_mode", "numeric"), "agent_state_mode"),
        experiment=ExperimentConfig(
            name=_as_string(_required(experiment, "name"), "experiment.name"),
            description=_as_string(experiment.get("description", ""), "experiment.description"),
            sqlite_path=str((resolved.parent / sqlite_path).resolve()),
            notes=_as_string(experiment.get("notes", ""), "experiment.notes"),
        ),
        population=PopulationConfig(
            num_agents=_positive_int(_required(population, "num_agents"), "population.num_agents"),
            num_agents_A=_positive_int(
                _required(population, "num_agents_A"), "population.num_agents_A"
            ),
            interaction_steps=_positive_int(
                _required(population, "interaction_steps"), "population.interaction_steps"
            ),
            memory_window=_positive_int(
                _required(population, "memory_window"), "population.memory_window"
            ),
        ),
        sweep=SweepConfig(
            configs=_parse_configs(_required(sweep, "configs")),
            intensity_discrimination=(
                _parse_linspace(
                    _required_table(sweep, "intensity_discrimination"),
                    "sweep.intensity_discrimination",
                )
                if "intensity_discrimination" in sweep
                else None
            ),
            f_d=(
                _parse_linspace(_required_table(sweep, "f_d"), "sweep.f_d")
                if "f_d" in sweep
                else None
            ),
            num_issues=(
                _positive_int(sweep["num_issues"], "sweep.num_issues")
                if "num_issues" in sweep
                else None
            ),
            points=_parse_sweep_points(sweep.get("points", ())),
        ),
        llm=LLMConfig(
            provider=_as_string(_required(llm, "provider"), "llm.provider"),
            model=_as_string(_required(llm, "model"), "llm.model"),
            temperature=_nonnegative_float(_required(llm, "temperature"), "llm.temperature"),
            max_tokens=_positive_int(_required(llm, "max_tokens"), "llm.max_tokens"),
            response_format_version=_as_string(
                _required(llm, "response_format_version"), "llm.response_format_version"
            ),
            retry_policy=_as_dict(_required(llm, "retry_policy"), "llm.retry_policy"),
        ),
        issues=IssuesConfig(
            bank_path=str((resolved.parent / bank_path).resolve()),
            bank_version=_as_string(_required(issues, "bank_version"), "issues.bank_version"),
            stance_scale=_parse_stance_scale(_required(issues, "stance_scale")),
        ),
        runtime=RuntimeConfig(
            repetitions=_positive_int(_required(runtime, "repetitions"), "runtime.repetitions"),
            base_seed=_as_int(_required(runtime, "base_seed"), "runtime.base_seed"),
            parallelism=_parse_parallelism(_required(runtime, "parallelism")),
            chunk_size=_positive_int(_required(runtime, "chunk_size"), "runtime.chunk_size"),
            replay_mode=runtime_replay_mode,
            fatal_threshold=_nonnegative_int(_required(runtime, "fatal_threshold"), "runtime.fatal_threshold"),
            stage=_as_string(runtime.get("stage", "refutation"), "runtime.stage"),
            compute_metrics=_as_string(runtime.get("compute_metrics", "per_run"), "runtime.compute_metrics"),
            enable_persona_cache=_as_bool(runtime.get("enable_persona_cache", True), "runtime.enable_persona_cache"),
            enable_projection_cache=_as_bool(runtime.get("enable_projection_cache", True), "runtime.enable_projection_cache"),
            secondary_projection_mode=_as_string(
                runtime.get("secondary_projection_mode", "post_batch"),
                "runtime.secondary_projection_mode",
            ),
            max_inflight_requests=_positive_int(
                runtime.get("max_inflight_requests", 1),
                "runtime.max_inflight_requests",
            ),
            transcript_verbosity=_as_string(
                runtime.get("transcript_verbosity", "full"),
                "runtime.transcript_verbosity",
            ),
        ),
        text_persona=TextPersonaConfig(
            provider=_as_string(text_persona.get("provider", "fake"), "text_persona.provider"),
            model=_as_string(text_persona.get("model", "fake-persona-v1"), "text_persona.model"),
            profile_version=_as_string(
                text_persona.get("profile_version", "v1"), "text_persona.profile_version"
            ),
            generation_mode=_as_string(
                text_persona.get("generation_mode", "fake"), "text_persona.generation_mode"
            ),
            replay_path=_parse_optional_path(
                text_persona.get("replay_path", ""), resolved.parent, "text_persona.replay_path"
            ),
        ),
        text_initialization=TextInitializationConfig(
            mode=_as_string(text_initialization.get("mode", "provider"), "text_initialization.mode"),
            profile_version=_as_string(
                text_initialization.get("profile_version", "v1"), "text_initialization.profile_version"
            ),
        ),
        latent=LatentConfig(
            archetype_family=_as_string(latent.get("archetype_family", "theory_minimal_v1"), "latent.archetype_family"),
            issue_suite=_as_string(latent.get("issue_suite", "abstract"), "latent.issue_suite"),
            interaction_evaluation=_as_string(latent.get("interaction_evaluation", "structured_v1"), "latent.interaction_evaluation"),
            metric_source=_as_string(latent.get("metric_source", "latent_primary"), "latent.metric_source"),
        ),
        projection=ProjectionConfig(
            method=_as_string(projection.get("method", "rubric"), "projection.method"),
            version=_as_string(projection.get("version", "v1"), "projection.version"),
            provider=_as_string(projection.get("provider", "fake"), "projection.provider"),
            model=_as_string(projection.get("model", "fake-projection-v1"), "projection.model"),
            replay_mode=_as_string(
                projection.get("replay_mode", runtime_replay_mode), "projection.replay_mode"
            ),
            replay_path=_parse_optional_path(
                projection.get("replay_path", ""), resolved.parent, "projection.replay_path"
            ),
        ),
        secondary_projection=(
            ProjectionConfig(
                method=_as_string(_required(secondary_projection, "method"), "secondary_projection.method"),
                version=_as_string(secondary_projection.get("version", "v1"), "secondary_projection.version"),
                provider=_as_string(secondary_projection.get("provider", "fake"), "secondary_projection.provider"),
                model=_as_string(
                    secondary_projection.get("model", "fake-projection-v1"),
                    "secondary_projection.model",
                ),
                replay_mode=_as_string(
                    secondary_projection.get("replay_mode", runtime_replay_mode),
                    "secondary_projection.replay_mode",
                ),
                replay_path=_parse_optional_path(
                    secondary_projection.get("replay_path", ""),
                    resolved.parent,
                    "secondary_projection.replay_path",
                ),
            )
            if secondary_projection
            else None
        ),
    )
    return validate_manifest(manifest)


def validate_manifest(manifest: LLMSimManifest) -> LLMSimManifest:
    if manifest.agent_state_mode not in {"numeric", "text"}:
        raise ValueError("`agent_state_mode` must be one of numeric, text.")
    if manifest.population.num_agents_A > manifest.population.num_agents:
        raise ValueError("`population.num_agents_A` must be <= `population.num_agents`.")
    if not all(config in range(1, 6) for config in manifest.sweep.configs):
        raise ValueError("`sweep.configs` must only contain values from 1 to 5.")
    has_points = bool(manifest.sweep.points)
    has_grid = (
        manifest.sweep.intensity_discrimination is not None
        or manifest.sweep.f_d is not None
    )
    if has_points and has_grid:
        raise ValueError("`sweep.points` is mutually exclusive with linspace sweep tables.")
    if not has_points:
        if manifest.sweep.intensity_discrimination is None or manifest.sweep.f_d is None:
            raise ValueError("grid sweeps require both `sweep.intensity_discrimination` and `sweep.f_d`.")
        _validate_linspace(manifest.sweep.intensity_discrimination, "sweep.intensity_discrimination")
        _validate_linspace(manifest.sweep.f_d, "sweep.f_d")
        if manifest.sweep.f_d.start < 0.0 or manifest.sweep.f_d.stop > 1.0:
            raise ValueError("`sweep.f_d` must stay within [0, 1].")
    for point in manifest.sweep.points:
        if point.f_d < 0.0 or point.f_d > 1.0:
            raise ValueError("`sweep.points[].f_d` must stay within [0, 1].")
    if manifest.sweep.num_issues is not None and manifest.sweep.num_issues <= 0:
        raise ValueError("`sweep.num_issues` must be positive.")
    if manifest.runtime.parallelism != "auto" and manifest.runtime.parallelism <= 0:
        raise ValueError("`runtime.parallelism` must be `auto` or a positive integer.")
    if manifest.runtime.replay_mode not in {"off", "record", "replay"}:
        raise ValueError("`runtime.replay_mode` must be one of off, record, replay.")
    if manifest.runtime.stage not in {"exploratory", "refutation"}:
        raise ValueError("`runtime.stage` must be one of exploratory, refutation.")
    if manifest.runtime.compute_metrics not in {"per_run", "post_batch"}:
        raise ValueError("`runtime.compute_metrics` must be one of per_run, post_batch.")
    if manifest.runtime.secondary_projection_mode not in {"inline", "post_batch"}:
        raise ValueError("`runtime.secondary_projection_mode` must be one of inline, post_batch.")
    if manifest.runtime.transcript_verbosity not in {"full", "compact"}:
        raise ValueError("`runtime.transcript_verbosity` must be one of full, compact.")
    if manifest.text_persona.generation_mode not in {"fake", "provider", "replay"}:
        raise ValueError("`text_persona.generation_mode` must be one of fake, provider, replay.")
    if manifest.text_initialization.mode not in {"provider", "controlled"}:
        raise ValueError("`text_initialization.mode` must be one of provider, controlled.")
    if manifest.latent.issue_suite not in {"abstract", "realistic"}:
        raise ValueError("`latent.issue_suite` must be one of abstract, realistic.")
    if manifest.latent.metric_source not in {"latent_primary"}:
        raise ValueError("`latent.metric_source` must currently be latent_primary.")
    if manifest.projection.method not in {"rubric", "judge", "embedding"}:
        raise ValueError("`projection.method` must be one of rubric, judge, embedding.")
    if manifest.projection.replay_mode not in {"off", "record", "replay"}:
        raise ValueError("`projection.replay_mode` must be one of off, record, replay.")
    if manifest.secondary_projection is not None:
        if manifest.secondary_projection.method not in {"rubric", "judge", "embedding"}:
            raise ValueError("`secondary_projection.method` must be one of rubric, judge, embedding.")
        if manifest.secondary_projection.replay_mode not in {"off", "record", "replay"}:
            raise ValueError("`secondary_projection.replay_mode` must be one of off, record, replay.")
    return manifest


def expand_points(manifest: LLMSimManifest) -> list[ExperimentPoint]:
    validate_manifest(manifest)
    points: list[ExperimentPoint] = []
    num_issues = manifest.sweep.num_issues or 30
    half_agents = manifest.population.num_agents // 2
    if manifest.sweep.points:
        for config_index, config in enumerate(manifest.sweep.configs, start=1):
            for point_index, sparse_point in enumerate(manifest.sweep.points, start=1):
                points.append(
                    ExperimentPoint(
                        config=config,
                        config_index=config_index,
                        d_value=sparse_point.d,
                        d_index=point_index,
                        fd_value=sparse_point.f_d,
                        fd_index=point_index,
                        num_issues=num_issues,
                        issues_index=1,
                        repetitions=manifest.runtime.repetitions,
                        num_discriminators=round(sparse_point.f_d * half_agents),
                        label=sparse_point.label,
                        expected_phase=sparse_point.expected_phase,
                    )
                )
        return points

    assert manifest.sweep.intensity_discrimination is not None
    assert manifest.sweep.f_d is not None
    d_values = manifest.sweep.intensity_discrimination.values()
    fd_values = manifest.sweep.f_d.values()
    for config_index, config in enumerate(manifest.sweep.configs, start=1):
        for d_index, d_value in enumerate(d_values, start=1):
            for fd_index, fd_value in enumerate(fd_values, start=1):
                points.append(
                    ExperimentPoint(
                        config=config,
                        config_index=config_index,
                        d_value=d_value,
                        d_index=d_index,
                        fd_value=fd_value,
                        fd_index=fd_index,
                        num_issues=num_issues,
                        issues_index=1,
                        repetitions=manifest.runtime.repetitions,
                        num_discriminators=round(fd_value * half_agents),
                    )
                )
    return points


def expand_runs(manifest: LLMSimManifest) -> list[RunRecord]:
    runs: list[RunRecord] = []
    for point in expand_points(manifest):
        for repetition in range(1, manifest.runtime.repetitions + 1):
            runs.append(RunRecord(point=point, repetition=repetition, seed=derive_seed(manifest, point, repetition)))
    return runs


def derive_seed(manifest: LLMSimManifest, point: ExperimentPoint, repetition: int) -> int:
    token = ":".join(
        [
            str(manifest.runtime.base_seed),
            str(point.config),
            str(point.d_index),
            str(point.fd_index),
            str(point.issues_index),
            str(repetition),
        ]
    )
    return int.from_bytes(hashlib.sha1(token.encode("utf-8")).digest()[:8], "big") % (2**63 - 1)


def _required(table: dict[str, Any], key: str) -> Any:
    if key not in table:
        raise ValueError(f"Missing required key `{key}`.")
    return table[key]


def _required_table(table: dict[str, Any], key: str) -> dict[str, Any]:
    value = _required(table, key)
    return _as_dict(value, key)


def _optional_table(table: dict[str, Any], key: str) -> dict[str, Any]:
    if key not in table:
        return {}
    return _as_dict(table[key], key)


def _as_dict(value: Any, key: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"`{key}` must be a TOML table.")
    return value


def _as_string(value: Any, key: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"`{key}` must be a string.")
    return value


def _as_bool(value: Any, key: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"`{key}` must be true or false.")
    return value


def _as_int(value: Any, key: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"`{key}` must be an integer.")
    return value


def _positive_int(value: Any, key: str) -> int:
    parsed = _as_int(value, key)
    if parsed <= 0:
        raise ValueError(f"`{key}` must be positive.")
    return parsed


def _nonnegative_int(value: Any, key: str) -> int:
    parsed = _as_int(value, key)
    if parsed < 0:
        raise ValueError(f"`{key}` must be non-negative.")
    return parsed


def _nonnegative_float(value: Any, key: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"`{key}` must be numeric.")
    parsed = float(value)
    if parsed < 0:
        raise ValueError(f"`{key}` must be non-negative.")
    return parsed


def _parse_linspace(raw: dict[str, Any], key: str) -> LinspaceSpec:
    return LinspaceSpec(
        start=_nonnegative_or_signed_float(_required(raw, "start"), f"{key}.start"),
        stop=_nonnegative_or_signed_float(_required(raw, "stop"), f"{key}.stop"),
        count=_positive_int(_required(raw, "count"), f"{key}.count"),
    )


def _nonnegative_or_signed_float(value: Any, key: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"`{key}` must be numeric.")
    return float(value)


def _validate_linspace(spec: LinspaceSpec, key: str) -> None:
    if spec.count <= 0:
        raise ValueError(f"`{key}.count` must be positive.")


def _parse_configs(value: Any) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ValueError("`sweep.configs` must be an array.")
    configs = tuple(dict.fromkeys(_positive_int(item, "sweep.configs[]") for item in value))
    if not configs:
        raise ValueError("`sweep.configs` must not be empty.")
    return configs


def _parse_sweep_points(value: Any) -> tuple[SweepPointConfig, ...]:
    if value in ((), None):
        return ()
    if not isinstance(value, list):
        raise ValueError("`sweep.points` must be an array of tables.")
    points = []
    seen_labels: set[str] = set()
    for index, raw in enumerate(value, start=1):
        table = _as_dict(raw, "sweep.points[]")
        label = _as_string(_required(table, "label"), "sweep.points[].label")
        if not label:
            raise ValueError("`sweep.points[].label` must not be empty.")
        if label in seen_labels:
            raise ValueError(f"duplicate sweep point label {label!r}.")
        seen_labels.add(label)
        points.append(
            SweepPointConfig(
                label=label,
                d=_nonnegative_or_signed_float(_required(table, "d"), "sweep.points[].d"),
                f_d=_nonnegative_or_signed_float(_required(table, "f_d"), "sweep.points[].f_d"),
                expected_phase=_as_string(
                    table.get("expected_phase", ""), "sweep.points[].expected_phase"
                ),
            )
        )
    return tuple(points)


def _parse_parallelism(value: Any) -> int | str:
    if isinstance(value, int) and not isinstance(value, bool):
        if value <= 0:
            raise ValueError("`runtime.parallelism` must be positive.")
        return value
    if isinstance(value, str) and value.lower() == "auto":
        return "auto"
    raise ValueError("`runtime.parallelism` must be an integer or `auto`.")


def _parse_stance_scale(value: Any) -> dict[str, float]:
    table = _as_dict(value, "issues.stance_scale")
    parsed: dict[str, float] = {}
    for key, raw in table.items():
        if not isinstance(raw, (int, float)) or isinstance(raw, bool):
            raise ValueError("`issues.stance_scale` values must be numeric.")
        parsed[key] = float(raw)
    return parsed


def _parse_optional_path(value: Any, manifest_dir: Path, key: str) -> str:
    raw = _as_string(value, key)
    if raw == "":
        return ""
    return str((manifest_dir / raw).resolve())


def _loads_toml(raw_content: str) -> dict[str, Any]:
    if tomllib is not None:
        return tomllib.loads(raw_content)
    return _loads_simple_toml(raw_content)


def _loads_simple_toml(raw_content: str) -> dict[str, Any]:
    """Small TOML subset fallback for the Python 3.9 system interpreter."""

    root: dict[str, Any] = {}
    current = root
    for raw_line in raw_content.splitlines():
        line = _strip_comment(raw_line).strip()
        if not line:
            continue
        if line.startswith("[[") and line.endswith("]]"):
            current = root
            parts = line[2:-2].split(".")
            for part in parts[:-1]:
                current = current.setdefault(part, {})
            array = current.setdefault(parts[-1], [])
            if not isinstance(array, list):
                raise ValueError(f"table {line!r} conflicts with existing value.")
            current = {}
            array.append(current)
            continue
        if line.startswith("[") and line.endswith("]"):
            current = root
            for part in line[1:-1].split("."):
                current = current.setdefault(part, {})
            continue
        if "=" not in line:
            raise ValueError(f"unsupported TOML line: {raw_line!r}")
        key, raw_value = line.split("=", 1)
        current[key.strip()] = _parse_simple_value(raw_value.strip())
    return root


def _strip_comment(line: str) -> str:
    in_string = False
    escaped = False
    for index, char in enumerate(line):
        if char == "\\" and in_string:
            escaped = not escaped
            continue
        if char == '"' and not escaped:
            in_string = not in_string
        if char == "#" and not in_string:
            return line[:index]
        escaped = False
    return line


def _parse_simple_value(raw: str) -> Any:
    if raw.startswith('"') and raw.endswith('"'):
        return bytes(raw[1:-1], "utf-8").decode("unicode_escape")
    if raw.startswith("[") and raw.endswith("]"):
        body = raw[1:-1].strip()
        if not body:
            return []
        return [_parse_simple_value(part.strip()) for part in body.split(",")]
    if raw.startswith("{") and raw.endswith("}"):
        body = raw[1:-1].strip()
        if not body:
            return {}
        result: dict[str, Any] = {}
        for part in body.split(","):
            key, value = part.split("=", 1)
            result[key.strip()] = _parse_simple_value(value.strip())
        return result
    lowered = raw.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        if any(marker in raw for marker in (".", "e", "E")):
            return float(raw)
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"unsupported TOML value: {raw!r}") from exc
