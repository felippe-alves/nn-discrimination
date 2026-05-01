struct LinspaceSpec
    start::Float64
    stop::Float64
    count::Int
end

struct ModelConfig
    num_inputs::Int
    num_agents::Int
    num_agents_A::Int
    num_issues::Int
    c0::Float64
    v0::Float64
    m0::Float64
    num_steps::Int
end

struct ExperimentRuntime
    repetitions::Int
    base_seed::Int
    parallelism::Union{Int, Symbol}
    chunk_size::Int
    store_frustration::Bool
    fatal_threshold::Int
end

struct ExperimentManifest
    manifest_version::Int
    path::String
    manifest_hash::String
    name::String
    description::String
    sqlite_path::String
    notes::String
    model::ModelConfig
    d_spec::LinspaceSpec
    fd_spec::LinspaceSpec
    configs::Vector{Int}
    num_issues_values::Vector{Int}
    runtime::ExperimentRuntime
    raw_content::String
end

struct ExperimentPoint
    config::Int
    config_index::Int
    d_value::Float64
    d_index::Int
    fd_value::Float64
    fd_index::Int
    num_issues::Int
    issues_index::Int
    repetitions::Int
    num_discriminators::Int
end

struct RunRecord
    point::ExperimentPoint
    repetition::Int
    seed::Int
end

function _slugify(value::AbstractString)
    lowered = lowercase(strip(String(value)))
    pieces = split(replace(lowered, r"[^a-z0-9]+" => "-"), '-')
    filtered = filter(!isempty, pieces)
    return isempty(filtered) ? "experiment" : join(filtered, "-")
end

function _required_table(table::Dict{String, Any}, key::String)
    haskey(table, key) || error("Missing required key `$key`.")
    return table[key]
end

function _as_string(value, key::String)
    value isa AbstractString || error("`$key` must be a string.")
    return String(value)
end

function _as_int(value, key::String)
    value isa Integer || error("`$key` must be an integer.")
    return Int(value)
end

function _as_float(value, key::String)
    value isa Real || error("`$key` must be numeric.")
    return Float64(value)
end

function _positive_int(value, key::String)
    parsed = _as_int(value, key)
    parsed > 0 || error("`$key` must be positive.")
    return parsed
end

function _parse_linspace(raw::Dict{String, Any}, key::String)
    start_value = _as_float(_required_table(raw, "start"), "$key.start")
    stop_value = _as_float(_required_table(raw, "stop"), "$key.stop")
    count_value = _positive_int(_required_table(raw, "count"), "$key.count")
    return LinspaceSpec(start_value, stop_value, count_value)
end

function _parse_parallelism(value)
    if value isa Integer
        Int(value) > 0 || error("`runtime.parallelism` must be positive.")
        return Int(value)
    end
    value isa AbstractString || error("`runtime.parallelism` must be an integer or `\"auto\"`.")
    lowercase(String(value)) == "auto" || error("`runtime.parallelism` must be an integer or `\"auto\"`.")
    return :auto
end

function _linspace(spec::LinspaceSpec)
    if spec.count == 1
        return [spec.start]
    end
    return collect(range(spec.start, spec.stop; length=spec.count))
end

function _resolved_num_issues(raw_sweep::Dict{String, Any}, fallback::Int)
    if !haskey(raw_sweep, "num_issues")
        return [fallback]
    end
    raw_values = raw_sweep["num_issues"]
    raw_values isa Vector || error("`sweep.num_issues` must be an array of positive integers.")
    values = Int[]
    for (idx, value) in enumerate(raw_values)
        push!(values, _positive_int(value, "sweep.num_issues[$idx]"))
    end
    return unique(values)
end

function load_manifest(path::AbstractString)
    resolved_path = abspath(String(path))
    raw_content = read(resolved_path, String)
    parsed = TOML.parse(raw_content)

    manifest_version = _positive_int(_required_table(parsed, "manifest_version"), "manifest_version")
    manifest_version == 1 || error("Unsupported manifest version `$manifest_version`.")

    experiment = _required_table(parsed, "experiment")
    experiment isa Dict{String, Any} || error("`[experiment]` must be a TOML table.")

    model = _required_table(parsed, "model")
    model isa Dict{String, Any} || error("`[model]` must be a TOML table.")

    sweep = _required_table(parsed, "sweep")
    sweep isa Dict{String, Any} || error("`[sweep]` must be a TOML table.")

    runtime = _required_table(parsed, "runtime")
    runtime isa Dict{String, Any} || error("`[runtime]` must be a TOML table.")

    sqlite_value = _required_table(experiment, "sqlite_path")
    sqlite_value = _as_string(sqlite_value, "experiment.sqlite_path")
    sqlite_path = abspath(dirname(resolved_path), sqlite_value)

    model_config = ModelConfig(
        _positive_int(_required_table(model, "num_inputs"), "model.num_inputs"),
        _positive_int(_required_table(model, "num_agents"), "model.num_agents"),
        _positive_int(_required_table(model, "num_agents_A"), "model.num_agents_A"),
        _positive_int(_required_table(model, "num_issues"), "model.num_issues"),
        _as_float(_required_table(model, "c0"), "model.c0"),
        _as_float(_required_table(model, "v0"), "model.v0"),
        _as_float(_required_table(model, "m0"), "model.m0"),
        _positive_int(_required_table(model, "num_steps"), "model.num_steps"),
    )

    d_table = _required_table(sweep, "intensity_discrimination")
    d_table isa Dict{String, Any} || error("`[sweep.intensity_discrimination]` must be a TOML table.")

    fd_table = _required_table(sweep, "f_d")
    fd_table isa Dict{String, Any} || error("`[sweep.f_d]` must be a TOML table.")

    configs_value = _required_table(sweep, "configs")
    configs_value isa Vector || error("`sweep.configs` must be an array.")
    configs = Int[]
    for (idx, value) in enumerate(configs_value)
        push!(configs, _positive_int(value, "sweep.configs[$idx]"))
    end
    configs = unique(configs)

    store_frustration_value = _required_table(runtime, "store_frustration")
    store_frustration_value isa Bool || error("`runtime.store_frustration` must be true or false.")
    description = _as_string(get(experiment, "description", ""), "experiment.description")
    notes = _as_string(get(experiment, "notes", ""), "experiment.notes")

    runtime_config = ExperimentRuntime(
        _positive_int(_required_table(runtime, "repetitions"), "runtime.repetitions"),
        _as_int(_required_table(runtime, "base_seed"), "runtime.base_seed"),
        _parse_parallelism(_required_table(runtime, "parallelism")),
        _positive_int(_required_table(runtime, "chunk_size"), "runtime.chunk_size"),
        store_frustration_value,
        get(runtime, "fatal_threshold", 0) isa Integer ? Int(get(runtime, "fatal_threshold", 0)) : error("`runtime.fatal_threshold` must be an integer."),
    )

    manifest_hash = bytes2hex(sha1(raw_content))

    return ExperimentManifest(
        manifest_version,
        resolved_path,
        manifest_hash,
        _as_string(_required_table(experiment, "name"), "experiment.name"),
        description,
        sqlite_path,
        notes,
        model_config,
        _parse_linspace(d_table, "sweep.intensity_discrimination"),
        _parse_linspace(fd_table, "sweep.f_d"),
        configs,
        _resolved_num_issues(sweep, model_config.num_issues),
        runtime_config,
        raw_content,
    )
end

function validate_manifest(manifest::ExperimentManifest)
    manifest.model.num_agents_A <= manifest.model.num_agents || error("`model.num_agents_A` must be less than or equal to `model.num_agents`.")
    all(config -> config in 1:5, manifest.configs) || error("`sweep.configs` must only contain values from 1 to 5.")

    for (label, spec) in [("sweep.f_d", manifest.fd_spec), ("sweep.intensity_discrimination", manifest.d_spec)]
        spec.count > 0 || error("`$label.count` must be positive.")
        if label == "sweep.f_d"
            spec.start >= 0.0 || error("`$label.start` must be within [0, 1].")
            spec.stop <= 1.0 || error("`$label.stop` must be within [0, 1].")
        end
    end

    all(value -> value > 0, manifest.num_issues_values) || error("All `sweep.num_issues` values must be positive.")
    manifest.runtime.fatal_threshold >= 0 || error("`runtime.fatal_threshold` must be zero or positive.")

    return manifest
end

function expand_points(manifest::ExperimentManifest)
    validate_manifest(manifest)
    points = ExperimentPoint[]
    d_values = _linspace(manifest.d_spec)
    fd_values = _linspace(manifest.fd_spec)
    half_agents = manifest.model.num_agents ÷ 2

    for (issues_index, num_issues) in enumerate(manifest.num_issues_values)
        for (config_index, config) in enumerate(manifest.configs)
            for (d_index, d_value) in enumerate(d_values)
                for (fd_index, fd_value) in enumerate(fd_values)
                    num_discriminators = round(Int, fd_value * half_agents)
                    push!(
                        points,
                        ExperimentPoint(
                            config,
                            config_index,
                            d_value,
                            d_index,
                            fd_value,
                            fd_index,
                            num_issues,
                            issues_index,
                            manifest.runtime.repetitions,
                            num_discriminators,
                        ),
                    )
                end
            end
        end
    end

    return points
end

function _derive_seed(manifest::ExperimentManifest, point::ExperimentPoint, repetition::Int)
    token = join(
        [
            string(manifest.runtime.base_seed),
            string(point.config),
            string(point.d_index),
            string(point.fd_index),
            string(point.issues_index),
            string(repetition),
        ],
        ":",
    )
    bytes = sha1(token)
    value = UInt64(0)
    for byte in bytes[1:8]
        value = (value << 8) | UInt64(byte)
    end
    return Int(mod(value, UInt64(typemax(Int))))
end

function expand_runs(manifest::ExperimentManifest)
    points = expand_points(manifest)
    records = RunRecord[]
    sizehint!(records, length(points) * manifest.runtime.repetitions)
    for point in points
        for repetition in 1:manifest.runtime.repetitions
            push!(records, RunRecord(point, repetition, _derive_seed(manifest, point, repetition)))
        end
    end
    return records
end

function _toml_string(value::AbstractString)
    escaped = replace(String(value), "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n")
    return "\"$escaped\""
end

function _format_configs(configs::Vector{Int})
    return "[" * join(string.(configs), ", ") * "]"
end

function _format_num_issues(model::ModelConfig, values::Vector{Int})
    if length(values) == 1 && only(values) == model.num_issues
        return ""
    end
    return "num_issues = [" * join(string.(values), ", ") * "]\n"
end

function _format_parallelism(value::Union{Int, Symbol})
    return value === :auto ? "\"auto\"" : string(value)
end

function render_manifest_toml(
    name::AbstractString;
    description::AbstractString = "",
    sqlite_path::AbstractString,
    notes::AbstractString = "",
    model::ModelConfig,
    d_spec::LinspaceSpec,
    fd_spec::LinspaceSpec,
    configs::Vector{Int},
    num_issues_values::Vector{Int} = [model.num_issues],
    runtime::ExperimentRuntime,
)
    return """
    manifest_version = 1

    [experiment]
    name = $(_toml_string(name))
    description = $(_toml_string(description))
    sqlite_path = $(_toml_string(sqlite_path))
    notes = $(_toml_string(notes))

    [model]
    num_inputs = $(model.num_inputs)
    num_agents = $(model.num_agents)
    num_agents_A = $(model.num_agents_A)
    num_issues = $(model.num_issues)
    c0 = $(model.c0)
    v0 = $(model.v0)
    m0 = $(model.m0)
    num_steps = $(model.num_steps)

    [sweep]
    configs = $(_format_configs(configs))
    $(_format_num_issues(model, num_issues_values))[sweep.intensity_discrimination]
    start = $(d_spec.start)
    stop = $(d_spec.stop)
    count = $(d_spec.count)

    [sweep.f_d]
    start = $(fd_spec.start)
    stop = $(fd_spec.stop)
    count = $(fd_spec.count)

    [runtime]
    repetitions = $(runtime.repetitions)
    base_seed = $(runtime.base_seed)
    parallelism = $(_format_parallelism(runtime.parallelism))
    chunk_size = $(runtime.chunk_size)
    store_frustration = $(runtime.store_frustration)
    fatal_threshold = $(runtime.fatal_threshold)
    """
end

function save_manifest(
    manifests_dir::AbstractString,
    filename::AbstractString,
    content::AbstractString;
    overwrite::Bool = false,
)
    directory = abspath(String(manifests_dir))
    mkpath(directory)
    basename = endswith(String(filename), ".toml") ? String(filename) : String(filename) * ".toml"
    path = joinpath(directory, basename)
    if isfile(path) && !overwrite
        error("Manifest already exists at `$path`.")
    end
    write(path, String(content))
    return path
end
