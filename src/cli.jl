function _usage()
    return """
    Usage:
      wizard
      run --manifest PATH
      resume --manifest PATH
      validate --manifest PATH
      summary --manifest PATH
    """
end

function _repo_root()
    return abspath(joinpath(@__DIR__, ".."))
end

function _manifests_dir()
    return joinpath(_repo_root(), "manifests")
end

function _prompt(output::IO, input::IO, label::String, default::String = "")
    suffix = isempty(default) ? "" : " [$default]"
    print(output, label, suffix, ": ")
    flush(output)
    line = readline(input)
    value = strip(line)
    return String(isempty(value) ? default : value)
end

function _prompt_string(output::IO, input::IO, label::String, default::String = "")
    return _prompt(output, input, label, default)
end

function _prompt_int(output::IO, input::IO, label::String, default::Int)
    while true
        value = _prompt(output, input, label, string(default))
        try
            parsed = parse(Int, value)
            parsed > 0 || error("must be positive")
            return parsed
        catch
            println(output, "Enter a positive integer.")
        end
    end
end

function _prompt_nonnegative_int(output::IO, input::IO, label::String, default::Int)
    while true
        value = _prompt(output, input, label, string(default))
        try
            parsed = parse(Int, value)
            parsed >= 0 || error("must be nonnegative")
            return parsed
        catch
            println(output, "Enter a non-negative integer.")
        end
    end
end

function _prompt_float(output::IO, input::IO, label::String, default::Float64)
    while true
        value = _prompt(output, input, label, string(default))
        try
            return parse(Float64, value)
        catch
            println(output, "Enter a numeric value.")
        end
    end
end

function _prompt_bool(output::IO, input::IO, label::String, default::Bool)
    default_label = default ? "y" : "n"
    while true
        value = lowercase(_prompt(output, input, "$(label) (y/n)", default_label))
        if value in ("y", "yes", "true", "1")
            return true
        elseif value in ("n", "no", "false", "0")
            return false
        end
        println(output, "Enter y or n.")
    end
end

function _prompt_configs(output::IO, input::IO)
    while true
        value = _prompt(output, input, "Configs (comma-separated values from 1 to 5)", "1,3,5")
        parts = filter(!isempty, strip.(split(value, ",")))
        try
            configs = unique(parse.(Int, parts))
            !isempty(configs) || error("empty")
            all(config -> config in 1:5, configs) || error("range")
            return sort(configs)
        catch
            println(output, "Enter a comma-separated list using only values 1 through 5.")
        end
    end
end

function _prompt_parallelism(output::IO, input::IO)
    while true
        value = lowercase(_prompt(output, input, "Parallelism (`auto` or integer)", "auto"))
        if value == "auto"
            return :auto
        end
        try
            parsed = parse(Int, value)
            parsed > 0 || error("positive")
            return parsed
        catch
            println(output, "Enter `auto` or a positive integer.")
        end
    end
end

function _prompt_issue_sweep(output::IO, input::IO, default_num_issues::Int)
    value = _prompt(output, input, "Optional sweep.num_issues list (comma-separated, blank keeps model.num_issues)", "")
    isempty(value) && return [default_num_issues]
    while true
        parts = filter(!isempty, strip.(split(value, ",")))
        try
            parsed = unique(parse.(Int, parts))
            all(x -> x > 0, parsed) || error("positive")
            return sort(parsed)
        catch
            println(output, "Enter a comma-separated list of positive integers or leave it blank.")
            value = _prompt(output, input, "Optional sweep.num_issues list (comma-separated, blank keeps model.num_issues)", "")
            isempty(value) && return [default_num_issues]
        end
    end
end

function _prompt_filename(output::IO, input::IO, name::AbstractString)
    default = _slugify(name) * ".toml"
    while true
        value = _prompt(output, input, "Manifest filename", default)
        candidate = endswith(value, ".toml") ? value : value * ".toml"
        if occursin('/', candidate) || occursin('\\', candidate)
            println(output, "Use a filename only, not a path.")
        else
            return candidate
        end
    end
end

function _prompt_linspace(output::IO, input::IO, label::String, defaults::NTuple{3, Float64})
    start_value = _prompt_float(output, input, "$label start", defaults[1])
    stop_value = _prompt_float(output, input, "$label stop", defaults[2])
    count_value = _prompt_int(output, input, "$label count", Int(defaults[3]))
    return LinspaceSpec(start_value, stop_value, count_value)
end

function run_wizard(; input::IO = stdin, output::IO = stdout, manifests_dir::AbstractString = _manifests_dir())
    println(output, "Manifest wizard")
    println(output, "This will create a full experiment manifest under $(abspath(String(manifests_dir))).")

    name = _prompt_string(output, input, "Experiment name", "phase-diagram")
    description = _prompt_string(output, input, "Description", "Manifest generated by the interactive wizard.")
    notes = _prompt_string(output, input, "Notes", "")
    filename = _prompt_filename(output, input, name)
    sqlite_default = "../output/" * _slugify(replace(filename, ".toml" => "")) * ".sqlite"
    sqlite_path = _prompt_string(output, input, "SQLite output path (relative to the manifest file)", sqlite_default)

    num_agents = _prompt_int(output, input, "Number of agents", 300)
    num_agents_A = _prompt_int(output, input, "Number of A agents", num_agents ÷ 2)
    while num_agents_A > num_agents
        println(output, "`num_agents_A` cannot exceed `num_agents`.")
        num_agents_A = _prompt_int(output, input, "Number of A agents", num_agents ÷ 2)
    end

    model = ModelConfig(
        _prompt_int(output, input, "Number of inputs", 10),
        num_agents,
        num_agents_A,
        _prompt_int(output, input, "Base number of issues", 100),
        _prompt_float(output, input, "c0", 1.0),
        _prompt_float(output, input, "v0", 1.0),
        _prompt_float(output, input, "m0", 0.0),
        _prompt_int(output, input, "Number of steps", 200),
    )

    configs = _prompt_configs(output, input)
    num_issues_values = _prompt_issue_sweep(output, input, model.num_issues)
    d_spec = _prompt_linspace(output, input, "intensity_discrimination", (-1.0, 1.0, 9.0))
    fd_spec = _prompt_linspace(output, input, "f_d", (0.0, 1.0, 11.0))
    fd_spec.start >= 0 && fd_spec.stop <= 1 || error("`f_d` range must stay within [0, 1].")

    runtime = ExperimentRuntime(
        _prompt_int(output, input, "Repetitions per grid point", 5),
        _prompt_nonnegative_int(output, input, "Base seed", 42),
        _prompt_parallelism(output, input),
        _prompt_int(output, input, "Chunk size", 4),
        _prompt_bool(output, input, "Store frustration metrics", true),
        _prompt_nonnegative_int(output, input, "Fatal failure threshold", 0),
    )

    content = render_manifest_toml(
        name;
        description=description,
        sqlite_path=sqlite_path,
        notes=notes,
        model=model,
        d_spec=d_spec,
        fd_spec=fd_spec,
        configs=configs,
        num_issues_values=num_issues_values,
        runtime=runtime,
    )

    overwrite = false
    target_path = joinpath(abspath(String(manifests_dir)), filename)
    if isfile(target_path)
        overwrite = _prompt_bool(output, input, "Manifest already exists. Overwrite", false)
        overwrite || error("Refused to overwrite existing manifest.")
    end

    saved_path = save_manifest(manifests_dir, filename, content; overwrite=overwrite)
    manifest = load_manifest(saved_path)
    validate_manifest(manifest)

    println(output, "Saved manifest: $saved_path")
    _print_manifest_summary(manifest, output)
    return saved_path
end

function _manifest_path(args::Vector{String})
    for index in 1:length(args)
        if args[index] == "--manifest"
            index < length(args) || error("`--manifest` requires a path.")
            return args[index + 1]
        end
    end
    error("`--manifest` is required.")
end

function _print_manifest_summary(manifest::ExperimentManifest, output::IO = stdout)
    points = expand_points(manifest)
    runs = expand_runs(manifest)
    println(output, "Manifest: $(manifest.path)")
    println(output, "Experiment: $(manifest.name)")
    println(output, "Database: $(manifest.sqlite_path)")
    println(output, "Points: $(length(points))")
    println(output, "Runs: $(length(runs))")
    println(output, "Configs: $(join(manifest.configs, ", "))")
    println(output, "Issue counts: $(join(manifest.num_issues_values, ", "))")
end

function run_command(args::Vector{String}; input::IO = stdin, output::IO = stdout)
    isempty(args) && error(_usage())
    command = args[1]

    if command == "wizard"
        run_wizard(; input=input, output=output)
        return 0
    elseif command == "validate"
        manifest = load_manifest(_manifest_path(args))
        validate_manifest(manifest)
        _print_manifest_summary(manifest, output)
        return 0
    elseif command == "summary"
        manifest = load_manifest(_manifest_path(args))
        println(output, render_summary(Database(manifest.sqlite_path), manifest))
        return 0
    elseif command == "run" || command == "resume"
        manifest = load_manifest(_manifest_path(args))
        result = run_experiment(manifest; resume=command == "resume")
        println(output, "Status: $(result.status)")
        println(output, "Failures: $(result.failure_count)")
        println(output, "Database: $(result.db_path)")
        return result.status == "completed" ? 0 : 1
    elseif command == "--help" || command == "-h" || command == "help"
        println(output, _usage())
        return 0
    end

    error("Unknown command `$command`.\n$(_usage())")
end

function main(args::Vector{String} = copy(ARGS))
    try
        return run_command(args)
    catch err
        println(stderr, sprint(showerror, err, catch_backtrace()))
        return 1
    end
end
