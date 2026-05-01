#!/usr/bin/env julia

include(joinpath(@__DIR__, "..", "src", "NeuralDiscrimination.jl"))

using .NeuralDiscrimination

function _usage()
    return """
    Usage:
      julia --project=. bin/llm_metrics.jl --sqlite PATH --run-id ID [--write] [--no-frustration]
    """
end

function _parse_args(args)
    db_path = nothing
    run_id = nothing
    write = false
    include_frustration = true

    index = 1
    while index <= length(args)
        arg = args[index]
        if arg == "--sqlite"
            index += 1
            index <= length(args) || error("--sqlite requires a path")
            db_path = args[index]
        elseif arg == "--run-id"
            index += 1
            index <= length(args) || error("--run-id requires an integer")
            run_id = parse(Int, args[index])
        elseif arg == "--write"
            write = true
        elseif arg == "--no-frustration"
            include_frustration = false
        elseif arg in ("-h", "--help")
            println(_usage())
            exit(0)
        else
            error("unknown argument $(arg)")
        end
        index += 1
    end

    db_path === nothing && error("--sqlite is required")
    run_id === nothing && error("--run-id is required")
    return String(db_path), run_id, write, include_frustration
end

function main(args=ARGS)
    try
        db_path, run_id, should_write, include_frustration = _parse_args(args)
        metrics = compute_llm_metrics(db_path, run_id; include_frustration=include_frustration)
        if should_write
            write_llm_metrics!(db_path, run_id, metrics)
        end
        println(llm_metrics_json(metrics; run_id=run_id))
        return 0
    catch err
        print(stderr, "llm_metrics: ")
        showerror(stderr, err)
        println(stderr)
        return 1
    end
end

exit(main())
