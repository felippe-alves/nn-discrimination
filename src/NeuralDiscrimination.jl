module NeuralDiscrimination

using Dates
using DelimitedFiles
using LinearAlgebra
using Printf
using Random
using SHA
using Statistics
using TOML

include("manifest.jl")
include("metrics.jl")
include("model.jl")
include("llm_metrics.jl")
include("database.jl")
include("runner.jl")
include("cli.jl")

export AggregateStats,
    Agent,
    Database,
    ExperimentManifest,
    ExperimentPoint,
    ExperimentRuntime,
    LinspaceSpec,
    Model,
    ModelConfig,
    RunRecord,
    build_model_from_snapshot,
    compute_aggregates,
    expand_points,
    expand_runs,
    frustration,
    frustration_from_pairwise,
    compute_llm_metrics,
    LLMFinalState,
    llm_metrics_from_state,
    llm_metrics_json,
    load_llm_final_state,
    pairwise_rho_from_stances,
    write_llm_metrics!,
    load_manifest,
    main,
    order_parameters,
    order_parameters_from_pairwise,
    render_summary,
    render_manifest_toml,
    replay_interaction!,
    run_command,
    run_experiment,
    run_model!,
    run_wizard,
    save_manifest,
    validate_manifest

end
