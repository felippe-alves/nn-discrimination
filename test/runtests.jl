using DelimitedFiles
using LinearAlgebra
using Test

include(joinpath(@__DIR__, "..", "src", "NeuralDiscrimination.jl"))
using .NeuralDiscrimination

function _write_manifest(path::String; sqlite_path::String)
    content = """
    manifest_version = 1

    [experiment]
    name = "test-experiment"
    description = "Temporary manifest for automated tests."
    sqlite_path = "$(sqlite_path)"
    notes = "Generated during tests."

    [model]
    num_inputs = 4
    num_agents = 6
    num_agents_A = 3
    num_issues = 3
    c0 = 1.0
    v0 = 1.0
    m0 = 0.0
    num_steps = 2

    [sweep]
    configs = [1, 5]

    [sweep.intensity_discrimination]
    start = -0.5
    stop = 0.5
    count = 2

    [sweep.f_d]
    start = 0.0
    stop = 1.0
    count = 2

    [runtime]
    repetitions = 2
    base_seed = 99
    parallelism = 1
    chunk_size = 2
    store_frustration = true
    """
    write(path, content)
end

function _approx_tuple(lhs, rhs; atol=1e-9)
    return all(isapprox.(collect(lhs), collect(rhs); atol=atol, rtol=1e-9))
end

@testset "Manifest validation and expansion" begin
    mktempdir() do dir
        manifest_path = joinpath(dir, "experiment.toml")
        _write_manifest(manifest_path; sqlite_path="results.sqlite")
        manifest = load_manifest(manifest_path)
        @test validate_manifest(manifest) === manifest
        @test length(expand_points(manifest)) == 8
        @test length(expand_runs(manifest)) == 16
        @test all(run -> run.point.num_discriminators in (0, 3), expand_runs(manifest))
    end
end

@testset "Interactive wizard saves manifests" begin
    mktempdir() do dir
        manifests_dir = joinpath(dir, "manifests")
        input = IOBuffer(join([
            "wizard test",
            "wizard-generated manifest",
            "notes from wizard",
            "wizard-test.toml",
            "../output/wizard-test.sqlite",
            "12",
            "6",
            "8",
            "20",
            "1.0",
            "1.0",
            "0.0",
            "5",
            "1,5",
            "20,40",
            "-0.5",
            "0.5",
            "3",
            "0.0",
            "1.0",
            "4",
            "2",
            "123",
            "1",
            "2",
            "y",
            "0",
        ], "\n") * "\n")
        output = IOBuffer()

        saved_path = run_wizard(; input=input, output=output, manifests_dir=manifests_dir)
        @test saved_path == joinpath(manifests_dir, "wizard-test.toml")
        @test isfile(saved_path)

        manifest = load_manifest(saved_path)
        @test manifest.name == "wizard test"
        @test manifest.sqlite_path == joinpath(dir, "output", "wizard-test.sqlite")
        @test manifest.configs == [1, 5]
        @test manifest.num_issues_values == [20, 40]
        @test manifest.runtime.parallelism == 1
        @test manifest.runtime.store_frustration == true
        @test occursin("Saved manifest:", String(take!(output)))
    end
end

@testset "Order parameters and frustration" begin
    weights = [1.0 0.0; 0.0 1.0; -1.0 0.0]
    covariances = [Matrix{Float64}(I, 2, 2) for _ in 1:3]
    mistrust_means = zeros(3, 3)
    mistrust_variances = ones(3, 3)
    parties = ["A", "A", "B"]
    discriminators = [true, false, true]
    issues = [NeuralDiscrimination.normalize_vector([1.0, 1.0]), NeuralDiscrimination.normalize_vector([1.0, -1.0])]

    model = build_model_from_snapshot(weights, covariances, mistrust_means, mistrust_variances, parties, discriminators, issues, 0.1, 0, 5)
    r_w_mu, r_mu_c, r_c_w = order_parameters(model)
    b_a, b_i = frustration(model)

    @test isapprox(r_w_mu, 0.0; atol=1e-9)
    @test isapprox(r_mu_c, 0.0; atol=1e-9)
    @test isapprox(r_c_w, 1 / 3; atol=1e-9)
    @test isapprox(b_a, 0.0; atol=1e-9)
    @test isapprox(b_i, 0.0; atol=1e-9)
end

@testset "Pairwise metric helpers" begin
    rho = [
        1.0 0.5 -0.25
        0.5 1.0 0.75
        -0.25 0.75 1.0
    ]
    eta = [
        1.0 0.2 -0.6
        0.4 1.0 0.1
        -0.8 0.3 1.0
    ]
    parties = ["A", "A", "B"]

    @test _approx_tuple(order_parameters_from_pairwise(rho, eta, parties), (19 / 120, 4 / 15, 0.0))
    @test _approx_tuple(frustration_from_pairwise(rho, eta), (-0.044, -0.09375))
end

@testset "LLM final-state metrics" begin
    stances = [
        1.0 0.0
        0.0 1.0
        -1.0 0.0
    ]
    trust = [
        1.0 0.2 -0.6
        0.4 1.0 0.1
        -0.8 0.3 1.0
    ]
    state = LLMFinalState([1, 2, 3], ["A", "A", "B"], stances, trust)
    metrics = llm_metrics_from_state(state)

    @test _approx_tuple((metrics.r_w_mu, metrics.r_mu_c, metrics.r_c_w), (7 / 30, 4 / 15, 1 / 3))
    @test _approx_tuple((metrics.balance_affective, metrics.balance_ideological), (-0.044, 0.0))
    @test _approx_tuple((metrics.rho[1, 2], metrics.rho[1, 3], metrics.rho[2, 3]), (0.0, -1.0, 0.0))
    @test occursin("\"metric_status\":\"completed\"", llm_metrics_json(metrics; run_id=42))
end

@testset "Vector metrics use pairwise helper semantics" begin
    weights = [1.0 0.0; 0.0 1.0; -1.0 0.0]
    covariances = [Matrix{Float64}(I, 2, 2) for _ in 1:3]
    mistrust_means = zeros(3, 3)
    mistrust_variances = ones(3, 3)
    parties = ["A", "A", "B"]
    discriminators = [true, false, true]
    issues = [NeuralDiscrimination.normalize_vector([1.0, 1.0]), NeuralDiscrimination.normalize_vector([1.0, -1.0])]

    model = build_model_from_snapshot(weights, covariances, mistrust_means, mistrust_variances, parties, discriminators, issues, 0.1, 0, 5)
    rho, eta = NeuralDiscrimination._pairwise_matrices(model)

    @test _approx_tuple(order_parameters(model), order_parameters_from_pairwise(rho, eta, parties))
    @test _approx_tuple(frustration(model), frustration_from_pairwise(rho, eta))
    @test NeuralDiscrimination.measure_model(model; include_frustration=true) == (
        order_parameters_from_pairwise(rho, eta, parties),
        frustration_from_pairwise(rho, eta),
    )
end

@testset "Python schedule parity" begin
    mktempdir() do dir
        helper = joinpath(@__DIR__, "python_schedule_dump.py")
        run(`python3 $(helper) $(dir)`)

        weights = Float64.(readdlm(joinpath(dir, "weights.tsv"), '\t'))
        mistrust_means = Float64.(readdlm(joinpath(dir, "mistrust_means.tsv"), '\t'))
        mistrust_vars = Float64.(readdlm(joinpath(dir, "mistrust_vars.tsv"), '\t'))
        issues_matrix = Float64.(readdlm(joinpath(dir, "issues.tsv"), '\t'))
        schedule = Int.(readdlm(joinpath(dir, "schedule.tsv"), '\t'))
        expected_order = vec(Float64.(readdlm(joinpath(dir, "expected_order.tsv"), '\t')))
        expected_frustration = vec(Float64.(readdlm(joinpath(dir, "expected_frustration.tsv"), '\t')))
        discriminators = Vector{Bool}(vec(Int.(readdlm(joinpath(dir, "discriminators.tsv"), '\t'))) .== 1)
        parties = String.(filter(!isempty, split(read(joinpath(dir, "parties.txt"), String), '\n')))

        covariances = Matrix{Float64}[]
        for idx in 1:length(parties)
            push!(covariances, Float64.(readdlm(joinpath(dir, "covariance_$(idx).tsv"), '\t')))
        end

        issues = [vec(issues_matrix[idx, :]) for idx in axes(issues_matrix, 1)]
        model = build_model_from_snapshot(weights, covariances, mistrust_means, mistrust_vars, parties, discriminators, issues, 0.25, 1, 5)

        for row in eachrow(schedule)
            replay_interaction!(model, row[1], row[2], row[3])
        end

        @test _approx_tuple(order_parameters(model), Tuple(expected_order); atol=1e-8)
        @test _approx_tuple(frustration(model), Tuple(expected_frustration); atol=1e-8)
    end
end

@testset "Database-backed experiment run" begin
    mktempdir() do dir
        manifest_path = joinpath(dir, "experiment.toml")
        sqlite_path = joinpath(dir, "results.sqlite")
        _write_manifest(manifest_path; sqlite_path=sqlite_path)
        manifest = load_manifest(manifest_path)

        result = run_experiment(manifest)
        @test result.status == "completed"

        db = Database(sqlite_path)
        summary = render_summary(db, manifest)
        @test occursin("Experiment: test-experiment", summary)
        @test occursin("Points: 8", summary)

        resumed = run_experiment(manifest; resume=true)
        @test resumed.status == "completed"
        @test resumed.pending_runs == 0
    end
end
