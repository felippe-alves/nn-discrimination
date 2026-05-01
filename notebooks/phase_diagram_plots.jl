### A Pluto.jl notebook ###
# v0.20.24

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 7ce6a2db-df60-4cf1-8bb3-9f3d3df337f6
begin
    using Pkg

    repo_root = normpath(joinpath(@__DIR__, ".."))
    Pkg.activate(repo_root)

    required_packages = ["CairoMakie", "DBInterface", "DataFrames", "PlutoUI", "SQLite"]
    missing_packages = [
        package for package in required_packages
        if !haskey(Pkg.project().dependencies, package)
    ]

    isempty(missing_packages) || Pkg.add(missing_packages)

    using CairoMakie
    using DBInterface
    using DataFrames
    using PlutoUI
    using SQLite
    using Statistics
    using TOML

    CairoMakie.activate!()
end

# ╔═╡ 1ced9866-6ea5-462d-b6b8-d956625619d8
begin
    macro bind(def, element)
        quote
            local el = $(esc(element))
            global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : missing
            el
        end
    end
end

# ╔═╡ d3ec9fbf-ecc3-4d5f-bc71-a157851f819b
md"""
# Phase Diagram Notebook

This notebook reads the finished experiment defined in `manifests/phase-diagram.toml`,
loads the aggregate results from SQLite, and plots the phase diagrams with Makie.

If the Makie/DataFrames/SQLite packages are not already present in the repo environment,
the first cell adds them automatically.
"""

# ╔═╡ 14de4cd8-f77d-4d07-9c1c-9dd3d75ce4bc
begin
    manifest_path = joinpath(repo_root, "manifests", "phase-diagram.toml")
    manifest_data = TOML.parsefile(manifest_path)
    experiment_name = manifest_data["experiment"]["name"]
    sqlite_path = normpath(joinpath(dirname(manifest_path), manifest_data["experiment"]["sqlite_path"]))

    (; manifest_path, sqlite_path, experiment_name)
end

# ╔═╡ 0da68093-f153-493d-991f-e2f5332d75ff
begin
    db = SQLite.DB(sqlite_path)

    experiments = DataFrame(
        DBInterface.execute(
            db,
            """
            SELECT id, name, status, started_at, finished_at
            FROM experiments
            WHERE name = ?
            ORDER BY id DESC
            """,
            (experiment_name,),
        ),
    )

    @assert !isempty(experiments) "No experiments named $(experiment_name) were found in $(sqlite_path)."

    experiments
end

# ╔═╡ 3a6dc662-dfdd-4fc6-acdc-1f48198fb4d7
md"""
`$(nrow(experiments))` matching experiment record(s) found in `$(sqlite_path)`.
Select which stored run to visualize below.
"""

# ╔═╡ 8daa6150-660c-4cd0-a468-7b97bd866439
@bind selected_experiment_id PlutoUI.Select(
    [
        row.id => "#$(row.id) | $(row.status) | started $(row.started_at)"
        for row in eachrow(experiments)
    ];
    default = first(experiments.id),
)

# ╔═╡ 4812d2aa-08d5-4db2-8ec0-95fe95a73c4e
begin
    aggregated = DataFrame(
        DBInterface.execute(
            db,
            """
            SELECT
                ep.experiment_id,
                ep.config,
                ep.num_issues,
                ep.d_index,
                ep.d_value,
                ep.fd_index,
                ep.fd_value,
                ep.num_discriminators,
                ar.completed_runs,
                ar.r_w_mu_mean,
                ar.r_w_mu_std,
                ar.r_mu_c_mean,
                ar.r_mu_c_std,
                ar.r_c_w_mean,
                ar.r_c_w_std,
                ar.balance_affective_mean,
                ar.balance_affective_std,
                ar.balance_ideological_mean,
                ar.balance_ideological_std
            FROM aggregate_results ar
            JOIN experiment_points ep ON ep.id = ar.point_id
            WHERE ep.experiment_id = ?
            ORDER BY ep.config, ep.num_issues, ep.d_index, ep.fd_index
            """,
            (selected_experiment_id,),
        ),
    )

    @assert !isempty(aggregated) "No aggregate rows were found for experiment id $(selected_experiment_id)."

    aggregated
end

# ╔═╡ 567af76c-8be3-4d20-beb0-d5e21cb1408c
begin
    available_configs = sort(unique(aggregated.config))
    available_issue_counts = sort(unique(aggregated.num_issues))

    metric_labels = Dict(
        :r_w_mu_mean => "r_w_mu mean",
        :r_mu_c_mean => "r_mu_c mean",
        :r_c_w_mean => "r_c_w mean",
        :balance_affective_mean => "affective balance mean",
        :balance_ideological_mean => "ideological balance mean",
        :r_w_mu_std => "r_w_mu std",
        :r_mu_c_std => "r_mu_c std",
        :r_c_w_std => "r_c_w std",
        :balance_affective_std => "affective balance std",
        :balance_ideological_std => "ideological balance std",
    )

    mean_metrics = [
        :r_w_mu_mean,
        :r_mu_c_mean,
        :r_c_w_mean,
        :balance_affective_mean,
        :balance_ideological_mean,
    ]

    std_metrics = [
        :r_w_mu_std,
        :r_mu_c_std,
        :r_c_w_std,
        :balance_affective_std,
        :balance_ideological_std,
    ]

    (; available_configs, available_issue_counts, metric_labels, mean_metrics, std_metrics)
end

# ╔═╡ 3f775da5-a6ca-421f-9ca8-042f6bdf7d7a
begin
    controls = md"## Controls"
    controls
end

# ╔═╡ 1e71d75f-d6b0-4c95-9619-3664b1e7ca6e
@bind selected_config PlutoUI.Select(available_configs; default = first(available_configs))

# ╔═╡ 304e2a2c-6753-48ed-a8f7-0b778f6ab93e
@bind selected_num_issues PlutoUI.Select(available_issue_counts; default = first(available_issue_counts))

# ╔═╡ 152a5b14-c26e-4939-a2e7-757cd2516e8b
@bind selected_metric PlutoUI.Select(
    [metric => metric_labels[metric] for metric in vcat(mean_metrics, std_metrics)];
    default = first(mean_metrics),
)

# ╔═╡ 925afad0-3f2d-42f1-93cc-50ad91cb0f94
begin
    filtered = subset(
        aggregated,
        :config => ByRow(==(selected_config)),
        :num_issues => ByRow(==(selected_num_issues)),
    )

    @assert !isempty(filtered) "No rows matched config=$(selected_config), num_issues=$(selected_num_issues)."

    filtered
end

# ╔═╡ ddc35bf8-07b8-42a5-bff3-f998cd118d7b
begin
    function grid_for(frame::DataFrame, metric::Symbol)
        d_values = sort(unique(frame.d_value))
        fd_values = sort(unique(frame.fd_value))
        matrix = fill(NaN, length(d_values), length(fd_values))

        d_lookup = Dict(value => index for (index, value) in enumerate(d_values))
        fd_lookup = Dict(value => index for (index, value) in enumerate(fd_values))

        for row in eachrow(frame)
            matrix[d_lookup[row.d_value], fd_lookup[row.fd_value]] = row[metric]
        end

        return d_values, fd_values, matrix
    end

    function finite_values(matrix)
        return [value for value in vec(matrix) if isfinite(value)]
    end

    function color_settings(metric::Symbol, values::Vector{Float64})
        if isempty(values)
            return (; colormap = :viridis, colorrange = (0.0, 1.0))
        elseif occursin("_std", String(metric))
            upper = max(maximum(values), eps())
            return (; colormap = :viridis, colorrange = (0.0, upper))
        elseif metric in (:r_mu_c_mean, :r_c_w_mean)
            bound = max(abs(minimum(values)), abs(maximum(values)), eps())
            return (; colormap = :vik, colorrange = (-bound, bound))
        else
            lower = minimum(values)
            upper = maximum(values)
            return (; colormap = :magma, colorrange = lower == upper ? (lower - 1e-6, upper + 1e-6) : (lower, upper))
        end
    end

    function phase_figure(frame::DataFrame, metric::Symbol; title::AbstractString)
        d_values, fd_values, matrix = grid_for(frame, metric)
        settings = color_settings(metric, finite_values(matrix))

        fig = Figure(size = (900, 700))
        ax = Axis(
            fig[1, 1];
            title = title,
            xlabel = "intensity_discrimination",
            ylabel = "f_d",
        )

        hm = heatmap!(
            ax,
            d_values,
            fd_values,
            matrix;
            colormap = settings.colormap,
            colorrange = settings.colorrange,
        )

        Colorbar(fig[1, 2], hm, label = metric_labels[metric])
        return fig
    end

    function overview_figure(frame::DataFrame, metrics::Vector{Symbol}; title::AbstractString)
        fig = Figure(size = (1400, 900))
        fig[0, :] = Label(fig, title; fontsize = 22)

        for (index, metric) in enumerate(metrics)
            row = fld(index - 1, 3) + 1
            col = mod1(index, 3)
            d_values, fd_values, matrix = grid_for(frame, metric)
            settings = color_settings(metric, finite_values(matrix))

            ax = Axis(
                fig[row, col];
                title = metric_labels[metric],
                xlabel = "intensity_discrimination",
                ylabel = "f_d",
            )

            hm = heatmap!(
                ax,
                d_values,
                fd_values,
                matrix;
                colormap = settings.colormap,
                colorrange = settings.colorrange,
            )

            Colorbar(fig[row, col + 3], hm, width = 14)
        end

        return fig
    end
end

# ╔═╡ 29d1d86c-73e3-4494-a2fb-cf4cfba11d51
md"""
The selected slice contains `$(nrow(filtered))` aggregate points,
covering `$(length(unique(filtered.d_value)))` values of `d`
and `$(length(unique(filtered.fd_value)))` values of `f_d`.
"""

# ╔═╡ 2d9fcfe8-1257-4f0a-b5ec-ac4fc9f85f47
phase_figure(
    filtered,
    selected_metric;
    title = "Experiment #$(selected_experiment_id), config=$(selected_config), num_issues=$(selected_num_issues)",
)

# ╔═╡ a5dd26d1-b819-46cb-a363-a1a245ff2dc4
overview_figure(
    filtered,
    mean_metrics;
    title = "Mean phase diagrams for experiment #$(selected_experiment_id)",
)

# ╔═╡ a443ce92-68a9-4994-84b2-91322c4989b2
overview_figure(
    filtered,
    std_metrics;
    title = "Uncertainty maps for experiment #$(selected_experiment_id)",
)

# ╔═╡ Cell order:
# ╠═7ce6a2db-df60-4cf1-8bb3-9f3d3df337f6
# ╠═1ced9866-6ea5-462d-b6b8-d956625619d8
# ╟─d3ec9fbf-ecc3-4d5f-bc71-a157851f819b
# ╠═14de4cd8-f77d-4d07-9c1c-9dd3d75ce4bc
# ╠═0da68093-f153-493d-991f-e2f5332d75ff
# ╟─3a6dc662-dfdd-4fc6-acdc-1f48198fb4d7
# ╠═8daa6150-660c-4cd0-a468-7b97bd866439
# ╠═4812d2aa-08d5-4db2-8ec0-95fe95a73c4e
# ╠═567af76c-8be3-4d20-beb0-d5e21cb1408c
# ╠═3f775da5-a6ca-421f-9ca8-042f6bdf7d7a
# ╠═1e71d75f-d6b0-4c95-9619-3664b1e7ca6e
# ╠═304e2a2c-6753-48ed-a8f7-0b778f6ab93e
# ╠═152a5b14-c26e-4939-a2e7-757cd2516e8b
# ╠═925afad0-3f2d-42f1-93cc-50ad91cb0f94
# ╠═ddc35bf8-07b8-42a5-bff3-f998cd118d7b
# ╟─29d1d86c-73e3-4494-a2fb-cf4cfba11d51
# ╠═2d9fcfe8-1257-4f0a-b5ec-ac4fc9f85f47
# ╠═a5dd26d1-b819-46cb-a363-a1a245ff2dc4
# ╠═a443ce92-68a9-4994-84b2-91322c4989b2
