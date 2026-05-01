mutable struct ProgressState
    total_runs::Int
    total_points::Int
    completed_runs::Int
    completed_points::Int
    failures::Int
    started_at::Float64
    lock::ReentrantLock
end

function ProgressState(total_runs::Int, total_points::Int, completed_runs::Int, completed_points::Int)
    return ProgressState(total_runs, total_points, completed_runs, completed_points, 0, time(), ReentrantLock())
end

function _render_bar(current::Int, total::Int; width::Int = 28)
    total == 0 && return repeat("=", width)
    ratio = clamp(current / total, 0.0, 1.0)
    filled = min(width, floor(Int, ratio * width))
    return repeat("=", filled) * repeat("-", width - filled)
end

function _print_progress(state::ProgressState)
    elapsed = round(time() - state.started_at; digits=1)
    bar = _render_bar(state.completed_runs, state.total_runs)
    print(
        stderr,
        "\rRuns [",
        bar,
        "] ",
        state.completed_runs,
        "/",
        state.total_runs,
        " | Points ",
        state.completed_points,
        "/",
        state.total_points,
        " | Failures ",
        state.failures,
        " | Elapsed ",
        elapsed,
        "s",
    )
    flush(stderr)
end

function _finish_progress(state::ProgressState)
    lock(state.lock) do
        _print_progress(state)
        println(stderr)
    end
end

function _chunk_ranges(record_count::Int, chunk_size::Int)
    chunks = UnitRange{Int}[]
    for start_index in 1:chunk_size:record_count
        end_index = min(start_index + chunk_size - 1, record_count)
        push!(chunks, start_index:end_index)
    end
    return chunks
end

function _effective_parallelism(runtime::ExperimentRuntime)
    available = Threads.nthreads()
    return runtime.parallelism === :auto ? available : min(available, runtime.parallelism)
end

function _metrics_for_run(run::RunRecord, manifest::ExperimentManifest)
    model = Model(
        manifest.model.num_inputs,
        manifest.model.num_agents,
        manifest.model.num_agents_A,
        run.point.num_discriminators,
        run.point.num_issues,
        run.point.d_value,
        manifest.model.c0,
        manifest.model.v0,
        manifest.model.m0,
        manifest.model.num_steps,
        run.point.config,
        run.seed,
    )
    run_model!(model)
    metrics, frustration_metrics = measure_model(model; include_frustration=manifest.runtime.store_frustration)
    return (
        metrics=(r_w_mu=metrics[1], r_mu_c=metrics[2], r_c_w=metrics[3]),
        frustration_metrics=frustration_metrics === nothing ? nothing : (
            balance_affective=frustration_metrics[1],
            balance_ideological=frustration_metrics[2],
        ),
    )
end

function _planned_status(
    point_ids::Dict{NTuple{4, Int}, Int},
    statuses::Dict{Tuple{Int, Int, Int}, String},
    run::RunRecord,
)
    point_id = point_ids[(run.point.config, run.point.d_index, run.point.fd_index, run.point.num_issues)]
    key = (point_id, run.repetition, run.seed)
    return point_id, get(statuses, key, "missing")
end

function _build_pending_runs(
    manifest::ExperimentManifest,
    points::Vector{ExperimentPoint},
    point_ids::Dict{NTuple{4, Int}, Int},
    statuses::Dict{Tuple{Int, Int, Int}, String},
)
    pending = RunRecord[]
    sizehint!(pending, length(points) * manifest.runtime.repetitions)
    completed_runs = 0
    per_point_completed = Dict{Int, Int}()

    for point in points
        point_id = point_ids[(point.config, point.d_index, point.fd_index, point.num_issues)]
        for repetition in 1:manifest.runtime.repetitions
            run = RunRecord(point, repetition, _derive_seed(manifest, point, repetition))
            _, status = _planned_status(point_ids, statuses, run)
            if status == "completed"
                completed_runs += 1
                per_point_completed[point_id] = get(per_point_completed, point_id, 0) + 1
            else
                push!(pending, run)
            end
        end
    end

    completed_points = 0
    for point in points
        point_id = point_ids[(point.config, point.d_index, point.fd_index, point.num_issues)]
        if get(per_point_completed, point_id, 0) >= manifest.runtime.repetitions
            completed_points += 1
        end
    end

    total_runs = length(points) * manifest.runtime.repetitions
    return total_runs, pending, completed_runs, completed_points, per_point_completed
end

function _worker!(
    chunk_channel::Channel{UnitRange{Int}},
    pending::Vector{RunRecord},
    manifest::ExperimentManifest,
    db::Database,
    experiment_id::Int,
    point_ids::Dict{NTuple{4, Int}, Int},
    per_point_completed::Dict{Int, Int},
    progress::ProgressState,
    fatal_failures::Base.Threads.Atomic{Int},
)
    for chunk in chunk_channel
        successes = PersistedRunSuccess[]
        failures = PersistedRunFailure[]
        sizehint!(successes, length(chunk))
        sizehint!(failures, length(chunk))

        for run_index in chunk
            if manifest.runtime.fatal_threshold > 0 && fatal_failures[] >= manifest.runtime.fatal_threshold
                return nothing
            end

            run = pending[run_index]
            point_id = point_ids[(run.point.config, run.point.d_index, run.point.fd_index, run.point.num_issues)]
            started = time()
            try
                result = _metrics_for_run(run, manifest)
                elapsed = time() - started
                push!(
                    successes,
                    PersistedRunSuccess(
                        point_id,
                        run,
                        elapsed,
                        result.metrics,
                        result.frustration_metrics,
                    ),
                )
            catch err
                elapsed = time() - started
                push!(failures, PersistedRunFailure(point_id, run, elapsed, sprint(showerror, err, catch_backtrace())))
                Base.Threads.atomic_add!(fatal_failures, 1)
            end
        end

        record_run_results!(db, experiment_id, successes, failures)

        lock(progress.lock) do
            for success in successes
                progress.completed_runs += 1
                per_point_completed[success.point_id] = get(per_point_completed, success.point_id, 0) + 1
                if per_point_completed[success.point_id] == manifest.runtime.repetitions
                    progress.completed_points += 1
                end
            end
            progress.failures += length(failures)
            _print_progress(progress)
        end
    end
    return nothing
end

function run_experiment(manifest::ExperimentManifest; resume::Bool = false)
    validate_manifest(manifest)
    db = Database(manifest.sqlite_path)
    ensure_database!(db)

    experiment_id = upsert_experiment!(db, manifest, "running")
    points = expand_points(manifest)
    upsert_points!(db, experiment_id, points)
    point_ids = load_point_ids(db, experiment_id)
    statuses = load_run_statuses(db, experiment_id)
    total_runs, pending, completed_runs, completed_points, per_point_completed = _build_pending_runs(manifest, points, point_ids, statuses)

    progress = ProgressState(total_runs, length(points), completed_runs, completed_points)
    lock(progress.lock) do
        _print_progress(progress)
    end

    if isempty(pending)
        aggregates = compute_aggregates(db, experiment_id)
        set_experiment_status!(db, experiment_id, "completed")
        _finish_progress(progress)
        return (
            experiment_id=experiment_id,
            status="completed",
            pending_runs=0,
            failure_count=progress.failures,
            aggregates=aggregates,
            db_path=manifest.sqlite_path,
            resumed=resume,
        )
    end

    worker_count = _effective_parallelism(manifest.runtime)
    chunks = _chunk_ranges(length(pending), manifest.runtime.chunk_size)
    queue = Channel{UnitRange{Int}}(length(chunks))
    for chunk in chunks
        put!(queue, chunk)
    end
    close(queue)

    fatal_failures = Base.Threads.Atomic{Int}(0)
    tasks = [Threads.@spawn _worker!(queue, pending, manifest, db, experiment_id, point_ids, per_point_completed, progress, fatal_failures) for _ in 1:worker_count]
    wait.(tasks)

    aggregates = compute_aggregates(db, experiment_id)
    final_status = (manifest.runtime.fatal_threshold > 0 && fatal_failures[] >= manifest.runtime.fatal_threshold) ? "failed" : "completed"
    set_experiment_status!(db, experiment_id, final_status)
    _finish_progress(progress)

    return (
        experiment_id=experiment_id,
        status=final_status,
        pending_runs=length(pending),
        failure_count=progress.failures,
        aggregates=aggregates,
        db_path=manifest.sqlite_path,
        resumed=resume,
    )
end
