struct Database
    path::String
    lock::ReentrantLock
end

struct AggregateStats
    completed_runs::Int
    r_w_mu_mean::Float64
    r_w_mu_std::Float64
    r_mu_c_mean::Float64
    r_mu_c_std::Float64
    r_c_w_mean::Float64
    r_c_w_std::Float64
    balance_affective_mean::Union{Nothing, Float64}
    balance_affective_std::Union{Nothing, Float64}
    balance_ideological_mean::Union{Nothing, Float64}
    balance_ideological_std::Union{Nothing, Float64}
end

struct PersistedRunSuccess
    point_id::Int
    run::RunRecord
    elapsed_seconds::Float64
    metrics::NamedTuple{(:r_w_mu, :r_mu_c, :r_c_w), Tuple{Float64, Float64, Float64}}
    frustration_metrics::Union{Nothing, NamedTuple{(:balance_affective, :balance_ideological), Tuple{Float64, Float64}}}
end

struct PersistedRunFailure
    point_id::Int
    run::RunRecord
    elapsed_seconds::Float64
    error_text::String
end

function Database(path::AbstractString)
    return Database(abspath(String(path)), ReentrantLock())
end

_sql_string(value::AbstractString) = "'" * replace(String(value), "'" => "''") * "'"
_sql_string(value::Nothing) = "NULL"
_sql_number(value::Real) = @sprintf("%.17g", Float64(value))

function _sqlite3_read_file(db::Database, sql::AbstractString)
    mkpath(dirname(db.path))
    path, io = mktemp()
    try
        write(io, String(sql))
        close(io)
        command = `sqlite3 $(db.path) $(string(".read ", path))`
        return read(command, String)
    finally
        isopen(io) && close(io)
        isfile(path) && rm(path; force=true)
    end
end

function _run_sql_script(db::Database, script::AbstractString)
    return _sqlite3_read_file(db, script)
end

function _query_rows(db::Database, query::AbstractString)
    output = _sqlite3_read_file(db, ".mode tabs\n.headers off\n" * String(query))
    isempty(strip(output)) && return Vector{Vector{String}}()
    return [split(line, '\t') for line in split(chomp(output), '\n')]
end

function ensure_database!(db::Database)
    schema = """
    PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS experiments (
        id INTEGER PRIMARY KEY,
        manifest_hash TEXT NOT NULL UNIQUE,
        manifest_path TEXT NOT NULL,
        name TEXT NOT NULL,
        description TEXT NOT NULL,
        notes TEXT NOT NULL,
        sqlite_path TEXT NOT NULL,
        status TEXT NOT NULL,
        runner_version TEXT NOT NULL,
        started_at TEXT NOT NULL,
        finished_at TEXT,
        manifest_content TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS experiment_points (
        id INTEGER PRIMARY KEY,
        experiment_id INTEGER NOT NULL REFERENCES experiments(id),
        config INTEGER NOT NULL,
        config_index INTEGER NOT NULL,
        d_index INTEGER NOT NULL,
        d_value REAL NOT NULL,
        fd_index INTEGER NOT NULL,
        fd_value REAL NOT NULL,
        num_issues INTEGER NOT NULL,
        issues_index INTEGER NOT NULL,
        repetitions INTEGER NOT NULL,
        num_discriminators INTEGER NOT NULL,
        UNIQUE(experiment_id, config, d_index, fd_index, num_issues)
    );
    CREATE TABLE IF NOT EXISTS runs (
        id INTEGER PRIMARY KEY,
        experiment_id INTEGER NOT NULL REFERENCES experiments(id),
        point_id INTEGER NOT NULL REFERENCES experiment_points(id),
        repetition INTEGER NOT NULL,
        seed INTEGER NOT NULL,
        status TEXT NOT NULL,
        started_at TEXT,
        finished_at TEXT,
        elapsed_seconds REAL,
        error_text TEXT,
        UNIQUE(experiment_id, point_id, repetition, seed)
    );
    CREATE TABLE IF NOT EXISTS order_parameter_results (
        run_id INTEGER PRIMARY KEY REFERENCES runs(id),
        r_w_mu REAL NOT NULL,
        r_mu_c REAL NOT NULL,
        r_c_w REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS frustration_results (
        run_id INTEGER PRIMARY KEY REFERENCES runs(id),
        balance_affective REAL NOT NULL,
        balance_ideological REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS aggregate_results (
        point_id INTEGER PRIMARY KEY REFERENCES experiment_points(id),
        completed_runs INTEGER NOT NULL,
        r_w_mu_mean REAL NOT NULL,
        r_w_mu_std REAL NOT NULL,
        r_mu_c_mean REAL NOT NULL,
        r_mu_c_std REAL NOT NULL,
        r_c_w_mean REAL NOT NULL,
        r_c_w_std REAL NOT NULL,
        balance_affective_mean REAL,
        balance_affective_std REAL,
        balance_ideological_mean REAL,
        balance_ideological_std REAL
    );
    CREATE INDEX IF NOT EXISTS idx_runs_experiment_status ON runs (experiment_id, status);
    CREATE INDEX IF NOT EXISTS idx_points_experiment ON experiment_points (experiment_id);
    """

    lock(db.lock) do
        _run_sql_script(db, schema)
    end
    return db
end

function upsert_experiment!(db::Database, manifest::ExperimentManifest, status::String)
    started_at = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SS.sss")
    lock(db.lock) do
        _run_sql_script(
            db,
            """
            INSERT INTO experiments (
                manifest_hash,
                manifest_path,
                name,
                description,
                notes,
                sqlite_path,
                status,
                runner_version,
                started_at,
                finished_at,
                manifest_content
            ) VALUES (
                $(_sql_string(manifest.manifest_hash)),
                $(_sql_string(manifest.path)),
                $(_sql_string(manifest.name)),
                $(_sql_string(manifest.description)),
                $(_sql_string(manifest.notes)),
                $(_sql_string(manifest.sqlite_path)),
                $(_sql_string(status)),
                '0.1.0',
                $(_sql_string(started_at)),
                NULL,
                $(_sql_string(manifest.raw_content))
            )
            ON CONFLICT(manifest_hash) DO UPDATE SET
                manifest_path = excluded.manifest_path,
                name = excluded.name,
                description = excluded.description,
                notes = excluded.notes,
                sqlite_path = excluded.sqlite_path,
                status = excluded.status,
                manifest_content = excluded.manifest_content;
            """,
        )
        rows = _query_rows(db, "SELECT id FROM experiments WHERE manifest_hash = $(_sql_string(manifest.manifest_hash));")
        return parse(Int, rows[1][1])
    end
end

function lookup_experiment_id(db::Database, manifest_hash::String)
    rows = lock(db.lock) do
        _query_rows(db, "SELECT id FROM experiments WHERE manifest_hash = $(_sql_string(manifest_hash));")
    end
    isempty(rows) && return nothing
    return parse(Int, rows[1][1])
end

function set_experiment_status!(db::Database, experiment_id::Int, status::String)
    finished_at = status in ("completed", "failed") ? _sql_string(Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SS.sss")) : "NULL"
    lock(db.lock) do
        _run_sql_script(
            db,
            """
            UPDATE experiments
            SET status = $(_sql_string(status)),
                finished_at = $finished_at
            WHERE id = $experiment_id;
            """,
        )
    end
end

function upsert_points!(db::Database, experiment_id::Int, points::Vector{ExperimentPoint})
    statements = String["BEGIN;"]
    for point in points
        push!(
            statements,
            """
            INSERT INTO experiment_points (
                experiment_id,
                config,
                config_index,
                d_index,
                d_value,
                fd_index,
                fd_value,
                num_issues,
                issues_index,
                repetitions,
                num_discriminators
            ) VALUES (
                $experiment_id,
                $(point.config),
                $(point.config_index),
                $(point.d_index),
                $(_sql_number(point.d_value)),
                $(point.fd_index),
                $(_sql_number(point.fd_value)),
                $(point.num_issues),
                $(point.issues_index),
                $(point.repetitions),
                $(point.num_discriminators)
            )
            ON CONFLICT(experiment_id, config, d_index, fd_index, num_issues) DO UPDATE SET
                repetitions = excluded.repetitions,
                num_discriminators = excluded.num_discriminators;
            """,
        )
    end
    push!(statements, "COMMIT;")

    lock(db.lock) do
        _run_sql_script(db, join(statements, "\n"))
    end
end

function load_point_ids(db::Database, experiment_id::Int)
    rows = lock(db.lock) do
        _query_rows(
            db,
            """
            SELECT id, config, d_index, fd_index, num_issues
            FROM experiment_points
            WHERE experiment_id = $experiment_id;
            """,
        )
    end
    ids = Dict{NTuple{4, Int}, Int}()
    for row in rows
        ids[(parse(Int, row[2]), parse(Int, row[3]), parse(Int, row[4]), parse(Int, row[5]))] = parse(Int, row[1])
    end
    return ids
end

function load_run_statuses(db::Database, experiment_id::Int)
    rows = lock(db.lock) do
        _query_rows(
            db,
            """
            SELECT point_id, repetition, seed, status
            FROM runs
            WHERE experiment_id = $experiment_id;
            """,
        )
    end
    statuses = Dict{Tuple{Int, Int, Int}, String}()
    for row in rows
        statuses[(parse(Int, row[1]), parse(Int, row[2]), parse(Int, row[3]))] = row[4]
    end
    return statuses
end

function record_run_success!(
    db::Database,
    experiment_id::Int,
    point_id::Int,
    run::RunRecord,
    elapsed_seconds::Float64,
    metrics::NamedTuple;
    frustration_metrics::Union{Nothing, NamedTuple} = nothing,
)
    success = PersistedRunSuccess(point_id, run, elapsed_seconds, metrics, frustration_metrics)
    record_run_results!(db, experiment_id, PersistedRunSuccess[success], PersistedRunFailure[])
end

function record_run_failure!(
    db::Database,
    experiment_id::Int,
    point_id::Int,
    run::RunRecord,
    elapsed_seconds::Float64,
    error_text::String,
)
    failure = PersistedRunFailure(point_id, run, elapsed_seconds, error_text)
    record_run_results!(db, experiment_id, PersistedRunSuccess[], PersistedRunFailure[failure])
end

function record_run_results!(
    db::Database,
    experiment_id::Int,
    successes::Vector{PersistedRunSuccess},
    failures::Vector{PersistedRunFailure},
)
    isempty(successes) && isempty(failures) && return nothing

    statements = String["BEGIN;"]

    for success in successes
        timestamp = _sql_string(Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SS.sss"))
        push!(
            statements,
            """
            INSERT INTO runs (
                experiment_id,
                point_id,
                repetition,
                seed,
                status,
                started_at,
                finished_at,
                elapsed_seconds,
                error_text
            ) VALUES (
                $experiment_id,
                $(success.point_id),
                $(success.run.repetition),
                $(success.run.seed),
                'completed',
                $timestamp,
                $timestamp,
                $(_sql_number(success.elapsed_seconds)),
                NULL
            )
            ON CONFLICT(experiment_id, point_id, repetition, seed) DO UPDATE SET
                status = 'completed',
                started_at = excluded.started_at,
                finished_at = excluded.finished_at,
                elapsed_seconds = excluded.elapsed_seconds,
                error_text = NULL;

            INSERT INTO order_parameter_results (
                run_id,
                r_w_mu,
                r_mu_c,
                r_c_w
            ) VALUES (
                (SELECT id FROM runs WHERE experiment_id = $experiment_id AND point_id = $(success.point_id) AND repetition = $(success.run.repetition) AND seed = $(success.run.seed)),
                $(_sql_number(success.metrics.r_w_mu)),
                $(_sql_number(success.metrics.r_mu_c)),
                $(_sql_number(success.metrics.r_c_w))
            )
            ON CONFLICT(run_id) DO UPDATE SET
                r_w_mu = excluded.r_w_mu,
                r_mu_c = excluded.r_mu_c,
                r_c_w = excluded.r_c_w;
            """,
        )

        if success.frustration_metrics !== nothing
            push!(
                statements,
                """
                INSERT INTO frustration_results (
                    run_id,
                    balance_affective,
                    balance_ideological
                ) VALUES (
                    (SELECT id FROM runs WHERE experiment_id = $experiment_id AND point_id = $(success.point_id) AND repetition = $(success.run.repetition) AND seed = $(success.run.seed)),
                    $(_sql_number(success.frustration_metrics.balance_affective)),
                    $(_sql_number(success.frustration_metrics.balance_ideological))
                )
                ON CONFLICT(run_id) DO UPDATE SET
                    balance_affective = excluded.balance_affective,
                    balance_ideological = excluded.balance_ideological;
                """,
            )
        end
    end

    for failure in failures
        timestamp = _sql_string(Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SS.sss"))
        push!(
            statements,
            """
            INSERT INTO runs (
                experiment_id,
                point_id,
                repetition,
                seed,
                status,
                started_at,
                finished_at,
                elapsed_seconds,
                error_text
            ) VALUES (
                $experiment_id,
                $(failure.point_id),
                $(failure.run.repetition),
                $(failure.run.seed),
                'failed',
                $timestamp,
                $timestamp,
                $(_sql_number(failure.elapsed_seconds)),
                $(_sql_string(failure.error_text))
            )
            ON CONFLICT(experiment_id, point_id, repetition, seed) DO UPDATE SET
                status = 'failed',
                started_at = excluded.started_at,
                finished_at = excluded.finished_at,
                elapsed_seconds = excluded.elapsed_seconds,
                error_text = excluded.error_text;
            """,
        )
    end

    push!(statements, "COMMIT;")

    lock(db.lock) do
        _run_sql_script(db, join(statements, "\n"))
    end
end

function _stddev(values::Vector{Float64})
    length(values) <= 1 && return 0.0
    return std(values; corrected=true)
end

function compute_aggregates(db::Database, experiment_id::Int)
    rows = lock(db.lock) do
        _query_rows(
            db,
            """
            SELECT
                ep.id,
                opr.r_w_mu,
                opr.r_mu_c,
                opr.r_c_w,
                COALESCE(fr.balance_affective, ''),
                COALESCE(fr.balance_ideological, '')
            FROM experiment_points ep
            JOIN runs r ON r.point_id = ep.id
            JOIN order_parameter_results opr ON opr.run_id = r.id
            LEFT JOIN frustration_results fr ON fr.run_id = r.id
            WHERE ep.experiment_id = $experiment_id
              AND r.status = 'completed'
            ORDER BY ep.id;
            """,
        )
    end

    grouped = Dict{Int, Dict{Symbol, Vector{Float64}}}()
    for row in rows
        point_id = parse(Int, row[1])
        entry = get!(
            grouped,
            point_id,
            Dict(
                :r_w_mu => Float64[],
                :r_mu_c => Float64[],
                :r_c_w => Float64[],
                :balance_affective => Float64[],
                :balance_ideological => Float64[],
            ),
        )
        push!(entry[:r_w_mu], parse(Float64, row[2]))
        push!(entry[:r_mu_c], parse(Float64, row[3]))
        push!(entry[:r_c_w], parse(Float64, row[4]))
        isempty(row[5]) || push!(entry[:balance_affective], parse(Float64, row[5]))
        isempty(row[6]) || push!(entry[:balance_ideological], parse(Float64, row[6]))
    end

    statements = String["BEGIN;"]
    aggregates = Dict{Int, AggregateStats}()
    for (point_id, values) in grouped
        stats = AggregateStats(
            length(values[:r_w_mu]),
            mean(values[:r_w_mu]),
            _stddev(values[:r_w_mu]),
            mean(values[:r_mu_c]),
            _stddev(values[:r_mu_c]),
            mean(values[:r_c_w]),
            _stddev(values[:r_c_w]),
            isempty(values[:balance_affective]) ? nothing : mean(values[:balance_affective]),
            isempty(values[:balance_affective]) ? nothing : _stddev(values[:balance_affective]),
            isempty(values[:balance_ideological]) ? nothing : mean(values[:balance_ideological]),
            isempty(values[:balance_ideological]) ? nothing : _stddev(values[:balance_ideological]),
        )
        aggregates[point_id] = stats
        push!(
            statements,
            """
            INSERT INTO aggregate_results (
                point_id,
                completed_runs,
                r_w_mu_mean,
                r_w_mu_std,
                r_mu_c_mean,
                r_mu_c_std,
                r_c_w_mean,
                r_c_w_std,
                balance_affective_mean,
                balance_affective_std,
                balance_ideological_mean,
                balance_ideological_std
            ) VALUES (
                $point_id,
                $(stats.completed_runs),
                $(_sql_number(stats.r_w_mu_mean)),
                $(_sql_number(stats.r_w_mu_std)),
                $(_sql_number(stats.r_mu_c_mean)),
                $(_sql_number(stats.r_mu_c_std)),
                $(_sql_number(stats.r_c_w_mean)),
                $(_sql_number(stats.r_c_w_std)),
                $(stats.balance_affective_mean === nothing ? "NULL" : _sql_number(stats.balance_affective_mean)),
                $(stats.balance_affective_std === nothing ? "NULL" : _sql_number(stats.balance_affective_std)),
                $(stats.balance_ideological_mean === nothing ? "NULL" : _sql_number(stats.balance_ideological_mean)),
                $(stats.balance_ideological_std === nothing ? "NULL" : _sql_number(stats.balance_ideological_std))
            )
            ON CONFLICT(point_id) DO UPDATE SET
                completed_runs = excluded.completed_runs,
                r_w_mu_mean = excluded.r_w_mu_mean,
                r_w_mu_std = excluded.r_w_mu_std,
                r_mu_c_mean = excluded.r_mu_c_mean,
                r_mu_c_std = excluded.r_mu_c_std,
                r_c_w_mean = excluded.r_c_w_mean,
                r_c_w_std = excluded.r_c_w_std,
                balance_affective_mean = excluded.balance_affective_mean,
                balance_affective_std = excluded.balance_affective_std,
                balance_ideological_mean = excluded.balance_ideological_mean,
                balance_ideological_std = excluded.balance_ideological_std;
            """,
        )
    end
    push!(statements, "COMMIT;")

    lock(db.lock) do
        _run_sql_script(db, join(statements, "\n"))
    end

    return aggregates
end

function render_summary(db::Database, manifest::ExperimentManifest)
    ensure_database!(db)
    experiment_id = lookup_experiment_id(db, manifest.manifest_hash)
    if experiment_id === nothing
        experiment_id = upsert_experiment!(db, manifest, "inspected")
    end
    upsert_points!(db, experiment_id, expand_points(manifest))
    rows = lock(db.lock) do
        _query_rows(
            db,
            """
            SELECT
                ep.config,
                ep.d_value,
                ep.fd_value,
                ep.num_issues,
                COALESCE(ar.completed_runs, 0),
                COALESCE(ar.r_w_mu_mean, 0.0),
                COALESCE(ar.r_mu_c_mean, 0.0),
                COALESCE(ar.r_c_w_mean, 0.0)
            FROM experiment_points ep
            LEFT JOIN aggregate_results ar ON ar.point_id = ep.id
            WHERE ep.experiment_id = $experiment_id
            ORDER BY ep.num_issues, ep.config, ep.d_index, ep.fd_index;
            """,
        )
    end

    io = IOBuffer()
    println(io, "Experiment: $(manifest.name)")
    println(io, "Database: $(manifest.sqlite_path)")
    println(io, "Points: $(length(rows))")
    for row in rows
        println(
            io,
            @sprintf(
                "config=%s d=%s f_d=%s issues=%s completed=%s r_w_mu=%s r_mu_c=%s r_c_w=%s",
                row[1],
                row[2],
                row[3],
                row[4],
                row[5],
                row[6],
                row[7],
                row[8],
            ),
        )
    end
    return String(take!(io))
end
