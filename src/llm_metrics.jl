using DBInterface
using SQLite

struct LLMFinalState
    agent_ids::Vector{Int}
    parties::Vector{String}
    stances::Matrix{Float64}
    trust::Matrix{Float64}
end

function _quote_sql(value::AbstractString)
    return "'" * replace(String(value), "'" => "''") * "'"
end

function _rows(query_result)
    return [NamedTuple(row) for row in query_result]
end

function _llm_run_exists(db, run_id::Integer)
    rows = _rows(DBInterface.execute(db, "SELECT id FROM llm_runs WHERE id = $(run_id)"))
    return !isempty(rows)
end

function load_llm_final_state(db_path::AbstractString, run_id::Integer)
    db = SQLite.DB(String(db_path))
    try
        _llm_run_exists(db, run_id) || error("unknown LLM run_id $(run_id)")

        agent_rows = _rows(DBInterface.execute(
            db,
            """
            SELECT agent_id, group_label
            FROM llm_agents
            WHERE run_id = $(run_id)
            ORDER BY agent_id
            """,
        ))
        isempty(agent_rows) && error("run_id $(run_id) has no llm_agents rows")

        agent_ids = [Int(row.agent_id) for row in agent_rows]
        parties = [String(row.group_label) for row in agent_rows]
        agent_index = Dict(agent_id => idx for (idx, agent_id) in enumerate(agent_ids))

        issue_rows = _rows(DBInterface.execute(
            db,
            """
            SELECT DISTINCT issue_id
            FROM llm_issue_stances_final
            WHERE run_id = $(run_id)
            ORDER BY issue_id
            """,
        ))
        isempty(issue_rows) && error("run_id $(run_id) has no final issue stance rows")
        issue_ids = [String(row.issue_id) for row in issue_rows]
        issue_index = Dict(issue_id => idx for (idx, issue_id) in enumerate(issue_ids))

        stances = fill(NaN, length(agent_ids), length(issue_ids))
        stance_rows = _rows(DBInterface.execute(
            db,
            """
            SELECT agent_id, issue_id, stance_value
            FROM llm_issue_stances_final
            WHERE run_id = $(run_id)
            """,
        ))
        for row in stance_rows
            agent_id = Int(row.agent_id)
            issue_id = String(row.issue_id)
            if haskey(agent_index, agent_id) && haskey(issue_index, issue_id)
                stances[agent_index[agent_id], issue_index[issue_id]] = Float64(row.stance_value)
            end
        end
        any(isnan, stances) && error("run_id $(run_id) has incomplete final issue stance rows")

        trust = Matrix{Float64}(I, length(agent_ids), length(agent_ids))
        seen_trust = falses(length(agent_ids), length(agent_ids))
        trust_rows = _rows(DBInterface.execute(
            db,
            """
            SELECT receptor_id, emitter_id, trust_value
            FROM llm_trust_final
            WHERE run_id = $(run_id)
            """,
        ))
        for row in trust_rows
            receptor_id = Int(row.receptor_id)
            emitter_id = Int(row.emitter_id)
            if haskey(agent_index, receptor_id) && haskey(agent_index, emitter_id)
                i = agent_index[receptor_id]
                j = agent_index[emitter_id]
                trust[i, j] = Float64(row.trust_value)
                seen_trust[i, j] = true
            end
        end
        for i in axes(seen_trust, 1), j in axes(seen_trust, 2)
            if i != j && !seen_trust[i, j]
                error("run_id $(run_id) has incomplete final trust rows")
            end
        end

        return LLMFinalState(agent_ids, parties, stances, trust)
    finally
        SQLite.close(db)
    end
end

function pairwise_rho_from_stances(stances::AbstractMatrix)
    num_agents = size(stances, 1)
    rho = Matrix{Float64}(I, num_agents, num_agents)
    for i in 1:num_agents
        for j in 1:num_agents
            if i != j
                norm_i = norm(view(stances, i, :))
                norm_j = norm(view(stances, j, :))
                rho[i, j] = (norm_i == 0.0 || norm_j == 0.0) ? 0.0 : dot(view(stances, i, :), view(stances, j, :)) / (norm_i * norm_j)
            end
        end
    end
    return rho
end

function llm_metrics_from_state(state::LLMFinalState; include_frustration::Bool = true)
    rho = pairwise_rho_from_stances(state.stances)
    eta = Matrix{Float64}(state.trust)
    order = order_parameters_from_pairwise(rho, eta, state.parties)
    frustration_metrics = include_frustration ? frustration_from_pairwise(rho, eta) : nothing
    return (
        r_w_mu=order[1],
        r_mu_c=order[2],
        r_c_w=order[3],
        balance_affective=frustration_metrics === nothing ? nothing : frustration_metrics[1],
        balance_ideological=frustration_metrics === nothing ? nothing : frustration_metrics[2],
        rho=rho,
        eta=eta,
        parties=state.parties,
    )
end

function compute_llm_metrics(db_path::AbstractString, run_id::Integer; include_frustration::Bool = true)
    return llm_metrics_from_state(load_llm_final_state(db_path, run_id); include_frustration=include_frustration)
end

function _json_number(value::Real)
    isfinite(Float64(value)) || error("cannot serialize non-finite number")
    return @sprintf("%.17g", Float64(value))
end

function _json_value(value::Nothing)
    return "null"
end

function _json_value(value::AbstractString)
    escaped = replace(String(value), "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n", "\r" => "\\r", "\t" => "\\t")
    return "\"" * escaped * "\""
end

function _json_value(value::Real)
    return _json_number(value)
end

function _json_value(values::AbstractVector)
    return "[" * join((_json_value(value) for value in values), ",") * "]"
end

function _json_value(matrix::AbstractMatrix)
    rows = ["[" * join((_json_value(matrix[i, j]) for j in axes(matrix, 2)), ",") * "]" for i in axes(matrix, 1)]
    return "[" * join(rows, ",") * "]"
end

function llm_metrics_json(metrics; run_id::Union{Nothing, Integer} = nothing)
    fields = Pair{String, String}[
        "metric_status" => _json_value("completed"),
        "computed_by" => _json_value("julia:NeuralDiscrimination.llm_metrics"),
        "r_w_mu" => _json_value(metrics.r_w_mu),
        "r_mu_c" => _json_value(metrics.r_mu_c),
        "r_c_w" => _json_value(metrics.r_c_w),
        "balance_affective" => _json_value(metrics.balance_affective),
        "balance_ideological" => _json_value(metrics.balance_ideological),
        "rho" => _json_value(metrics.rho),
        "eta" => _json_value(metrics.eta),
        "parties" => _json_value(metrics.parties),
    ]
    if run_id !== nothing
        pushfirst!(fields, "run_id" => _json_value(run_id))
    end
    return "{" * join(("\"" * key * "\":" * value for (key, value) in fields), ",") * "}"
end

function write_llm_metrics!(db_path::AbstractString, run_id::Integer, metrics)
    db = SQLite.DB(String(db_path))
    try
        computed_at = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SS.sss") * "Z"
        balance_affective = metrics.balance_affective === nothing ? "NULL" : _json_number(metrics.balance_affective)
        balance_ideological = metrics.balance_ideological === nothing ? "NULL" : _json_number(metrics.balance_ideological)
        DBInterface.execute(
            db,
            """
            INSERT INTO llm_run_metrics (
                run_id, metric_status, r_w_mu, r_mu_c, r_c_w,
                balance_affective, balance_ideological, rho_json, eta_json,
                parties_json, computed_by, computed_at
            ) VALUES (
                $(run_id), 'completed', $(_json_number(metrics.r_w_mu)),
                $(_json_number(metrics.r_mu_c)), $(_json_number(metrics.r_c_w)),
                $(balance_affective), $(balance_ideological),
                $(_quote_sql(_json_value(metrics.rho))),
                $(_quote_sql(_json_value(metrics.eta))),
                $(_quote_sql(_json_value(metrics.parties))),
                'julia:NeuralDiscrimination.llm_metrics',
                $(_quote_sql(computed_at))
            )
            ON CONFLICT(run_id) DO UPDATE SET
                metric_status = excluded.metric_status,
                r_w_mu = excluded.r_w_mu,
                r_mu_c = excluded.r_mu_c,
                r_c_w = excluded.r_c_w,
                balance_affective = excluded.balance_affective,
                balance_ideological = excluded.balance_ideological,
                rho_json = excluded.rho_json,
                eta_json = excluded.eta_json,
                parties_json = excluded.parties_json,
                computed_by = excluded.computed_by,
                computed_at = excluded.computed_at;
            """,
        )
    finally
        SQLite.close(db)
    end
    return metrics
end
