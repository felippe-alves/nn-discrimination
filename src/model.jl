mutable struct Agent
    w::Vector{Float64}
    C::Matrix{Float64}
    m::Vector{Float64}
    V::Vector{Float64}
    party::String
    discriminator::Bool
end

mutable struct Model
    rng::MersenneTwister
    num_inputs::Int
    num_agents::Int
    num_agents_A::Int
    num_issues::Int
    intensity_discrimination::Float64
    c0::Float64
    v0::Float64
    m0::Float64
    num_steps::Int
    config::Int
    discriminators_B::Int
    agents::Vector{Agent}
    issues::Vector{Vector{Float64}}
    bias::Matrix{Float64}
    interaction_pairs::Vector{NTuple{2, Int}}
    scratch_cx::Vector{Float64}
end

function normalize_vector(x::AbstractVector{<:Real})
    local_norm = sqrt(sum(abs2, x))
    return collect(Float64.(x)) ./ local_norm
end

phi(x::Real) = 0.5 * (1 + _erf(Float64(x) / sqrt(2.0)))
gaussian_pdf(x::Real) = inv(sqrt(2pi)) * exp(-Float64(x)^2 / 2)
modulation_z(x::Real, y::Real) = phi(x) + phi(y) - 2 * phi(x) * phi(y)

function modulation_f(x::Real, y::Real)
    f = (1 - 2 * phi(y)) * gaussian_pdf(x) / modulation_z(x, y)
    ff = -f * (f + x)
    return f, ff
end

cos_theta(u::AbstractVector{<:Real}, v::AbstractVector{<:Real}) = dot(u, v) / (norm(u) * norm(v))
h_m(agent::Agent, i::Int) = agent.m[i] / sqrt(1 + agent.V[i])

function _randn_vector(rng::AbstractRNG, count::Int)
    return randn(rng, count)
end

function _randn_matrix(rng::AbstractRNG, rows::Int, cols::Int)
    return randn(rng, rows, cols)
end

function _party_for_index(index::Int, num_agents_A::Int)
    return index <= num_agents_A ? "A" : "B"
end

function _discriminator_for_index(index::Int, num_discriminators::Int, num_agents_A::Int, discriminators_B::Int)
    return index <= num_discriminators || (index > num_agents_A && index <= discriminators_B)
end

function _build_interaction_pairs(num_agents::Int)
    pairs = NTuple{2, Int}[]
    sizehint!(pairs, num_agents * (num_agents - 1))
    for receptor in 1:num_agents
        for emitter in 1:num_agents
            receptor == emitter && continue
            push!(pairs, (receptor, emitter))
        end
    end
    return pairs
end

function _build_agent(
    rng::AbstractRNG,
    num_inputs::Int,
    num_agents::Int,
    c0::Float64,
    v0::Float64,
    party::String,
    discriminator::Bool,
    m0::Float64,
)
    w = _randn_vector(rng, num_inputs)
    w = sqrt(1 + c0) .* w ./ norm(w)
    C = c0 .* Matrix{Float64}(I, num_inputs, num_inputs)
    m = randn(rng, num_agents) .* sqrt(1 + v0) .+ m0
    V = fill(v0, num_agents)
    return Agent(w, C, m, V, party, discriminator)
end

function compute_bias_matrix(agents::Vector{Agent}, config::Int, intensity_discrimination::Float64)
    num_agents = length(agents)
    bias = zeros(Float64, num_agents, num_agents)

    for i in 1:num_agents
        receptor = agents[i]
        d = receptor.discriminator * intensity_discrimination
        for j in 1:num_agents
            emitter = agents[j]
            if config == 1
                if receptor.party == "A" && emitter.party == "A"
                    bias[i, j] = -d
                end
            elseif config == 2
                if receptor.party == "A" && emitter.party == "A"
                    bias[i, j] = -d
                elseif receptor.party == "A" && emitter.party == "B"
                    bias[i, j] = d
                end
            elseif config == 3
                if receptor.party == "A" && emitter.party == "A"
                    bias[i, j] = -d
                elseif receptor.party == "A" && emitter.party == "B"
                    bias[i, j] = d
                elseif receptor.party == "B" && emitter.party == "A"
                    bias[i, j] = d
                end
            elseif config == 4
                if receptor.party == "A" && emitter.party == "A"
                    bias[i, j] = -d
                elseif receptor.party == "A" && emitter.party == "B"
                    bias[i, j] = d
                elseif receptor.party == "B" && emitter.party == "B"
                    bias[i, j] = -d
                end
            elseif config == 5
                if receptor.party == "A" && emitter.party == "A"
                    bias[i, j] = -d
                elseif receptor.party == "A" && emitter.party == "B"
                    bias[i, j] = d
                elseif receptor.party == "B" && emitter.party == "A"
                    bias[i, j] = d
                elseif receptor.party == "B" && emitter.party == "B"
                    bias[i, j] = -d
                end
            else
                error("Unsupported config `$config`.")
            end
        end
    end

    return bias
end

function Model(
    num_inputs::Int,
    num_agents::Int,
    num_agents_A::Int,
    num_discriminators::Int,
    num_issues::Int,
    intensity_discrimination::Float64,
    c0::Float64,
    v0::Float64,
    m0::Float64,
    num_steps::Int,
    config::Int,
    seed::Int,
)
    rng = MersenneTwister(seed)
    discriminators_B = num_discriminators + (num_agents ÷ 2)
    agents = Agent[]
    for index in 1:num_agents
        push!(
            agents,
            _build_agent(
                rng,
                num_inputs,
                num_agents,
                c0,
                v0,
                _party_for_index(index, num_agents_A),
                _discriminator_for_index(index, num_discriminators, num_agents_A, discriminators_B),
                m0,
            ),
        )
    end

    issues = [normalize_vector(_randn_vector(rng, num_inputs)) for _ in 1:num_issues]
    bias = compute_bias_matrix(agents, config, intensity_discrimination)

    return Model(
        rng,
        num_inputs,
        num_agents,
        num_agents_A,
        num_issues,
        intensity_discrimination,
        c0,
        v0,
        m0,
        num_steps,
        config,
        discriminators_B,
        agents,
        issues,
        bias,
        _build_interaction_pairs(num_agents),
        zeros(Float64, num_inputs),
    )
end

function build_model_from_snapshot(
    weights::Matrix{Float64},
    covariances::Vector{Matrix{Float64}},
    mistrust_means::Matrix{Float64},
    mistrust_variances::Matrix{Float64},
    parties::Vector{String},
    discriminators::Vector{Bool},
    issues::Vector{Vector{Float64}},
    intensity_discrimination::Float64,
    num_steps::Int,
    config::Int;
    seed::Int = 0,
)
    num_agents, num_inputs = size(weights)
    num_agents_A = count(==("A"), parties)
    agents = Agent[]
    for index in 1:num_agents
        push!(
            agents,
            Agent(
                copy(vec(weights[index, :])),
                copy(covariances[index]),
                copy(vec(mistrust_means[index, :])),
                copy(vec(mistrust_variances[index, :])),
                parties[index],
                discriminators[index],
            ),
        )
    end
    bias = compute_bias_matrix(agents, config, intensity_discrimination)
    return Model(
        MersenneTwister(seed),
        num_inputs,
        num_agents,
        num_agents_A,
        length(issues),
        intensity_discrimination,
        0.0,
        0.0,
        0.0,
        num_steps,
        config,
        count(discriminators) + (num_agents ÷ 2),
        agents,
        [normalize_vector(issue) for issue in issues],
        bias,
        _build_interaction_pairs(num_agents),
        zeros(Float64, num_inputs),
    )
end

function ideological_matrix(model::Model)
    rho = zeros(Float64, model.num_agents, model.num_agents)
    for i in 1:model.num_agents
        for j in 1:model.num_agents
            rho[i, j] = cos_theta(model.agents[j].w, model.agents[i].w)
        end
    end
    return rho
end

function affective_matrix(model::Model)
    distrust = zeros(Float64, model.num_agents, model.num_agents)
    for i in 1:model.num_agents
        agent = model.agents[i]
        for j in 1:model.num_agents
            distrust[i, j] = phi(h_m(agent, j))
        end
    end
    eta = 1 .- 2 .* distrust
    for i in 1:model.num_agents
        eta[i, i] = 1.0
    end
    return eta
end

function group_matrix(model::Model)
    return _group_matrix_from_parties([agent.party for agent in model.agents])
end

function _pairwise_matrices(model::Model)
    num_agents = model.num_agents
    rho = Matrix{Float64}(undef, num_agents, num_agents)
    eta = Matrix{Float64}(undef, num_agents, num_agents)
    weight_norms = Vector{Float64}(undef, num_agents)

    for index in 1:num_agents
        weight_norms[index] = norm(model.agents[index].w)
    end

    for receptor_index in 1:num_agents
        receptor = model.agents[receptor_index]
        rho[receptor_index, receptor_index] = 1.0
        eta[receptor_index, receptor_index] = 1.0

        for emitter_index in 1:num_agents
            receptor_index == emitter_index && continue
            eta[receptor_index, emitter_index] = 1.0 - 2.0 * phi(h_m(receptor, emitter_index))
        end

        for emitter_index in (receptor_index + 1):num_agents
            emitter = model.agents[emitter_index]
            rho_value = dot(receptor.w, emitter.w) / (weight_norms[receptor_index] * weight_norms[emitter_index])
            rho[receptor_index, emitter_index] = rho_value
            rho[emitter_index, receptor_index] = rho_value
        end
    end

    return rho, eta
end

function measure_model(model::Model; include_frustration::Bool = false)
    rho, eta = _pairwise_matrices(model)
    parties = [agent.party for agent in model.agents]
    metrics = order_parameters_from_pairwise(rho, eta, parties)
    frustration_metrics = include_frustration ? frustration_from_pairwise(rho, eta) : nothing
    return metrics, frustration_metrics
end

function order_parameters(model::Model)
    rho, eta = _pairwise_matrices(model)
    parties = [agent.party for agent in model.agents]
    return order_parameters_from_pairwise(rho, eta, parties)
end

function frustration(model::Model)
    rho, eta = _pairwise_matrices(model)
    return frustration_from_pairwise(rho, eta)
end

function replay_interaction!(model::Model, ith::Int, jth::Int, issue_index::Int)
    receptor = model.agents[ith]
    emitter = model.agents[jth]
    issue = model.issues[issue_index]
    emitter_opinion = sign(dot(emitter.w, issue))

    Cx = model.scratch_cx
    mul!(Cx, receptor.C, issue)

    gamma_C = sqrt(1 + dot(issue, Cx))
    h_w = emitter_opinion * dot(receptor.w, issue) / gamma_C - model.bias[ith, jth] / gamma_C

    gamma_V = sqrt(1 + receptor.V[jth])
    hm_value = receptor.m[jth] / gamma_V

    f_w, f_C = modulation_f(h_w, hm_value)
    f_m, f_V = modulation_f(hm_value, h_w)

    delta_w_scale = f_w * emitter_opinion / gamma_C
    delta_C_scale = f_C / (gamma_C^2)
    delta_m = f_m * receptor.V[jth] / gamma_V
    delta_V = f_V * (receptor.V[jth] / gamma_V)^2

    @inbounds for index in eachindex(receptor.w)
        receptor.w[index] += delta_w_scale * Cx[index]
    end
    @inbounds for column in eachindex(issue)
        cx_column = Cx[column]
        for row in eachindex(Cx)
            receptor.C[row, column] += delta_C_scale * Cx[row] * cx_column
        end
    end
    receptor.m[jth] += delta_m
    receptor.V[jth] += delta_V

    return nothing
end

function interact!(model::Model, ith::Int, jth::Int)
    issue_index = rand(model.rng, 1:length(model.issues))
    replay_interaction!(model, ith, jth, issue_index)
    return issue_index
end

function step!(model::Model)
    shuffle!(model.rng, model.interaction_pairs)

    for (ith, jth) in model.interaction_pairs
        interact!(model, ith, jth)
    end

    return nothing
end

function run_model!(model::Model)
    for _ in 1:model.num_steps
        step!(model)
    end
    return model
end
const LIBM_LIBRARY = Sys.isapple() ? "libSystem.B.dylib" : "libm.so.6"

_erf(x::Float64) = ccall((:erf, LIBM_LIBRARY), Cdouble, (Cdouble,), x)
