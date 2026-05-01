function _validate_pairwise_inputs(rho::AbstractMatrix, eta::AbstractMatrix)
    size(rho, 1) == size(rho, 2) || error("`rho` must be square.")
    size(eta, 1) == size(eta, 2) || error("`eta` must be square.")
    size(rho) == size(eta) || error("`rho` and `eta` must have matching dimensions.")
    return size(rho, 1)
end

function _group_matrix_from_parties(parties::AbstractVector)
    num_agents = length(parties)
    group = Matrix{Float64}(undef, num_agents, num_agents)
    for i in 1:num_agents
        for j in 1:num_agents
            group[i, j] = parties[i] == parties[j] ? 1.0 : -1.0
        end
    end
    return group
end

function order_parameters_from_pairwise(rho::AbstractMatrix, eta::AbstractMatrix, parties::AbstractVector)
    num_agents = _validate_pairwise_inputs(rho, eta)
    length(parties) == num_agents || error("`parties` length must match pairwise matrix dimensions.")

    group = _group_matrix_from_parties(parties)
    count = num_agents * (num_agents - 1)
    r_w_mu = 0.0
    r_mu_c = 0.0
    r_c_w = 0.0

    for i in 1:num_agents
        for j in 1:num_agents
            if i != j
                r_w_mu += rho[i, j] * eta[i, j]
                r_mu_c += group[i, j] * eta[i, j]
                r_c_w += group[i, j] * rho[i, j]
            end
        end
    end

    return (r_w_mu / count, r_mu_c / count, r_c_w / count)
end

function frustration_from_pairwise(rho::AbstractMatrix, eta::AbstractMatrix)
    num_agents = _validate_pairwise_inputs(rho, eta)
    affective_total = 0.0
    ideological_total = 0.0
    triplet_count = 0

    for i in 1:(num_agents - 2)
        for j in (i + 1):(num_agents - 1)
            for k in (j + 1):num_agents
                affective_total += (
                    eta[i, j] * eta[j, k] * eta[k, i] +
                    eta[i, k] * eta[k, j] * eta[j, i]
                ) / 2
                ideological_total += rho[i, j] * rho[j, k] * rho[i, k]
                triplet_count += 1
            end
        end
    end

    return affective_total / triplet_count, ideological_total / triplet_count
end
