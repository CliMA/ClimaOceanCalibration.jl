# Noise of the targets of a decadal calibration: the redundancy of each field, from the residual of the member with the
# default coefficients, and its structural error, from the members of an iteration.

using ClimaCalibrate
using LinearAlgebra

include("data_processing_decadal.jl")

"""
    neighbor_correlation(z, dimension)

Correlation between the finite neighbors of `z` along `dimension`.
"""
function neighbor_correlation(z, dimension)
    N = size(z, dimension)
    near, far = selectdim(z, dimension, 1:N - 1), selectdim(z, dimension, 2:N)
    pairs = @. isfinite(near) & isfinite(far)
    return cor(near[pairs], far[pairs])
end

independent_fraction(ρ) = ρ > 0 ? min(1, -log(ρ)) : 1

"""
    save_redundancy(configuration, data_directory, member_directory)

Save the redundancy of each field of the targets in `data_directory`, the factor that inflates its noise, to
`redundancy.jld2`. The residual of the member of `configuration` in `member_directory`, in units of its standard
deviation, has a correlation `ρ` between neighbors along each axis of the field, which leaves the fraction
`min(1, -log(ρ))` of the values along it independent. The independent values of all fields are shared equally among
them, so that every field weighs the same in the misfit.
"""
function save_redundancy(configuration, data_directory, member_directory)
    targets = load(joinpath(data_directory, "decadal_targets.jld2"), "targets")
    G = member_observations(member_directory, targets; configuration)

    estimates = map(targets, field_ranges(targets)) do field, range
        z = fill(NaN, size(field.mask))
        z[field.mask] = @. (field.y - G[range]) / sqrt(field.observation_error^2 + field.structural_error^2)
        ρ = [neighbor_correlation(z, dimension) for dimension in 1:ndims(z) if size(z, dimension) > 1]
        (; ρ, misfit = mean(abs2, z[field.mask]), independent_values = length(field.y) * prod(independent_fraction, ρ))
    end

    for (name, field) in pairs(estimates)
        @info "$name" correlations = field.ρ field.independent_values field.misfit
    end

    independent_values = map(field -> field.independent_values, estimates)
    redundancy = map(field -> length(field.y) / mean(independent_values), targets)
    @info "Every field carries $(mean(independent_values)) independent values" redundancy

    jldsave(joinpath(data_directory, "redundancy.jld2"); redundancy, independent_values)

    return nothing
end

"""
    save_structural_errors(data_directory, output_directory, iteration)

Save the targets in `data_directory` with the structural errors that the members of `iteration` of the calibration in
`output_directory` give to `decadal_targets_structural.jld2`. The structural error of a field is the part of the
residual of the central member that no linear combination of the responses of the paired members removes, with the
values weighted as in the misfit, less the observation variance, and at least the structural error it has.
"""
function save_structural_errors(data_directory, output_directory, iteration)
    targets = load(joinpath(data_directory, "decadal_targets.jld2"), "targets")
    redundancy = load(joinpath(data_directory, "redundancy.jld2"), "redundancy")
    y = reduce(vcat, [field.y for field in targets])

    iteration_directory = ClimaCalibrate.path_to_iteration(output_directory, iteration)
    ensemble_size = count(startswith("member_"), readdir(iteration_directory))
    p = (ensemble_size - 1) ÷ 2

    function member_vector(member)
        path = joinpath(ClimaCalibrate.path_to_ensemble_member(output_directory, iteration, member), "observations.jld2")
        return isfile(path) ? load(path, "G") : fill(NaN, length(y))
    end

    G = stack(member_vector(m) for m in 1:ensemble_size)
    differences = G[:, 2:p + 1] .- G[:, p + 2:2p + 1]
    differences = differences[:, vec(all(isfinite, differences; dims = 1))]
    residual = y .- G[:, 1]

    weights = value_weights(targets)
    weight = sqrt.(reduce(vcat, [weights[name] ./ (redundancy[name] .* (field.observation_error .^ 2 .+ field.structural_error^2))
                                 for (name, field) in pairs(targets)]))
    response = Matrix(qr(weight .* differences).Q)
    unexplained = (weight .* residual .- response * (response' * (weight .* residual))) ./ weight

    structural = map(targets, field_ranges(targets)) do field, range
        estimate = sqrt(max(0, mean(abs2, unexplained[range]) - mean(abs2, field.observation_error)))
        merge(field, (; structural_error = max(field.structural_error, estimate)))
    end

    for name in keys(targets)
        @info "$name" previous = targets[name].structural_error estimated = structural[name].structural_error
    end

    jldsave(joinpath(data_directory, "decadal_targets_structural.jld2"); targets = structural)

    return nothing
end
