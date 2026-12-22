# Redundancy of each field of the targets, saved to `calibration_data/redundancy.jld2`, from the member that
# `run_default_member.jl` ran.
#
#   julia --project examples/one_degree_calibration/estimate_redundancy.jl <member directory>

include("decadal_noise.jl")

save_redundancy(OneDegree(), joinpath(@__DIR__, "calibration_data"), ARGS[1])
