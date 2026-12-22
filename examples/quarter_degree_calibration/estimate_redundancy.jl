# Redundancy of each field of the targets, saved to `calibration_data/redundancy.jld2`, from the member that
# `run_default_member.jl` ran.
#
#   julia --project examples/quarter_degree_calibration/estimate_redundancy.jl <member directory>

using ClimaOcean: QuarterDegree

include(joinpath("..", "one_degree_calibration", "decadal_noise.jl"))

save_redundancy(QuarterDegree(), joinpath(@__DIR__, "calibration_data"), ARGS[1])
