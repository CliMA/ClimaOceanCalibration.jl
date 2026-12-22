# Targets of the decadal calibration, saved to `calibration_data/decadal_targets.jld2`.
#
#   julia --project examples/quarter_degree_calibration/precompute_targets_decadal.jl

using ClimaOcean: QuarterDegree

include(joinpath("..", "one_degree_calibration", "decadal_targets.jl"))

save_decadal_targets(QuarterDegree(), joinpath(@__DIR__, "calibration_data"))
