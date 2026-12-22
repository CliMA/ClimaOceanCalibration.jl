# Targets of the decadal calibration, saved to `calibration_data/decadal_targets.jld2`.
#
#   julia --project examples/one_degree_calibration/precompute_targets_decadal.jl

include("decadal_targets.jl")

save_decadal_targets(OneDegree(), joinpath(@__DIR__, "calibration_data"))
