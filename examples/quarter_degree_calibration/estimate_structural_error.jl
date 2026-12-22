# Targets with the structural errors that the members of an iteration give, saved to
# `calibration_data/decadal_targets_structural.jld2`, to start a calibration in a new directory with `--targets`.
#
#   julia --project examples/quarter_degree_calibration/estimate_structural_error.jl <output directory> <iteration>

include(joinpath("..", "one_degree_calibration", "decadal_noise.jl"))

save_structural_errors(joinpath(@__DIR__, "calibration_data"), ARGS[1], parse(Int, ARGS[2]))
