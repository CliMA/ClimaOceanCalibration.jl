# Decadal calibration of scalings of the CATKE coefficients of ClimaOcean's `QuarterDegree()` configuration, which has
# no Gent-McWilliams closure, with 10 scalings when the coefficients of each regime share one, or with 23. Each member
# runs on one GPU, which must hold the whole configuration.
#
# The steps, each with `julia --project` from the root of the repository:
#
#   examples/quarter_degree_calibration/precompute_targets_decadal.jl
#   examples/quarter_degree_calibration/run_default_member.jl <first run>/iteration_001/member_001
#   examples/quarter_degree_calibration/estimate_redundancy.jl <first run>/iteration_001/member_001
#   examples/quarter_degree_calibration/calibrate_catke_decadal.jl --output-directory <first run> --iterations 1
#   examples/quarter_degree_calibration/estimate_structural_error.jl <first run> 1
#   examples/quarter_degree_calibration/calibrate_catke_decadal.jl --output-directory <second run> \
#       --targets examples/quarter_degree_calibration/calibration_data/decadal_targets_structural.jld2
#
# The second run takes the members of its first iteration from the first run if their `observations.jld2` and
# `checkpoint.txt` are copied to the same place in its directory.

include(joinpath("..", "one_degree_calibration", "decadal_calibration.jl"))

arguments = decadal_arguments(joinpath(@__DIR__, "calibration_data"), (10, 23), "catke_decadal_quarter_degree")
priors = arguments["suite"] == 23 ? catke_priors : grouped_catke_priors

calibrate_decadal(QuarterDegree, priors, slurm_backend(), arguments)
