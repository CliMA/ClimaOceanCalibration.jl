# Decadal calibration of scalings of the CATKE and Gent-McWilliams coefficients of ClimaOcean's `OneDegree()`
# configuration, with 26 scalings, or with 13 when the CATKE coefficients of each regime share one.
#
#   julia --project examples/one_degree_calibration/calibrate_catke_gm_decadal.jl --suite 26
#
# Run `precompute_targets_decadal.jl`, `run_default_member.jl` and `estimate_redundancy.jl` first.

include("decadal_calibration.jl")

arguments = decadal_arguments(joinpath(@__DIR__, "calibration_data"), (26, 13), "catke_gm_decadal")
priors = [arguments["suite"] == 26 ? catke_priors : grouped_catke_priors; gm_priors]
backend = ClimaCalibrate.get_backend() == ClimaCalibrate.DerechoBackend ? BatchedDerechoBackend(time = 12 * 60) : slurm_backend()

calibrate_decadal(OneDegree, priors, backend, arguments)
