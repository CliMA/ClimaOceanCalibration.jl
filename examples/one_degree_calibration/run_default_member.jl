# The member with the default coefficients, whose residual `estimate_redundancy.jl` reads.
#
#   julia --project examples/one_degree_calibration/run_default_member.jl <member directory>

include("forward_model_decadal.jl")

run_decadal_member(Dict{String, Float64}(); directory = ARGS[1])
