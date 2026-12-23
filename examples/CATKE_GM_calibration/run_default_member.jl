# The member with the default coefficients, whose residual `estimate_redundancy.jl` reads.
#
#   julia --project examples/CATKE_GM_calibration/run_default_member.jl <member directory>

include("forward_model_orca.jl")

run_member(Dict{String, Float64}(); directory = ARGS[1])
