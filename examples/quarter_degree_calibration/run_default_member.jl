# The member with the default coefficients, whose residual `estimate_redundancy.jl` reads.
#
#   julia --project examples/quarter_degree_calibration/run_default_member.jl <member directory>

include(joinpath("..", "one_degree_calibration", "forward_model_decadal.jl"))

run_decadal_member(Dict{String, Float64}(); directory = ARGS[1], resolution = QuarterDegree)
