# ClimaOcean's `QuarterDegree()` configuration, which has no Gent-McWilliams closure, with the CATKE scalings of a
# parameter file of the calibration, distributed over four GPUs:
#
#   mpiexec -n 4 julia --project examples/quarter_degree_calibration/run_quarter_degree_member.jl <parameter file> <directory>

using Oceananigans.DistributedComputations
using TOML

include(joinpath("..", "one_degree_calibration", "forward_model_decadal.jl"))

scalings = Dict(name => parameter["value"] for (name, parameter) in TOML.parsefile(ARGS[1]))

run_decadal_member(scalings; directory = ARGS[2], resolution = QuarterDegree, eddy_closure = nothing,
                   checkpoint_interval = 365days / 12, arch = Distributed(GPU(); partition = Partition(1, 4)))
