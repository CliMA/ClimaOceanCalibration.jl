# precompile_workload.jl
#
# PackageCompiler precompile-execution trace for the CATKE+GM ORCA calibration
# forward model. This script is passed to `create_sysimage(...;
# precompile_execution_file = ...)` by build_sysimage.jl. PackageCompiler runs
# it and records every method that gets compiled, baking that native code into
# the sysimage so each cold per-member calibration process starts hot.
#
# It runs `run_member` of forward_model_orca.jl with the default coefficients for ten
# time steps instead of years, so the same GPU-typed method specializations are traced.
#
# Requirements (true on a3mega H100 nodes):
#   - a functional GPU (the workload uses arch = GPU())
#   - the JRA55, ECCO and ORCA bathymetry input data, with the JRA55 forcing located
#     via the FORCING_DIR env var (default matches forward_model_orca.jl)
#
# A failure here is non-fatal to the sysimage build: build_sysimage.jl still
# bakes everything compiled up to the point of failure. We therefore wrap the
# body in try/catch and only log.

include(joinpath(@__DIR__, "forward_model_orca.jl"))

try
    run_member(Dict{String, Float64}();
               directory = mktempdir(; prefix = "sysimage_trace_"),
               forcing_directory = get(ENV, "FORCING_DIR", joinpath(homedir(), "JRA55_data")),
               stop_time = 10 * OneDegree().time_step.initial_Δt)
catch e
    @warn "precompile_workload failed; sysimage will still bake everything compiled so far" exception = (e, catch_backtrace())
end
