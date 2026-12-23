module Backend

export BatchedDerechoBackend, BatchedSlurmGCPBackend

import Dates
import TOML

using ClimaCalibrate
using ClimaCalibrate.Backend: DerechoBackend, HPCBackend, JobInfo, SlurmBackend, SlurmConfig,
                              generate_directives, generate_env_vars, iscompleted, submit_job
using ClimaCalibrate.Calibration: checkpoint_path, path_to_ensemble_member, path_to_iteration, path_to_model_log,
                                  write_model_started

const threads_per_member = 12

include("batched_slurm_backend.jl")
include("batched_pbs_backend.jl")

end # module Backend
