# Backend of ClimaCalibrate for Derecho that runs the members of an iteration four to a PBS job, each on one GPU of
# the node, and submits a member again when its job ends before the member completes.
#
#   backend = BatchedDerechoBackend(time = 720)
#   ClimaCalibrate.calibrate(backend, ekp, interface, iterations, priors, output_directory)
#
# The jobs take their environment from the process that calls `calibrate`.

using ClimaCalibrate
using ClimaCalibrate.Backend: DerechoBackend, HPCBackend, JobInfo, generate_directives, iscompleted, submit_job
using ClimaCalibrate.Calibration: checkpoint_path, path_to_ensemble_member, path_to_iteration, path_to_model_log,
                                  write_model_started

const gpus_per_node = 4
const cpus_per_gpu = 16
const threads_per_member = 12

"""
    BatchedDerechoBackend(; submissions = 3, poll_interval = 300, directives...)

Backend that runs up to $gpus_per_node members in one PBS job, with the `directives` of `ClimaCalibrate.PBSConfig`.
A member is submitted `submissions` times at most, and the members are polled every `poll_interval` seconds.
"""
struct BatchedDerechoBackend <: HPCBackend
    derecho :: DerechoBackend
    submissions :: Int
    poll_interval :: Int
end

BatchedDerechoBackend(; submissions = 3, poll_interval = 300, directives...) =
    BatchedDerechoBackend(DerechoBackend(; directives = collect(directives)), submissions, poll_interval)

jobs_file(output_dir, iter, member) = joinpath(path_to_ensemble_member(output_dir, iter, member), "pbs_jobs.txt")

"""
    submitted_jobs(output_dir, iter, member)

The identifiers of the jobs submitted for the member, oldest first.
"""
function submitted_jobs(output_dir, iter, member)
    file = jobs_file(output_dir, iter, member)
    return isfile(file) ? readlines(file) : String[]
end

"""
    member_states(backend, output_dir, iter, ensemble_size)

The state of each member: `:completed`, `:running` when a job that runs it is queued or running, or `:idle`.
"""
function member_states(backend, output_dir, iter, ensemble_size)
    ended = Dict{String, Bool}()
    job_ended(id) = get!(() -> iscompleted(JobInfo(backend.derecho, id, "")), ended, id)

    return map(1:ensemble_size) do member
        jobs = submitted_jobs(output_dir, iter, member)
        no_job = isempty(jobs) || job_ended(last(jobs))
        checkpoint = checkpoint_path(output_dir, iter, member)
        status = isfile(checkpoint) ? readline(checkpoint) : ""
        status == "completed" ? :completed : no_job || status == "failed" ? :idle : :running
    end
end

"""
    batch_script(backend, iter, members, output_dir, model_interface_filepath, experiment_dir, exeflags)

The PBS script that runs each of `members` on one of the GPUs of the job and marks the members whose process fails.
"""
function batch_script(backend, iter, members, output_dir, model_interface_filepath, experiment_dir, exeflags)
    config = deepcopy(backend.derecho.hpc_config)
    config.directives[:cpus_per_task] = cpus_per_gpu * length(members)
    config.directives[:gpus_per_task] = length(members)

    launches = map(enumerate(members)) do (index, member)
        checkpoint = checkpoint_path(output_dir, iter, member)
        """
        CUDA_VISIBLE_DEVICES=\${gpus[$(index - 1)]} $(joinpath(Sys.BINDIR, "julia")) --project=$experiment_dir --threads=$threads_per_member $exeflags -e '
            import ClimaCalibrate
            include("$model_interface_filepath")
            interface = ClimaCalibrate._load("$(joinpath(output_dir, "interface.jld2"))")
            ClimaCalibrate.forward_model(interface, $iter, $member)
            ClimaCalibrate.write_model_completed("$output_dir", $iter, $member)' 2>&1 \\
            | cat >> $(path_to_model_log(output_dir, iter, member)) || grep -q completed $checkpoint || echo failed > $checkpoint &
        """
    end

    return """
    #!/bin/bash
    $(generate_directives(config))
    #PBS -N $(basename(output_dir))_iteration$(iter)_member$(first(members))
    #PBS -o $(path_to_iteration(output_dir, iter))/
    #PBS -r n

    # Julia writes its log as it runs to a pipe, and the status of the pipe is that of Julia
    set -o pipefail
    gpus=(\${CUDA_VISIBLE_DEVICES//,/ })
    $(join(launches))
    wait
    """
end

function ClimaCalibrate.Calibration.run_iteration(backend::BatchedDerechoBackend, iter, ensemble_size, output_dir,
                                                  model_interface_filepath, experiment_dir, exeflags)
    while true
        states = member_states(backend, output_dir, iter, ensemble_size)
        idle = findall(==(:idle), states)
        retried = filter(member -> length(submitted_jobs(output_dir, iter, member)) < backend.submissions, idle)

        for members in Iterators.partition(retried, gpus_per_node)
            foreach(member -> write_model_started(output_dir, iter, member), members)
            script = batch_script(backend, iter, members, output_dir, model_interface_filepath, experiment_dir, exeflags)
            job = submit_job(backend.derecho, script)
            foreach(member -> open(io -> println(io, job.id), jobs_file(output_dir, iter, member); append = true), members)
            @info "Iteration $iter: job $(job.id) runs members $members"
        end

        if isempty(retried) && !any(==(:running), states)
            isempty(idle) || @warn "Iteration $iter: members $idle did not complete in $(backend.submissions) submissions"
            return nothing
        end

        sleep(backend.poll_interval)
    end
end
