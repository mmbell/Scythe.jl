# Run driver: execution-environment helpers (worker setup, provenance, git state) and the
# pure segment arithmetic, and the segmented run orchestrator built on them
# (`run_simulation`, `segment_main`, `parse_launcher_args`).
#
# The worker helpers moved here from benchmarks/common/harness.jl, which keeps thin
# forwarders under the old names so every benchmark and test/test_benchmark_smoke.jl works
# unchanged.

using SlurmClusterManager: SlurmManager
import ArgParse
using Dates

export ExecutionEnv, setup_workers!, checkpoint_path
export run_simulation, segment_main, parse_launcher_args

"The name of a run's resolved config file (the run root and each `seg_NN/`), and of the case file a launcher reads by default."
const RUN_CONFIG_NAME = "scythe_config.toml"

"""
    run_config_file(dir) -> String

The resolved config file of a run root (or a `seg_NN/` directory): `dir/scythe_config.toml`,
or the `dir/config.toml` of a tree written before the file was renamed. For READERS
(post-processing); the driver itself writes and resumes only `scythe_config.toml`. Returns
the `scythe_config.toml` path when neither file exists.
"""
function run_config_file(dir::AbstractString)
    p = joinpath(dir, RUN_CONFIG_NAME)
    legacy = joinpath(dir, "config.toml")
    return (!isfile(p) && isfile(legacy)) ? legacy : p
end

"""
    ExecutionEnv(; workers_per_patch = [1], worker_threads = 0, blas_threads = 1, slurm = false)

How a run is executed, as opposed to what it computes: it comes from the launcher's command
line, is recorded in `segments.csv` for provenance, and is never written to
`scythe_config.toml` (a run's physics must not depend on it).

# Fields
- `workers_per_patch::Vector{Int}` — distributed worker group size per patch (one entry for
  a single-patch run); [`setup_workers!`](@ref) adds `sum(workers_per_patch)` workers.
- `workers_total::Int` — `N` of `--workers-per-patch auto:N`, else 0. With it
  `workers_per_patch` is empty until [`resolve_worker_layout`](@ref) splits the `N` over the
  patches of the config's grid (the driver does, before any worker is started).
- `worker_threads::Int` — Julia threads per worker; `0` splits the machine,
  `Sys.CPU_THREADS ÷ nworkers` (see [`add_workers`](@ref)).
- `blas_threads::Int` — OpenBLAS threads per process; `0` leaves the OpenBLAS default.
- `slurm::Bool` — add the workers through `SlurmClusterManager.SlurmManager` (one per SLURM
  task in the allocation, so `SLURM_NTASKS` must equal `sum(workers_per_patch)`) instead of
  local `addprocs`.
- `master_threads::Int` — Julia threads of the TIME-LOOP process: `integrate_model` runs the
  time loop on the FIRST WORKER (`workers()[1]`), and that is where the patch-level FV water
  step runs (`numerics.water_transport` ≠ `spline`, split by grid column over these
  threads). The first worker is launched with `max(worker_threads, master_threads)` threads
  (`add_workers(...; timeloop_threads)`); its own tile's column loop uses them too. `0` = the
  launcher's own thread count (`julia -t N run.jl`, passed to the segment child as
  `--threads=N`). Not applied under `--slurm` (every SLURM worker takes `worker_threads`).
- `spectral_transport::Symbol` — how a patch group's tile workers exchange the patch spectral
  state each step ([`SPECTRAL_TRANSPORTS`](@ref)): `:auto` (default) resolves per patch group to
  `:shared` when every worker of the group is on its loop master's host and `:remote`
  otherwise ([`check_patch_group_hosts`](@ref)); `:shared` is the one-host `SharedArray` (refused
  when a group spans hosts); `:remote` moves the state by remote calls (the lean transport: the
  loop master solves the patch once and sends each worker its tile's window; it falls back to
  the reference transport where the lean one does not apply); `:remote_reference` forces the
  reference transport (the merged B-array to every worker, each solving it), a diagnostic.
  Every transport is bitwise the same model.
"""
Base.@kwdef struct ExecutionEnv
    workers_per_patch::Vector{Int} = [1]
    worker_threads::Int = 0
    blas_threads::Int = 1
    slurm::Bool = false
    master_threads::Int = 0
    spectral_transport::Symbol = :auto
    workers_total::Int = 0
end

# `exec` with another worker list, everything else kept
with_workers(exec::ExecutionEnv, wpp::Vector{Int}) =
    ExecutionEnv(; (f => getfield(exec, f) for f in fieldnames(ExecutionEnv))...,
                 workers_per_patch = wpp)

"""
The `ExecutionEnv.spectral_transport` values (`--spectral-transport`): `:auto`, `:shared`,
`:remote`, `:remote_reference`.
"""
const SPECTRAL_TRANSPORTS = (:auto, :shared, :remote, :remote_reference)

function _check_spectral_transport_value(mode::Symbol)
    mode in SPECTRAL_TRANSPORTS || throw(ArgumentError(
        "spectral_transport = :$(mode) is not one of " *
        join((":" * string(m) for m in SPECTRAL_TRANSPORTS), ", ")))
    return mode
end

"""
    _pin_blas_and_load(pids, blas_threads)

Pin OpenBLAS to `blas_threads` on the master and on `pids` (skipped when `blas_threads <= 0`),
then load Springsteel and Scythe on the new workers. Quoted expressions through
`remotecall_eval` rather than `@everywhere using ...`: a `using` inside a macro call in a
function body is rejected as a non-toplevel expression.
"""
function _pin_blas_and_load(pids, blas_threads::Int)
    if blas_threads > 0
        LinearAlgebra.BLAS.set_num_threads(blas_threads)
        Distributed.remotecall_eval(Main, pids, :(using LinearAlgebra))
        Distributed.remotecall_eval(Main, pids,
                                    :(LinearAlgebra.BLAS.set_num_threads($blas_threads)))
    end
    Distributed.remotecall_eval(Main, pids, :(using Springsteel, Scythe))
    return pids
end

"""
    worker_exeflags(; worker_threads::Int = 0) -> Vector{String}

The command-line flags for a worker process, ONE ELEMENT PER ARGUMENT. A `Cmd` interpolates
a `String` as a single argument however many flags it spells, so flags joined into one
String reach the worker as one unusable argument (SLURM job 8341: every worker was started
with the project path "…/Project.toml --threads=20"). `worker_threads > 0` gives
`["--threads=N"]`; `0` gives no flags and leaves the thread count to the environment.
"""
function worker_exeflags(; worker_threads::Int = 0)
    worker_threads >= 0 || throw(ArgumentError(
        "worker_exeflags: worker_threads must be >= 0, got $worker_threads"))
    return worker_threads > 0 ? ["--threads=$(worker_threads)"] : String[]
end

"""
    add_workers(count::Int; worker_threads::Int = 0, blas_threads::Int = 1) -> Vector{Int}

Add `count` local worker processes, dividing the machine's threads *among* them rather than
giving each one the whole box, pin each worker's OpenBLAS, and load Springsteel and Scythe
on them. Returns the new worker pids.

`--threads=auto` hands every worker `Sys.CPU_THREADS` threads, so 2 workers on a 12-core
machine spawn 24 compute threads for 12 cores. They then all allocate into a shared GC from
inside the `Threads.@threads` column loop, which shows up as heavy GC time and millions of
lock conflicts — and is a suspected contributor to the intermittent worker death in long
moist_compressible runs. `worker_threads > 0` overrides the split
(`Sys.CPU_THREADS ÷ count`, at least 1); the reproducibility ladder needs 1 worker ×
1 thread, which the split alone cannot express.

OpenBLAS defaults to `Sys.CPU_THREADS` threads per process on top of the Julia threads:
2 workers × 6 Julia threads × 12 BLAS threads = 144 runnable threads on 12 cores. The
periodic-BC spline fit on the RiRk grid solves through LAPACK `potrs` (Springsteel
`DenseSplineFactor`), so BLAS IS on the fit path, and a threaded BLAS partitioning is the one
timing-dependent reduction order a fixed-thread-count run could still carry. `blas_threads`
(default 1) pins the master and every worker; `blas_threads = 0` leaves OpenBLAS at its
default for before/after checks.
"""
function add_workers(count::Int; worker_threads::Int = 0, blas_threads::Int = 1,
                     timeloop_threads::Int = Threads.nthreads())
    count >= 1 || throw(ArgumentError("add_workers: count must be >= 1, got $count"))
    worker_threads >= 0 || throw(ArgumentError(
        "add_workers: worker_threads must be >= 0 (0 = CPU_THREADS ÷ workers)"))
    timeloop_threads >= 0 || throw(ArgumentError(
        "add_workers: timeloop_threads must be >= 0"))
    plan = worker_thread_plan(count, worker_threads, timeloop_threads)
    nthreads = plan[end]
    # THE TIME-LOOP WORKER. `integrate_model` runs `run_model`/`model_loop` on `workers()[1]`,
    # not on the master, so the patch-level steps the time loop runs itself (the FV water
    # transport) use THAT process's threads. It is the first worker added (the lowest pid)
    # and gets `first_threads = max(nthreads, timeloop_threads)`: the launcher's own `-t N`
    # by default, so `julia -t 8 ... --worker-threads 3` gives the time-loop worker 8 threads
    # and the others 3. A one-thread launcher leaves every worker at `nthreads`, as before.
    first_threads = plan[1]
    println("Adding $(count) worker(s) with $(nthreads) thread(s) each" *
            (first_threads > nthreads ? " (the time-loop worker $(first_threads))" : "") *
            " ($(Sys.CPU_THREADS) CPU threads available); BLAS threads per worker: " *
            (blas_threads > 0 ? string(blas_threads) : "OpenBLAS default"))
    if first_threads > nthreads
        pids = addprocs(1, exeflags = worker_exeflags(worker_threads = first_threads))
        count > 1 && append!(pids, addprocs(count - 1, exeflags = worker_exeflags(worker_threads = nthreads)))
    else
        pids = addprocs(count, exeflags = worker_exeflags(worker_threads = nthreads))
    end
    return _pin_blas_and_load(pids, blas_threads)
end

"""
    worker_thread_plan(count, worker_threads, timeloop_threads) -> Vector{Int}

The Julia thread count of each of `count` local workers in pid order: `worker_threads` each
(0 = `Sys.CPU_THREADS ÷ count`, at least 1), except the first (the time-loop worker, which
runs `model_loop` and the patch-level FV water step), which gets
`max(that, timeloop_threads)`.
"""
function worker_thread_plan(count::Int, worker_threads::Int, timeloop_threads::Int)
    n = worker_threads > 0 ? worker_threads : max(1, Sys.CPU_THREADS ÷ count)
    plan = fill(n, count)
    plan[1] = max(n, timeloop_threads)
    return plan
end

"""
    slurm_ntasks() -> Int

The number of tasks in the enclosing SLURM allocation (`SLURM_NTASKS`), which is the number
of workers `SlurmClusterManager` launches. Errors outside an allocation (no `SLURM_JOB_ID` /
`SLURM_JOBID`) or when `SLURM_NTASKS` is missing or not an integer.
"""
function slurm_ntasks()
    (haskey(ENV, "SLURM_JOB_ID") || haskey(ENV, "SLURM_JOBID")) || error(
        "--slurm: not inside a SLURM allocation (SLURM_JOB_ID is not set). Submit through " *
        "sbatch/salloc, or drop --slurm to add local workers.")
    nt = tryparse(Int, get(ENV, "SLURM_NTASKS", ""))
    nt === nothing && error(
        "--slurm: inside a SLURM allocation but SLURM_NTASKS is " *
        (haskey(ENV, "SLURM_NTASKS") ? "\"$(ENV["SLURM_NTASKS"])\"" : "not set") *
        "; request the tasks explicitly (#SBATCH -n N, or -N with --ntasks-per-node).")
    return nt
end

"""
    add_slurm_workers(count::Int; worker_threads::Int = 0, blas_threads::Int = 1,
                      launch_timeout = 300.0, kwargs...) -> Vector{Int}

Add `count` workers through `SlurmClusterManager.SlurmManager` (inside a SLURM allocation;
the workers land on the allocated nodes via `srun`), then pin BLAS and load Springsteel and
Scythe exactly as [`add_workers`](@ref) does.

The manager launches one worker per SLURM task: it takes its count from `SLURM_NTASKS`, not
from the caller, so `count` must equal `SLURM_NTASKS` and a mismatch is refused before
anything starts. It passes the master's active project, load path and depot path to the
workers through the environment (`JULIA_PROJECT`, `JULIA_LOAD_PATH`, `JULIA_DEPOT_PATH`), so
no `--project` flag is added here. `worker_threads > 0` adds `--threads=N` to the worker
command line ([`worker_exeflags`](@ref)); `0` leaves the thread count to the environment
(`JULIA_NUM_THREADS` from the batch script). `launch_timeout` (seconds) is how long the
workers have to report back; extra `kwargs` pass through to `addprocs` (`dir`, `exename`,
`env`).

Worker pids are assigned in the order the workers report, which is not the node order.
`integrate_nested_model` partitions `workers()` in pid order, so with one worker per patch
which node holds which patch is arbitrary (and immaterial); the pid → host table printed
here records it.
"""
function add_slurm_workers(count::Int; worker_threads::Int = 0, blas_threads::Int = 1,
                           launch_timeout::Real = 300.0, kwargs...)
    count >= 1 || throw(ArgumentError("add_slurm_workers: count must be >= 1, got $count"))
    worker_threads >= 0 || throw(ArgumentError(
        "add_slurm_workers: worker_threads must be >= 0 (0 = environment default)"))
    nt = slurm_ntasks()
    nt == count || error(
        "--slurm: $count worker(s) requested but SLURM_NTASKS = $nt. The SLURM manager " *
        "starts one worker per task, so the allocation's task count must equal the sum of " *
        "the worker groups (--workers N or --workers-per-patch a,b,c).")
    println("Adding $(count) SLURM worker(s) " *
            (worker_threads > 0 ? "with $(worker_threads) thread(s) each" :
                                  "with the environment's thread count") *
            "; BLAS threads per worker: " *
            (blas_threads > 0 ? string(blas_threads) : "OpenBLAS default"))
    pids = addprocs(SlurmManager(launch_timeout = Float64(launch_timeout));
                    exeflags = worker_exeflags(worker_threads = worker_threads), kwargs...)
    _pin_blas_and_load(pids, blas_threads)
    print_worker_table(pids)
    return pids
end

"""
    worker_hosts(pids) -> Vector{String}

The hostname each worker runs on, in the order of `pids`.
"""
worker_hosts(pids) = String[remotecall_fetch(gethostname, p) for p in pids]

"""
    print_worker_table(pids)

Print pid, host, Julia threads and the CPU threads the worker sees, one line per worker. A
worker whose thread count exceeds the CPUs it can see was not given its cores by the
scheduler (see `SRUN_CPUS_PER_TASK` in the batch scripts).
"""
function print_worker_table(pids)
    println("  pid  host                      threads  cpus")
    for p in sort(collect(pids))
        host, nth, ncpu = remotecall_fetch(
            () -> (gethostname(), Threads.nthreads(), Sys.CPU_THREADS), p)
        println("  ", lpad(p, 3), "  ", rpad(host, 24), "  ", lpad(nth, 7), "  ", lpad(ncpu, 4))
    end
    return nothing
end

"""
    resolve_spectral_transport(mode, hosts) -> Symbol

The spectral transport of ONE patch group whose workers run on `hosts` (in group order; the
group's loop master, its first worker, is `hosts[1]`). `:auto` is `:shared` when every host is
the loop master's and `:remote` otherwise; an explicit `:remote`/`:remote_reference` is kept
(it also runs on one host: the bitwise tests force it between local workers); an explicit
`:shared` on a group that spans hosts is refused, since a `SharedArray` maps only among the
processes of one machine.
"""
function resolve_spectral_transport(mode::Symbol, hosts::AbstractVector{<:AbstractString};
                                    patch::Int = 1)
    _check_spectral_transport_value(mode)
    isempty(hosts) && throw(ArgumentError("resolve_spectral_transport: no hosts"))
    onehost = all(==(hosts[1]), hosts)
    mode === :auto && return onehost ? :shared : :remote
    if mode === :shared && !onehost
        group = unique(hosts)
        error("patch $patch is tiled over $(length(hosts)) workers on $(length(group)) hosts " *
              "($(join(group, ", "))), but --spectral-transport shared was given. The shared " *
              "transport keeps the patch spectral state in a SharedArray, which works only on " *
              "one host. Use --spectral-transport auto (the default; it picks remote for this " *
              "patch) or remote, or put the patch's workers on one node.")
    end
    return mode
end

"""
    check_patch_group_hosts(hosts, workers_per_patch; spectral_transport = :auto) -> Vector{Symbol}

The spectral transport of every patch group ([`resolve_spectral_transport`](@ref)), from the
hostname of each worker in pid order; the groups are consecutive runs of `workers_per_patch`
entries, as `integrate_nested_model` forms them, and each group's loop master is its first
worker. A group that spans hosts runs the remote transport (`:auto`, `:remote`); an explicit
`:shared` on such a group is refused here, before the model is built.
"""
function check_patch_group_hosts(hosts::AbstractVector{<:AbstractString},
                                 workers_per_patch::AbstractVector{<:Integer};
                                 spectral_transport::Symbol = :auto)
    _check_spectral_transport_value(spectral_transport)
    length(hosts) == sum(workers_per_patch) || throw(ArgumentError(
        "check_patch_group_hosts: $(length(hosts)) hosts for $(sum(workers_per_patch)) workers"))
    out = Symbol[]
    first_idx = 1
    for (k, n) in enumerate(workers_per_patch)
        push!(out, resolve_spectral_transport(spectral_transport,
                                              hosts[first_idx:first_idx + n - 1]; patch = k))
        first_idx += n
    end
    return out
end

"""
    setup_workers!(exec::ExecutionEnv) -> Vector{Int}

Add `sum(exec.workers_per_patch)` workers for a run — through [`add_slurm_workers`](@ref)
when `exec.slurm`, else [`add_workers`](@ref) — with `exec`'s thread and BLAS settings,
and load Springsteel and Scythe on them. Under SLURM, the transport of every patch group is
resolved from the worker hosts and printed ([`check_patch_group_hosts`](@ref)); an explicit
`spectral_transport = :shared` on a group that spans hosts is refused there. Returns the new
worker pids.
"""
function setup_workers!(exec::ExecutionEnv)
    _check_spectral_transport_value(exec.spectral_transport)
    isempty(exec.workers_per_patch) && throw(ArgumentError(
        "ExecutionEnv.workers_per_patch must not be empty" *
        (exec.workers_total > 0 ? " (auto:$(exec.workers_total) is resolved from the config " *
         "by resolve_worker_layout)" : "")))
    all(>=(1), exec.workers_per_patch) || throw(ArgumentError(
        "ExecutionEnv.workers_per_patch entries must be >= 1, got $(exec.workers_per_patch)"))
    count = sum(exec.workers_per_patch)
    pids = exec.slurm ?
        add_slurm_workers(count; worker_threads = exec.worker_threads,
                          blas_threads = exec.blas_threads) :
        add_workers(count; worker_threads = exec.worker_threads,
                    blas_threads = exec.blas_threads,
                    timeloop_threads = exec.master_threads > 0 ? exec.master_threads :
                                                                 Threads.nthreads())
    # the model partitions workers() in pid order into the patch groups
    if exec.slurm
        modes = check_patch_group_hosts(worker_hosts(sort(pids)), exec.workers_per_patch;
                                        spectral_transport = exec.spectral_transport)
        println("Spectral transport per patch group: " * join(string.(modes), ", ") *
                " (--spectral-transport $(exec.spectral_transport))")
    end
    return pids
end

"""
    worker_provenance() -> Dict

Thread/BLAS/bounds-check settings as the FIRST WORKER sees them (the master's values are not
what the model ran under), for provenance records. Every entry is a plain Int; -1 means the
worker could not report it (no workers, or LinearAlgebra not loaded there).
"""
function worker_provenance()
    isempty(workers()) && return Dict("worker_threads" => -1, "blas_threads" => -1,
                                      "check_bounds" => -1)
    w = workers()[1]
    wt = remotecall_fetch(Threads.nthreads, w)
    bt = remotecall_fetch(w) do
        isdefined(Main, :LinearAlgebra) ? Main.LinearAlgebra.BLAS.get_num_threads() : -1
    end
    cb = remotecall_fetch(() -> Int(Base.JLOptions().check_bounds), w)
    return Dict("worker_threads" => wt, "blas_threads" => bt, "check_bounds" => cb)
end

"""
    git_info(dir::AbstractString) -> (sha::String, dirty::Bool)

Short git SHA and dirty flag for a repository directory, or `("unknown", false)`.

Dirty counts tracked modifications only. Untracked scratch (notebooks, Finder files) cannot
enter a run -- Scythe.jl includes its files explicitly -- and counting it made every record
on file read dirty=true, which hid the one distinction that matters for provenance
(FINDINGS_ISHMAEL_S8S9 §4d′ compared two dirty trees across a commit). The untracked count
is recorded separately by [`git_untracked_count`](@ref).
"""
function git_info(dir::AbstractString)
    try
        sha = strip(read(`git -C $dir rev-parse --short HEAD`, String))
        dirty = !isempty(strip(read(`git -C $dir status --porcelain --untracked-files=no`,
                                    String)))
        return String(sha), dirty
    catch
        return "unknown", false
    end
end

"""
    git_untracked_count(dir::AbstractString) -> Int

Number of untracked (non-ignored) paths in `dir`, recorded beside the dirty flag; -1 when
git cannot report it.
"""
function git_untracked_count(dir::AbstractString)
    try
        out = read(`git -C $dir status --porcelain --untracked-files=all`, String)
        return count(l -> startswith(l, "??"), split(out, '\n'))
    catch
        return -1
    end
end

# ── Segment arithmetic ──────────────────────────────────────────────────────────────────

"""
    seg_length(j::Int, N::Real, D::Real) -> Float64

Length of segment `j` of a run of total length `N` split into segments of length `D` (any
consistent unit): `D` for every full segment, the remainder `N - (j-1)·D` for the last one
when `N/D` is not an integer.
"""
seg_length(j::Int, N::Real, D::Real) = Float64(min(D, N - (j - 1) * D))

"""
    seg_offset(k::Int, N::Real, D::Real) -> Float64

Cumulative run time before segment `k` starts: the sum of [`seg_length`](@ref) over
segments `1:k-1` (0 for the first segment).
"""
seg_offset(k::Int, N::Real, D::Real) =
    sum(seg_length(j, N, D) for j in 1:(k - 1); init = 0.0)

"""
    whole_steps(len, dt) -> Bool

Whether `len` is a whole number of `dt` steps, to an absolute tolerance of 1e-9 on the
ratio. `integrate_model` rounds `integration_time/ts` to the step count, so a fractional
segment integrates past its nominal length while the checkpoint name and the next segment's
offset carry the nominal value — a silent clock skew. The segment driver holds segment
lengths, output and restart intervals to this rule for every patch.
"""
whole_steps(len, dt) = abs(len / dt - round(len / dt)) < 1.0e-9

# ── Segment plan and on-disk layout ─────────────────────────────────────────────────────
#
#   <root>/scythe_config.toml       resolved config (fresh start) + provenance header
#   <root>/reference.ref, ics.csv | nest{i}_ics.csv
#   <root>/segments.csv             one row per segment (SEGMENTS_CSV_COLS)
#   <root>/boundary_conditions.toml the resolved BC of every variable per patch (rewritten on resume)
#   <root>/seg_NN/scythe_config.toml  the same config, with this segment's values in the header
#   <root>/seg_NN/segment_stdout.log
#   <root>/seg_NN/[nest{i}/]<t>.nc | <t>.jld2 | scythe_{out,err}.log
#
# Always the segmented layout, even for one segment, so readers handle one shape.

"""
    segment_plan(cfg::RunConfig) -> Vector{NamedTuple{(:index, :t_offset, :integration_time)}}

The segments of a run, in seconds: `ceil(integration_time / segment_length)` segments of
`segment_length` (the last one the remainder when the ratio is not an integer), or one
segment when `run.segment_length == 0`. A ratio within 1e-9 of an integer counts as that
integer, so floating-point noise cannot add a sliver segment.
"""
function segment_plan(cfg::RunConfig)
    N = cfg.run.integration_time
    D = cfg.run.segment_length
    D > 0.0 || return [(index = 1, t_offset = 0.0, integration_time = N)]
    r = N / D
    nseg = abs(r - round(r)) < 1.0e-9 ? max(1, round(Int, r)) : ceil(Int, r)
    return [(index = k, t_offset = seg_offset(k, N, D),
             integration_time = k == nseg ? N - seg_offset(k, N, D) : seg_length(k, N, D))
            for k in 1:nseg]
end

"`seg_NN` (two digits) — the directory name of segment `k`."
segment_dirname(k::Int) = "seg_" * lpad(k, 2, '0')

"Per-patch output directories of segment `k`: `<root>/seg_NN` (one patch) or `<root>/seg_NN/nest{i}`."
segment_patch_dirs(root::AbstractString, k::Int, npatches::Int) =
    npatches == 1 ? [joinpath(root, segment_dirname(k))] :
                    [joinpath(root, segment_dirname(k), "nest$i") for i in 1:npatches]

"Segment-1 initial-condition paths: `<root>/ics.csv` or `<root>/nest{i}_ics.csv` (the names `build_nest` derives)."
initial_ics_paths(root::AbstractString, npatches::Int) =
    npatches == 1 ? [joinpath(root, "ics.csv")] :
                    [joinpath(root, "nest$(i)_ics.csv") for i in 1:npatches]

"""
    initial_ics_paths(cfg::RunConfig, root, npatches) -> Vector{String}

The config-aware form. Under `initial_conditions.method = "file"` the run's segment 1 reads
the user's files IN PLACE (a `.jld2` checkpoint must keep its extension: `load_initial_conditions!`
dispatches on it, so copying a checkpoint under an `ics.csv` name makes the CSV reader parse
binary); every other method writes `ics.csv` / `nest{i}_ics.csv` into the root.
"""
initial_ics_paths(cfg::RunConfig, root::AbstractString, npatches::Int) =
    cfg.initial_conditions.method === :file ? abspath.(cfg.initial_conditions.file.paths) :
                                              initial_ics_paths(root, npatches)

"Model time [s] a checkpoint file name encodes (`<t>.jld2`), or `nothing`."
_checkpoint_time(path::AbstractString) =
    tryparse(Float64, replace(basename(path), r"\.jld2$" => ""))

"""
    find_segment_checkpoints(dirs::Vector{String}, t::Real) -> Vector{String}

The checkpoint each patch directory in `dirs` holds for the end of a segment of length `t`:
[`checkpoint_path`](@ref)`(dir, t)` when it exists. Otherwise the newest `.jld2` in that
directory (by mtime; never an FV water sidecar `<t>_fvw.jld2`) with a WARNING — the naming rule did not hold, which is worth knowing
but not worth losing a finished segment over. Errors when a directory has no checkpoint,
and when the patches' chosen checkpoints disagree on the model time they encode (chaining
patches from different times would silently desynchronize the nest).
"""
function find_segment_checkpoints(dirs::AbstractVector{<:AbstractString}, t::Real)
    paths = String[]
    for dir in dirs
        expected = checkpoint_path(dir, t)
        if isfile(expected)
            push!(paths, expected)
            continue
        end
        # A `<t>_fvw.jld2` is the FV water SIDECAR of the checkpoint `<t>.jld2`
        # (`fvw_sidecar_path`), not a checkpoint: it holds no spline state, and the newest
        # file of a run with the FV transport is often one.
        candidates = isdir(dir) ? filter(f -> endswith(f, ".jld2") && !endswith(f, "_fvw.jld2"),
                                         readdir(dir)) : String[]
        isempty(candidates) && error("segment driver: no .jld2 checkpoint in $dir to restart " *
                                     "from (expected $expected)")
        newest = joinpath(dir, candidates[argmax([mtime(joinpath(dir, c)) for c in candidates])])
        @warn "segment driver: expected checkpoint $expected not found; using the newest " *
              "checkpoint in $dir instead: $newest"
        push!(paths, newest)
    end
    times = map(_checkpoint_time, paths)
    (any(isnothing, times) || !all(==(times[1]), times)) && error(
        "segment driver: the patches' restart checkpoints disagree on the model time: " *
        join(basename.(paths), ", ") * " (in " * join(dirs, ", ") * ")")
    return paths
end

# ── segments.csv ────────────────────────────────────────────────────────────────────────

"""
Columns of `<root>/segments.csv`: the legacy RCE columns, then `n_patches`, `ts_actual`
(per patch, `;`-joined), `start_hour` (the segment's solar clock), `workers`
(`workers_per_patch`, `;`-joined), `threads` (Julia threads per worker as the first worker
reports them; the requested value until the child records it), `host`, and `note`
(e.g. an integration-time extension on `--resume`).
"""
const SEGMENTS_CSV_COLS = ["segment", "dir", "t_offset_s", "integration_time_s", "ts",
                           "output_interval_s", "restart_file", "status", "scythe_sha",
                           "started", "finished", "n_patches", "ts_actual", "start_hour",
                           "workers", "threads", "host", "note"]

segments_csv_path(root::AbstractString) = joinpath(root, "segments.csv")

"""
    read_segments_csv(root) -> Dict{Int,Dict{String,String}}

The rows of `<root>/segments.csv` keyed by segment number, every value a String (`""` for
an empty cell); empty when the file does not exist.
"""
function read_segments_csv(root::AbstractString)
    path = segments_csv_path(root)
    rows = Dict{Int,Dict{String,String}}()
    isfile(path) || return rows
    for r in CSV.File(path; types = String, pool = false, strict = true)
        d = Dict{String,String}()
        for c in SEGMENTS_CSV_COLS
            v = Symbol(c) in propertynames(r) ? getproperty(r, Symbol(c)) : missing
            d[c] = v === missing ? "" : String(v)
        end
        rows[parse(Int, d["segment"])] = d
    end
    return rows
end

"""
    update_segment_row!(root, k, fields::AbstractDict) -> path

Merge `fields` (column => value, any value `string`-able) into segment `k`'s row of
`<root>/segments.csv` and rewrite the whole file sorted by segment. The one writer used by
both the orchestrator (`running` before launch, `failed` if the child died without saying)
and the child (`running` with the resolved values, then `done`/`failed`). The file is
small, so a read-modify-write per transition keeps it always complete on disk.
"""
function update_segment_row!(root::AbstractString, k::Int, fields::AbstractDict)
    rows = read_segments_csv(root)
    row = get!(() -> Dict{String,String}(c => "" for c in SEGMENTS_CSV_COLS), rows, k)
    for (c, v) in fields
        c = string(c)
        c in SEGMENTS_CSV_COLS || throw(ArgumentError("segments.csv has no column $(repr(c))"))
        row[c] = string(v)
    end
    row["segment"] = string(k)
    ks = sort(collect(keys(rows)))
    df = DataFrame([Symbol(c) => String[rows[j][c] for j in ks] for c in SEGMENTS_CSV_COLS])
    mkpath(root)
    CSV.write(segments_csv_path(root), df)
    return segments_csv_path(root)
end

"Recorded status of segment `k` in `<root>/segments.csv` (`\"\"` when absent)."
segment_status(root::AbstractString, k::Int) =
    get(get(read_segments_csv(root), k, Dict{String,String}()), "status", "")

# ── Guards and provenance ───────────────────────────────────────────────────────────────

"Model output files in a tree: `.nc`, `.jld2`, `*_physical.csv`, `*_gridded.csv` (first `limit`)."
function _model_output_files(root::AbstractString; limit::Int = 4)
    found = String[]
    isdir(root) || return found
    for (dir, _, files) in walkdir(root), f in files
        (endswith(f, ".nc") || endswith(f, ".jld2") ||
         endswith(f, "_physical.csv") || endswith(f, "_gridded.csv")) || continue
        push!(found, joinpath(relpath(dir, root), f))
        length(found) >= limit && break
    end
    return found
end

"""
    check_fresh_root(root)

Refuse a fresh start into a tree that already holds a run: `<root>/seg_01` exists, or the
tree holds model output. Model output is experimental data; the fix is to `mv` the tree
aside (never `rm`) or to continue it with `--resume`.
"""
function check_fresh_root(root::AbstractString)
    found = _model_output_files(root)
    seg1 = isdir(joinpath(root, segment_dirname(1)))
    (seg1 || !isempty(found)) || return nothing
    what = seg1 ? "$(joinpath(root, segment_dirname(1))) exists" :
        "it already holds model output ($(join(first(found, 3), ", "))" *
        "$(length(found) > 3 ? ", ..." : ""))"
    error("""
        refusing a fresh start in $(root): $what.

        Model output is experimental data and a fresh start would overwrite it file by file.
        Either continue this run with --resume, or mv the tree aside under a descriptive
        name (never rm it) and start again.""")
end

_exec_string(exec::ExecutionEnv) =
    "workers_per_patch = $(join(exec.workers_per_patch, ","))" *
    (exec.workers_total > 0 ? " (auto:$(exec.workers_total))" : "") * ", worker_threads = " *
    "$(exec.worker_threads), blas_threads = $(exec.blas_threads), slurm = $(exec.slurm), " *
    "master_threads = $(exec.master_threads), spectral_transport = " *
    "$(exec.spectral_transport) (running with $(Threads.nthreads()))"

function _git_string()
    dir = pkgdir(@__MODULE__)
    sha, dirty = git_info(dir)
    return "$sha (dirty = $dirty, untracked = $(git_untracked_count(dir)))"
end

"Short SHA with a `-dirty` suffix when tracked files are modified, for segments.csv."
function _sha_tag()
    sha, dirty = git_info(pkgdir(@__MODULE__))
    return dirty ? sha * "-dirty" : sha
end

function _provenance_header(exec::ExecutionEnv, sources, set, layout = "")
    lines = ["Scythe run configuration: resolved, every field (defaults included).",
             "written:   $(Dates.now()) on $(gethostname())",
             "scythe:    $(pkgdir(@__MODULE__)) @ $(_git_string())",
             "sources:   " * (isempty(sources) ? "(constructed in Julia)" :
                              join(abspath.(sources), ", ")),
             "--set:     " * (isempty(set) ? "(none)" : join(set, " ")),
             "execution: $(_exec_string(exec))",
             "           (provenance only: the execution environment is never configuration)"]
    isempty(layout) || push!(lines, "           " * layout)
    return join(lines, "\n")
end

"The leading `#` comment block of a config file (without the `# `), for rewriting it."
function _read_header(path::AbstractString)
    lines = String[]
    for l in eachline(path)
        startswith(l, "#") || break
        push!(lines, replace(l, r"^# ?" => ""))
    end
    return join(lines, "\n")
end

"The command-line flags that reproduce `exec` for `parse_launcher_args` (child launch)."
function exec_flags(exec::ExecutionEnv)
    f = ["--workers-per-patch", isempty(exec.workers_per_patch) && exec.workers_total > 0 ?
             "auto:$(exec.workers_total)" : join(exec.workers_per_patch, ","),
         "--worker-threads", string(exec.worker_threads),
         "--blas-threads", string(exec.blas_threads)]
    exec.slurm && push!(f, "--slurm")
    exec.master_threads > 0 && push!(f, "--master-threads", string(exec.master_threads))
    exec.spectral_transport === :auto ||
        push!(f, "--spectral-transport", string(exec.spectral_transport))
    return f
end

"""
    segment_child_cmd(exec, proj, code, child_args) -> Cmd

The command that launches one segment's child process. `Base.julia_cmd()` does not carry the
launcher's `--threads`, so the master's thread count is passed explicitly: `--threads=N` with
`N = exec.master_threads`, or the launcher's own `Threads.nthreads()` when that is 0 (the flag
is left out when it would be 1, the julia default, so a one-thread launch runs the command it
always ran).
"""
function segment_child_cmd(exec::ExecutionEnv, proj::AbstractString, code::AbstractString,
                           child_args::Vector{String})
    mt = exec.master_threads > 0 ? exec.master_threads : Threads.nthreads()
    tflag = mt > 1 ? ["--threads=$(mt)"] : String[]
    # Interpolate the Vectors WITHOUT a splat: `$(v...)` in a command literal concatenates
    # every element into ONE argument; a bare `$v` expands each element as its own.
    return `$(Base.julia_cmd()) $tflag --project=$(proj) -e $code -- $child_args`
end

"""
    _check_resume_heat_flux_form(cfgpath, cfg)

`--resume` of a tree whose resolved `scythe_config.toml` was written before
`physics.boundary_layer.heat_flux_form` existed (before 2026-12-09's default flip the key was
absent or `"total_entropy"`): such a run ran the total-entropy heat leg, and loading its config
now would resolve the ABSENT key to the new default `"fixed_composition"`, changing the run's
physics silently mid-run. Refused, with the two explicit choices. A tree written since records
every field (defaults included), so it carries its form and passes.
"""
function _check_resume_heat_flux_form(cfgpath::AbstractString, cfg::RunConfig)
    cfg.physics.boundary_layer.scheme === :none && return nothing
    raw = TOML.parsefile(cfgpath)
    bl = get(get(raw, "physics", Dict{String,Any}()), "boundary_layer", Dict{String,Any}())
    haskey(bl, "heat_flux_form") && return nothing
    error("--resume: $cfgpath has no physics.boundary_layer.heat_flux_form: the run was " *
          "configured before the key existed and ran the total-entropy heat leg, while an " *
          "absent key now resolves to \"fixed_composition\" (the default since 2026-12-09). " *
          "Add heat_flux_form = \"total_entropy\" to its [physics.boundary_layer] table to " *
          "continue the run as it was (or \"fixed_composition\" to change it deliberately) " *
          "and resume again.")
end

# ── Preflight ───────────────────────────────────────────────────────────────────────────

"""
The oldest Springsteel this Scythe runs on: 1.5.0, the release with the capped and stepped
RLR ring rule (`max_ring_points`, `capped_ring_layout`, per-patch caps, interfaces coupling
only the wavenumbers the secondary carries) that `grid.max_ring_points` builds on. Also the
`[compat]` floor in Project.toml.
"""
const MIN_SPRINGSTEEL = v"1.5.0"

"""
    springsteel_version_check(v::VersionNumber) -> nothing

Refuse a Springsteel older than [`MIN_SPRINGSTEEL`](@ref) with a message naming both
versions and the launch environment (`preflight_checks` passes `pkgversion(Springsteel)`).
"""
function springsteel_version_check(v::VersionNumber)
    v >= MIN_SPRINGSTEEL && return nothing
    error("preflight: Springsteel $(v) ($(pkgdir(Springsteel))) is too old for this Scythe, " *
          "which needs Springsteel >= $(MIN_SPRINGSTEEL) (the capped/stepped RLR ring rule). " *
          "Update Springsteel in the launch environment ($(Base.active_project())), e.g. " *
          "`Pkg.update(\"Springsteel\")` or `Pkg.develop(path = <a Springsteel >= " *
          "$(MIN_SPRINGSTEEL) checkout>)`.")
end

"""
    preflight_checks(cfg::RunConfig) -> nothing

The checks that make a misconfigured environment fail in seconds, on the login node or at
the top of a job, rather than deep into a queued run. Called by [`run_simulation`](@ref) on
a fresh start and on `--resume`, before anything is written.

1. Springsteel is new enough: its version at least [`MIN_SPRINGSTEEL`](@ref)
   ([`springsteel_version_check`](@ref)), and the symbols below present. Springsteel is a
   REGISTERED package, so an environment can
   resolve an old release that lacks `_hydrostatic_pressure_profile`, `CubicBSpline.R1T1X`
   and the `hydrostatic` keyword of `calculate_pressure_reference_state` -- and the run then
   dies on an unknown-keyword MethodError deep into the job, with nothing saying "wrong
   Springsteel".
2. The configuration passes [`validate`](@ref).
3. When `physics.radiation.scheme == :rrtmgp`: the RRTMGP lookup-table artifacts are
   ALREADY local. Check only: compute nodes have no network and RRTMGP reads the tables at
   the first radiation call, so run `tools/rrtmgp_prewarm.jl` on a login node first.

Throws an error naming the failure; prints one line per check otherwise.
"""
function preflight_checks(cfg::RunConfig)
    println("Scythe preflight:")
    sv = pkgversion(Springsteel)
    println("  Springsteel      : ", pkgdir(Springsteel), " (", sv, ")")
    springsteel_version_check(sv)
    miss = String[]
    isdefined(Springsteel, :_hydrostatic_pressure_profile) ||
        push!(miss, "_hydrostatic_pressure_profile")
    isdefined(Springsteel.CubicBSpline, :R1T1X) || push!(miss, "CubicBSpline.R1T1X")
    any(m -> :hydrostatic in Base.kwarg_decl(m),
        methods(Springsteel.calculate_pressure_reference_state)) ||
        push!(miss, "calculate_pressure_reference_state(; hydrostatic)")
    isempty(miss) || error("""
        preflight: this Springsteel ($(pkgdir(Springsteel))) is too old for Scythe's
        moist-compressible configurations. Missing: $(join(miss, ", ")).
        Update Springsteel in the launch environment ($(Base.active_project())); a
        registered release resolved from the General registry is not evidence of anything.""")
    println("  Springsteel      : required symbols present")
    validate(cfg)
    println("  config           : validates")
    # The 3-D box steps through Springsteel's RRR i-tiling methods (calcPatchMap /
    # calcHaloMap / splineTransform! / tileTransform! on RRR, close-out stage R2c); an older
    # Springsteel would fall to the generic first-block maps. Refused by method lookup.
    cfg.grid.geometry == "RRR" &&
        !hasmethod(Springsteel.tileTransform!,
                   Tuple{SharedArray{Float64}, RRR_Grid, Array{Float64}, Array{Float64}}) &&
        error("preflight: grid.geometry = \"RRR\" needs a Springsteel with the RRR i-tiling " *
              "methods (tileTransform!/splineTransform!/calcPatchMap/calcHaloMap on RRR_Grid); " *
              "$(pkgdir(Springsteel)) has none")
    if cfg.physics.radiation.scheme === :rrtmgp
        missing_artifacts = String[]
        for optics_type in (:gas, :cloud), lam in (:lw, :sw)
            path = try
                RRTMGP.ArtifactPaths.get_lookup_filename(optics_type, lam)
            catch e
                "(artifact not available: $(sprint(showerror, e)))"
            end
            isfile(path) || push!(missing_artifacts, "$(optics_type)/$(lam) -> $path")
        end
        isempty(missing_artifacts) || error("""
            preflight: RRTMGP lookup-table artifacts are missing (physics.radiation.scheme =
            "rrtmgp" in this config):
              $(join(missing_artifacts, "\n  "))
            Run tools/rrtmgp_prewarm.jl from the Scythe checkout on a LOGIN NODE (with
            network access) first, in the same environment the run uses:
              julia --project=<env> <Scythe checkout>/tools/rrtmgp_prewarm.jl
            Compute nodes have no network, so a lazy download at the first radiation call
            would hang or fail deep into a queued job.""")
        println("  RRTMGP artifacts : present (gas/lw, gas/sw, cloud/lw, cloud/sw)")
    end
    return nothing
end

# ── Per-segment model and whole-step guards ─────────────────────────────────────────────

"""
    segment_model(cfg, seg, exec) -> (model, ts_actual::Vector{Float64})

`build_model(cfg; segment = seg)` with the execution environment's worker groups (a nest's
`workers_per_patch` comes from `exec`, never from the config), plus the whole-step guards
every patch must pass before any worker is spawned: `D/ts_actual`, `output.interval/
ts_actual`, `output.restart_interval/ts_actual` (the last two through
`build_nest(...; strict_intervals = true)` for a nest) and `D/output.interval`, where `D`
is the segment length. A single patch takes `workers_per_patch = [N]` (N workers on the
one patch).
"""
function segment_model(cfg::RunConfig, seg::NamedTuple, exec::ExecutionEnv)
    model = build_model(cfg; segment = seg)
    D = Float64(seg.integration_time)
    k = seg.index
    wpp = exec.workers_per_patch
    if model isa NestedModelParameters
        n = length(model.num_cells)
        length(wpp) == n || error("segment driver: the nest has $n patches but the " *
            "execution environment gives workers_per_patch = $(wpp); pass " *
            "--workers-per-patch with $n entries")
        model = NestedModelParameters(boundaries = model.boundaries, num_cells = model.num_cells,
                                      ts = model.ts, workers_per_patch = copy(wpp),
                                      base = model.base,
                                      initial_conditions = model.initial_conditions)
        _, topo = try
            build_nest(model; strict_intervals = true)
        catch e
            e isa ArgumentError || rethrow()
            error("segment driver, segment $k: $(e.msg)")
        end
        ts_actual = Float64.(topo.ts_actual)
    else
        length(wpp) == 1 || error("segment driver: a single-patch run takes one " *
            "workers_per_patch entry (--workers N), got $(wpp)")
        ts_actual = [model.ts]
        for (name, v) in (("output.interval", cfg.output.interval),
                          ("output.restart_interval", cfg.output.restart_interval))
            (v > 0.0 && !whole_steps(v, model.ts)) && error("segment driver: $name = $v s " *
                "is not a whole number of time steps (ts = $(model.ts) s)")
        end
    end
    for (i, ts) in enumerate(ts_actual)
        whole_steps(D, ts) || error("segment driver: segment $k length $D s is not a whole " *
            "number of patch $i's time steps (ts_actual = $ts s); the checkpoint name and " *
            "the next segment's offset would drift from the model clock")
    end
    whole_steps(D, cfg.output.interval) || error("segment driver: segment $k length $D s " *
        "is not a whole number of output intervals (output.interval = " *
        "$(cfg.output.interval) s)")
    return model, ts_actual
end

npatches(cfg::RunConfig) = length(cfg.grid.num_cells)

# ── Orchestrator ────────────────────────────────────────────────────────────────────────

"""
    run_simulation(cfg::RunConfig, exec::ExecutionEnv; resume = false,
                   config_sources = String[], set = String[]) -> nothing

Run `cfg` as a chain of segments under `root = cfg.output.dir`, one child Julia process per
segment ([`segment_main`](@ref)), in the layout `root/seg_NN/[nest{i}/]`.

Both paths first run [`preflight_checks`](@ref) (Springsteel version; RRTMGP lookup tables
present when radiation is on), before anything is written.

Fresh start: refuses a root that already holds a run ([`check_fresh_root`](@ref)); writes
`root/scythe_config.toml` (the resolved config, with a provenance header: git SHA and dirty state,
date, host, `config_sources`, `set`, and `exec`, which is provenance only); builds segment
1, writes the reference state and initial conditions (`initialize_case!`); then runs every
segment.

Both paths write `root/boundary_conditions.toml` ([`boundary_condition_table`](@ref): the
BC every variable actually has on every patch) and print its compact form once, after the
run summary line.

`resume = true`: re-reads `root/scythe_config.toml` and uses THAT configuration (the `cfg`
argument supplies only the root). `set` may only hold `run.integration_time=...` (to extend
a run; scythe_config.toml is rewritten and the new segments carry a note in segments.csv).
Segments recorded `done` are skipped, `failed`/`running`/missing ones re-run. The reference
state and initial conditions must already exist. Execution flags may differ freely.

Each child's stdout+stderr is tee'd to `root/seg_NN/segment_stdout.log`; the first failure
stops the chain with an error naming the segment and its log.
"""
function run_simulation(cfg::RunConfig, exec::ExecutionEnv; resume::Bool = false,
                        config_sources::Vector{String} = String[],
                        set::Vector{String} = String[])
    root = abspath(cfg.output.dir)
    cfgpath = joinpath(root, RUN_CONFIG_NAME)
    notes = Dict{Int,String}()

    if resume
        # `output.dir` is how the launcher LOCATES the tree to resume (the root's own
        # scythe_config.toml is then authoritative for everything else), so it is accepted here
        # and dropped; `run.integration_time` may change to extend the run; nothing else may.
        for s in set
            key = strip(first(split(s, '='; limit = 2)))
            key in ("run.integration_time", "output.dir") || error("--resume: --set " *
                "$(repr(s)) refused: a resumed run keeps its recorded configuration; only " *
                "run.integration_time (to extend the run) and output.dir (to locate it) " *
                "may be given")
        end
        set = filter(s -> strip(first(split(s, '='; limit = 2))) != "output.dir", set)
        if !isfile(cfgpath)
            legacy = joinpath(root, "config.toml")
            isfile(legacy) && error("--resume: $cfgpath does not exist, but $legacy does: " *
                "this tree was written before the resolved config was renamed. " *
                "`mv $legacy $cfgpath` (and the same in each seg_NN/) and resume again.")
            error("--resume: $cfgpath does not exist (nothing to resume)")
        end
        here = "output.dir=" * root
        old = load_config(cfgpath; set = [here])
        cfg = load_config(cfgpath; set = [here; set])
        _check_resume_heat_flux_form(cfgpath, cfg)
        preflight_checks(cfg)
        oldplan, plan = segment_plan(old), segment_plan(cfg)
        rows = read_segments_csv(root)
        for (k, row) in rows
            row["status"] == "done" || continue
            (k <= length(plan) &&
             isapprox(parse(Float64, row["t_offset_s"]), plan[k].t_offset; atol = 1e-6) &&
             isapprox(parse(Float64, row["integration_time_s"]), plan[k].integration_time;
                      atol = 1e-6)) || error("--resume: segment $k is done but " *
                "run.integration_time = $(cfg.run.integration_time) would change it; a " *
                "resumed run may only add segments after the completed ones")
        end
        if cfg.run.integration_time != old.run.integration_time
            msg = "run.integration_time $(old.run.integration_time) -> " *
                  "$(cfg.run.integration_time) s on --resume $(Dates.now())"
            write_config(cfg, cfgpath; header = _read_header(cfgpath) * "\nresumed: " * msg)
            for s in plan
                (s.index > length(oldplan) || oldplan[s.index] != s) && (notes[s.index] = msg)
            end
            println("Scythe: $msg")
        end
        n = npatches(cfg)
        for p in [joinpath(root, "reference.ref"); initial_ics_paths(cfg, root, n)]
            isfile(p) || error("--resume: $p is missing; the reference state and initial " *
                               "conditions are written by a fresh start only")
        end
    else
        preflight_checks(cfg)
        check_fresh_root(root)
    end
    # `--workers-per-patch auto:N`: split over this config's patches, before any worker
    exec, layout = resolve_worker_layout(cfg, exec)
    isempty(layout) || println("Scythe: $layout")
    return _orchestrate(cfg, exec, root, resume, notes, config_sources, set, layout)
end

function _orchestrate(cfg::RunConfig, exec::ExecutionEnv, root::String, resume::Bool,
                      notes::Dict{Int,String}, sources::Vector{String}, set::Vector{String},
                      layout::String = "")
    cfgpath = joinpath(root, RUN_CONFIG_NAME)
    plan = segment_plan(cfg)
    nseg = length(plan)
    n = npatches(cfg)

    # Every segment's guards before anything is written or launched (IC paths are
    # placeholders: build_model only records them).
    for s in plan
        m, _ = segment_model(cfg, merge(s, (initial_conditions = initial_ics_paths(cfg, root, n),)), exec)
        spectral_transport_preflight(m, exec)
    end

    if !resume
        mkpath(root)
        write_config(cfg, cfgpath; header = _provenance_header(exec, sources, set, layout))
        seg1 = merge(plan[1], (initial_conditions = initial_ics_paths(cfg, root, n),))
        println("Scythe: writing the reference state and initial conditions into $root")
        initialize_case!(cfg, build_model(cfg; segment = seg1))
        # this process only waits for the segments from here on: give the initialization's
        # grids back (a full patch on the 3-D box)
        GC.gc()
    end

    println("Scythe: $(cfg.run.name): $(cfg.run.integration_time) s in $nseg segment(s); " *
            "root = $root")
    let line = water_transport_startup_line(cfg)
        line === nothing || println(line)
    end
    # The boundary condition every variable ACTUALLY has, as built (fresh start and resume):
    # the four [boundary_conditions] family rules, the overrides and the nest interfaces.
    bc_table = boundary_condition_table(build_model(cfg; segment = merge(plan[1],
        (initial_conditions = initial_ics_paths(cfg, root, n),))), cfg)
    bc = cfg.boundary_conditions
    write_boundary_conditions(joinpath(root, BC_TABLE_NAME), bc_table; header =
        "Resolved boundary conditions of every prognostic variable, as built by Scythe from\n" *
        "[boundary_conditions] lateral = $(bc.lateral), vertical_scalars = " *
        "$(bc.vertical_scalars), vertical_scalars_lid = $(bc.vertical_scalars_lid), " *
        "sedimentation_lid = $(bc.sedimentation_lid)" *
        (isempty(bc.override) ? "" : " + $(length(bc.override)) override(s)") * ".\n" *
        "inner/outer = axis/outer wall (cylindrical) or left/right (XZ).")
    print_boundary_conditions(stdout, bc_table)
    println("Scythe: full table in $(joinpath(root, BC_TABLE_NAME))")
    proj = dirname(Base.active_project())
    code = "using Scythe; Scythe.segment_main(ARGS)"
    for s in plan
        k = s.index
        if resume && segment_status(root, k) == "done"
            println("Scythe: segment $k/$nseg already done -- skipping (--resume)")
            continue
        end
        segdir = joinpath(root, segment_dirname(k))
        mkpath(segdir)
        update_segment_row!(root, k, Dict(
            "dir" => segdir, "t_offset_s" => s.t_offset,
            "integration_time_s" => s.integration_time,
            "output_interval_s" => cfg.output.interval, "status" => "running",
            "scythe_sha" => _sha_tag(), "started" => Dates.now(), "finished" => "",
            "n_patches" => n, "workers" => join(exec.workers_per_patch, ";"),
            "threads" => exec.worker_threads, "host" => gethostname(),
            "note" => get(notes, k, "")))
        child_args = ["--config", cfgpath, "--segment", string(k), exec_flags(exec)...]
        cmd = segment_child_cmd(exec, proj, code, child_args)
        log = joinpath(segdir, "segment_stdout.log")
        println("Scythe: launching segment $k/$nseg\n  $cmd")
        open(log, "a") do io
            println(io, "=== Scythe segment $k/$nseg launched $(Dates.now()) ===")
        end
        tee = open(`tee -a $log`, "w", stdout)
        ok = try
            success(pipeline(cmd; stdout = tee, stderr = tee))
        finally
            close(tee)
            wait(tee)
        end
        if !ok
            segment_status(root, k) == "failed" ||
                update_segment_row!(root, k, Dict("status" => "failed",
                                                  "finished" => Dates.now()))
            error("Scythe: segment $k/$nseg FAILED (see $log). Fix the cause and re-run " *
                  "with --resume to continue from segment $k.")
        end
        println("Scythe: segment $k/$nseg complete")
    end
    println("Scythe: all $nseg segment(s) complete. Root: $root")
    return nothing
end

# ── Child: one segment ──────────────────────────────────────────────────────────────────

"""
    segment_main(args::Vector{String})

Entry point of a segment's child process (launched by [`run_simulation`](@ref)):
`--config <root>/scythe_config.toml --segment k` plus the execution flags
(`--workers-per-patch`, `--worker-threads`, `--blas-threads`, `--slurm`). Loads the
config (its `output.dir` taken as the config file's directory, so a moved tree still
resumes in place) and chains the
initial conditions: segment 1 reads `root/ics.csv` (nests: `root/nest{i}_ics.csv`),
segment k > 1 each patch's [`find_segment_checkpoints`](@ref) in `seg_{k-1}`. Builds the
model with the whole-step guards ([`segment_model`](@ref)) before any worker is spawned,
writes `seg_NN/scythe_config.toml` with the segment's values in the header, adds the workers, and
integrates; the segment's row in segments.csv ends `done` or `failed` (the error is
rethrown).
"""
function segment_main(args::Vector{String})
    a = parse_launcher_args(args)
    a.segment >= 1 || error("segment_main: --segment k (k >= 1) is required")
    isempty(a.set) || error("segment_main: --set is not accepted by a segment child")
    config = abspath(a.config_path)
    cfg = load_config(config; set = ["output.dir=" * dirname(config)])
    return _run_segment(cfg, a.segment, a.exec)
end

# `integrate = nothing` (the segment child): add the workers and `integrate_model` /
# `integrate_nested_model`. A function `integrate(model)` instead runs the segment on what the
# caller already has (test/test_bitwise_restart.jl drives the real chain in one process).
function _run_segment(cfg::RunConfig, k::Int, exec::ExecutionEnv; integrate = nothing)
    root = abspath(cfg.output.dir)
    plan = segment_plan(cfg)
    nseg = length(plan)
    1 <= k <= nseg || error("segment_main: --segment $k is out of range ($nseg segment(s))")
    n = npatches(cfg)
    exec, layout = resolve_worker_layout(cfg, exec)
    isempty(layout) || println("Scythe: $layout")
    s = plan[k]
    ics = k == 1 ? initial_ics_paths(cfg, root, n) :
        find_segment_checkpoints(segment_patch_dirs(root, k - 1, n),
                                 plan[k - 1].integration_time)
    for p in ics
        isfile(p) || error("segment_main: initial condition $p does not exist")
    end
    isfile(joinpath(root, "reference.ref")) || error("segment_main: " *
        "$(joinpath(root, "reference.ref")) is missing; segment 1 of a fresh start writes it")
    seg = merge(s, (initial_conditions = ics,))
    start_hour = cfg.physics.radiation.start_hour + s.t_offset / 3600.0
    segdir = joinpath(root, segment_dirname(k))
    row = Dict{String,Any}("status" => "running", "dir" => segdir,
                           "t_offset_s" => s.t_offset, "integration_time_s" => s.integration_time,
                           "output_interval_s" => cfg.output.interval,
                           "n_patches" => n, "start_hour" => start_hour,
                           "workers" => join(exec.workers_per_patch, ";"),
                           "host" => gethostname(), "scythe_sha" => _sha_tag())
    try
        model, ts_actual = segment_model(cfg, seg, exec)
        dirs = segment_patch_dirs(root, k, n)
        restart = join([checkpoint_path(d, s.integration_time) for d in dirs], ";")
        row["ts"] = model isa NestedModelParameters ? model.base.ts : model.ts
        row["ts_actual"] = join(ts_actual, ";")
        row["restart_file"] = restart
        update_segment_row!(root, k, row)

        header = join(["Scythe segment $k of $nseg: the run's resolved configuration; the " *
                       "driver applies the segment values below.",
                       "written = $(Dates.now()) on $(gethostname())",
                       "scythe = $(_git_string())",
                       "segment = $k",
                       "t_offset_s = $(s.t_offset)",
                       "integration_time_s = $(s.integration_time)",
                       "start_hour = $(start_hour)",
                       "initial_conditions = $(join(ics, ";"))",
                       "ts_actual = $(join(ts_actual, ";"))",
                       "restart_file = $restart",
                       "execution: $(_exec_string(exec))"], "\n")
        mkpath(segdir)
        write_config(cfg, joinpath(segdir, RUN_CONFIG_NAME); header = header)

        println("Scythe: segment $k/$nseg, t_offset = $(s.t_offset) s, length = " *
                "$(s.integration_time) s, start_hour = $start_hour, ICs = $(join(ics, ", "))")
        spectral_transport_preflight(model, exec)
        integrate === nothing && setup_workers!(exec)
        row["threads"] = worker_provenance()["worker_threads"]
        update_segment_row!(root, k, row)
        wall = @elapsed (integrate !== nothing ? integrate(model) :
                         model isa NestedModelParameters ?
                             integrate_nested_model(model;
                                                    spectral_transport = exec.spectral_transport) :
                             integrate_model(model; spectral_transport = exec.spectral_transport))
        println("Scythe: segment $k/$nseg done in $(round(wall; digits = 1)) s wall clock")
        row["status"] = "done"
        row["finished"] = Dates.now()
        update_segment_row!(root, k, row)
    catch e
        row["status"] = "failed"
        row["finished"] = Dates.now()
        update_segment_row!(root, k, row)
        rethrow()
    end
    return nothing
end

# ── Launcher command line ───────────────────────────────────────────────────────────────

"""
    parse_launcher_args(args) -> (config_path::String, set::Vector{String}, resume::Bool,
                                  exec::ExecutionEnv, segment::Int)

The shared command line of the `simulations/<case>/run.jl` launchers (and of the segment
child):

- `--config PATH` — the run's ONE config file (default `scythe_config.toml` beside
  `PROGRAM_FILE`, i.e. beside the launcher script). There are no overlay files: a run is one
  config file, written out resolved into the run root. A positional argument is refused
  with an error naming `--config`;
- `--set key.path=value` (repeatable) — for run control (`output.dir`, extending
  `run.integration_time` on `--resume`, ...); every `--set` is recorded in the header of the
  resolved `scythe_config.toml`; `--resume`;
- `--workers N` (N workers on a single patch) or `--workers-per-patch a,b,c` (a nest), not
  both; `--workers-per-patch auto:N` = N workers in all, split over the patches in proportion
  to their columns ([`resolve_worker_layout`](@ref)); `--worker-threads N` (0 = split the machine), `--blas-threads N` (0 = OpenBLAS
  default), `--slurm`; `--master-threads N` (the master's threads, where the FV water step
  runs; 0 = the launcher's own); `--spectral-transport auto|shared|remote|remote_reference`
  (how a patch's tile workers exchange its spectral state; `ExecutionEnv.spectral_transport`);
- `--segment k` — internal (the orchestrator's child); 0 = orchestrator.

Throws `ArgParse.ArgParseError` (not `exit`) on a malformed command line.
"""
function parse_launcher_args(args::AbstractVector{<:AbstractString})
    s = ArgParse.ArgParseSettings(prog = "run.jl", exc_handler = ArgParse.debug_handler,
                                  description = "Run a Scythe simulation from a config file.")
    ArgParse.@add_arg_table! s begin
        "--config"
            help = "the run's config file (default: $(RUN_CONFIG_NAME) beside the launcher script)"
            arg_type = String
            default = ""
        "positional"
            help = "refused: a run is one config file, given with --config"
            nargs = '*'
            arg_type = String
        "--set"
            help = "key.path=value override (repeatable)"
            action = :append_arg
            arg_type = String
        "--resume"
            help = "continue the run in output.dir from its segments.csv"
            action = :store_true
        "--workers"
            help = "worker processes for a single-patch run"
            arg_type = Int
            default = 0
        "--workers-per-patch"
            help = "comma-separated worker counts, one per nest patch, or auto:N (N workers split by patch cost)"
            arg_type = String
            default = ""
        "--worker-threads"
            help = "Julia threads per worker (0 = split the machine)"
            arg_type = Int
            default = 0
        "--blas-threads"
            help = "OpenBLAS threads per process (0 = OpenBLAS default)"
            arg_type = Int
            default = 1
        "--slurm"
            help = "add workers through SLURM (SlurmClusterManager; SLURM_NTASKS must equal the worker count)"
            action = :store_true
        "--segment"
            help = "internal: run only this segment (child process)"
            arg_type = Int
            default = 0
        "--master-threads"
            help = "Julia threads of the master (the time loop and the FV water step; 0 = the launcher's own)"
            arg_type = Int
            default = 0
        "--spectral-transport"
            help = "how a patch's tile workers exchange its spectral state: auto (shared when the patch's workers share a host, else remote), shared, remote, remote_reference (diagnostic)"
            arg_type = String
            default = "auto"
    end
    p = ArgParse.parse_args(collect(String, args), s)
    extra = String.(p["positional"])
    isempty(extra) || throw(ArgumentError(
        "run.jl takes ONE config file, given with --config PATH (default: " *
        "$(RUN_CONFIG_NAME) beside the launcher script); positional argument(s) " *
        "$(join(repr.(extra), ", ")) refused. There are no overlay files: copy the sections " *
        "you want into the run's $(RUN_CONFIG_NAME), so the run's record is one file."))
    config = p["config"]
    isempty(config) && (config = joinpath(dirname(abspath(PROGRAM_FILE)), RUN_CONFIG_NAME))
    nw, wpp = p["workers"], p["workers-per-patch"]
    (nw > 0 && !isempty(wpp)) && throw(ArgumentError(
        "give --workers N (single patch) or --workers-per-patch a,b,c (nest), not both"))
    nw < 0 && throw(ArgumentError("--workers must be >= 1"))
    workers_total = 0
    if startswith(strip(wpp), "auto")
        m = match(r"^auto:(\d+)$", strip(wpp))
        workers_total = m === nothing ? 0 : parse(Int, m[1])
        workers_total >= 1 || throw(ArgumentError(
            "--workers-per-patch auto:N needs N >= 1 workers in all, got $wpp"))
    end
    workers_per_patch = workers_total > 0 ? Int[] :
                        !isempty(wpp) ? parse.(Int, strip.(split(wpp, ','))) :
                        nw > 0 ? [nw] : [1]
    all(>=(1), workers_per_patch) || throw(ArgumentError(
        "--workers-per-patch entries must be >= 1, got $wpp"))
    p["master-threads"] >= 0 || throw(ArgumentError(
        "--master-threads must be >= 0 (0 = the launcher's own thread count)"))
    st = Symbol(strip(p["spectral-transport"]))
    _check_spectral_transport_value(st)
    exec = ExecutionEnv(workers_per_patch = workers_per_patch,
                        worker_threads = p["worker-threads"],
                        blas_threads = p["blas-threads"], slurm = p["slurm"],
                        master_threads = p["master-threads"], spectral_transport = st,
                        workers_total = workers_total)
    p["segment"] >= 0 || throw(ArgumentError("--segment must be >= 1"))
    return (config_path = String(config),
            set = String.(p["set"]), resume = p["resume"], exec = exec,
            segment = p["segment"])
end
