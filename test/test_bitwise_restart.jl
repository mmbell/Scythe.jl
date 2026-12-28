# test/test_bitwise_restart.jl -- a chain of restarts is bit for bit the uninterrupted run.
#
# Each case is a production configuration (simulations/<case>/scythe_config.toml) shrunk to a
# few columns, run twice through the REAL segment driver (`_run_segment`: `build_model` with the
# segment's offset clock, `find_segment_checkpoints`, the checkpoint as the next segment's
# initial condition): once as one segment, once as three. The segment length (13 steps) is not
# a multiple of the radiation (6 steps) or MYNN (4 steps) cadence, so both restarts land
# mid-cadence. Compared bit for bit: the final checkpoint (spectral and physical), the FV
# sidecar, the restart-state sidecar (every tile's histories, held physics, wall data and the
# master's FV problem), the mid-run restart state at the second restart point, and the final
# NetCDF (every data variable but the time coordinate).
#
# The state is seeded with cloud, rain and ice and an overturning flow so the microphysics,
# the sedimentation and the FV transport all act within the 39 steps.

using Test
using Printf
using Distributed
using Scythe
using Springsteel
using Scythe: JLD2, CSV, DataFrame
import Springsteel.Thermodynamics: L_v, Cpv, gravity

const BR_RCE = joinpath(pkgdir(Scythe), "simulations", "ocean_2D_rce", "scythe_config.toml")
const BR_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
const BR_SEG = 6.5          # segment = 13 steps at ts = 0.5 s
const BR_NSEG = 3

# The case's config shrunk to a 6 x 10-cell slice; `extra` adds the case-specific settings.
function br_cfg(base::String, root::String; segmented::Bool, extra = String[])
    set = ["output.dir=$root", "grid.boundaries=[0.0,48000.0]", "grid.num_cells=[6]",
           "grid.z_top=25000.0", "grid.num_cells_k=50",
           "run.integration_time=$(BR_NSEG * BR_SEG)",
           "run.segment_length=$(segmented ? BR_SEG : 0.0)",
           "output.interval=$(BR_SEG)", "output.restart_interval=$(BR_SEG)"]
    return load_config(base; set = vcat(set, extra))
end

# Seed cloud, rain (and rain number, ice when carried untransformed) and an overturning flow
# into the case's ics.csv. Transformed slots get the control variable of the seeded density
# (`condensate_slot`, the reference condensate taken as zero there); E_t is raised by each
# condensate's energy at a rough T(z) so the retrieved temperature stays close.
function br_seed!(path::String, model)
    df = CSV.read(path, DataFrame)
    V = model.grid_params.vars
    o, pp = model.options, model.physical_params
    nm(role) = first(k for (k, v) in V if v == Scythe.mc_slot(V, role))
    slotval(rho, tr, mu) = Scythe.condensate_slot(rho, 0.0, tr, mu)
    ctr = Scythe.condensate_transform_mode(o); rtr = Scythe.rain_transform_mode(o)
    span = 48000.0
    for g in 1:size(df, 1)
        x = df[g, "r"]; z = df[g, "z"]
        T = 300.0 - 0.0065 * z
        rc = 1.0e-3 * exp(-((z - 2000.0) / 600.0)^2) * (1 + 0.5 * sin(2pi * x / span))
        rr = 1.0e-3 * exp(-((z - 3000.0) / 700.0)^2 - ((x - 20000.0) / 6000.0)^2)
        df[g, nm("rho_c")] += slotval(rc, ctr, get(pp, :condensate_mu, 1.0e-7))
        df[g, nm("rho_r")] += slotval(rr, rtr, get(pp, :rain_mu, 1.0e-7))
        e = (rc + rr) * ((Cpv * T) - L_v(T) + (gravity * z))
        if haskey(V, "n_r")
            df[g, "n_r"] += rr / 1.0e-7
        end
        if haskey(V, "rho_i1")
            qi = 3.0e-4 * exp(-((z - 7000.0) / 800.0)^2)
            df[g, "rho_i1"] += qi; df[g, "n_i1"] += qi / 1.0e-10
            vi = Scythe._ice_nucleation_volume(qi, qi / 1.0e-10)      # the scheme's solid spheres
            df[g, "a_i1"] += vi; df[g, "c_i1"] += vi
            e += qi * ((Cpv * T) - Scythe.L_s(T) + (gravity * z))
        end
        df[g, "E_t"] += e
        df[g, "u"] += 3.0 * cos(2pi * x / span) * cos(pi * z / 25000.0)
        df[g, "w"] += 2.0 * sin(2pi * x / span) * sin(pi * z / 25000.0)
    end
    CSV.write(path, df)
    return path
end

"""
    br_integrate_inprocess(model)

`integrate_model` on THIS process as the only worker: the same `initialize_model` /
`run_model` / `finalize_model` sequence on pid 1 (the remote calls go to self), without the
stdout redirect.
"""
function br_integrate_inprocess(model)
    w = [myid()]
    patch = initialize_model(model, w)
    wait(Scythe.save_at(w[1], :patch, patch))           # integrate_model's master patch
    ctx = Scythe.netcdf_output_context(patch, model)
    run_model(patch, model, w; ctx = ctx)
    finalize_model(patch, model; ctx = ctx, workerids = w)
    return nothing
end

# Prepare the case in `root` (the orchestrator's fresh-start steps) and run its segments.
# `warm = true` moves each segment's restart-state sidecar aside before the next segment
# starts: the restart a checkpoint written before bitwise restarts gets.
function br_run!(cfg; integrate = br_integrate_inprocess, warm::Bool = false, seed! = br_seed!)
    root = cfg.output.dir
    plan = Scythe.segment_plan(cfg)
    mkpath(root)
    seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, 1),))
    model1 = build_model(cfg; segment = seg1)
    initialize_case!(cfg, model1)
    seed!(joinpath(root, "ics.csv"), model1)
    for s in plan
        Scythe._run_segment(cfg, s.index, ExecutionEnv(); integrate = integrate)
        if warm && s.index < length(plan)
            st = Scythe.restart_state_path(Scythe.checkpoint_path(
                joinpath(root, Scythe.segment_dirname(s.index)), s.integration_time))
            mv(st, st * ".aside")
        end
    end
    return root
end

# ── bitwise comparison ──────────────────────────────────────────────────────────────────
br_bits(a::AbstractArray{Float64}, b::AbstractArray{Float64}) =
    size(a) == size(b) && reinterpret(UInt64, vec(collect(a))) == reinterpret(UInt64, vec(collect(b)))
br_bits(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && isequal(collect(a), collect(b))
br_bits(a::Float64, b::Float64) = reinterpret(UInt64, a) == reinterpret(UInt64, b)
br_bits(a, b) = isequal(a, b)

function br_maxdiff(a, b)
    (a isa AbstractArray{<:Real} && b isa AbstractArray{<:Real} && size(a) == size(b)) ||
        return Inf
    isempty(a) && return 0.0
    return maximum(abs.(Float64.(a) .- Float64.(b)); init = 0.0)
end

# Every key of two dicts, compared bitwise; returns the differing keys with max |diff|.
function br_diff_dict(a::AbstractDict, b::AbstractDict, prefix = "")
    bad = Tuple{String,Float64}[]
    for k in sort!(collect(union(keys(a), keys(b))); by = string)
        if !(haskey(a, k) && haskey(b, k))
            push!(bad, (prefix * string(k), Inf))
        elseif a[k] isa AbstractDict
            append!(bad, br_diff_dict(a[k], b[k], prefix * string(k) * "/"))
        elseif a[k] isa AbstractVector && eltype(a[k]) <: AbstractDict
            for n in eachindex(a[k])
                append!(bad, br_diff_dict(a[k][n], b[k][n], prefix * string(k) * "[$n]/"))
            end
        elseif !br_bits(a[k], b[k])
            push!(bad, (prefix * string(k), br_maxdiff(a[k], b[k])))
        end
    end
    return bad
end

br_state(cp) = Scythe.restart_state_load(Scythe.restart_state_path(cp))

# The restart-state sidecars hold the step and the clock origin as metadata; the tiles and
# the master objects are the state.
br_state_diff(a, b) = vcat(br_diff_dict(Dict("tiles" => a["tiles"], "master" => a["master"],
                                             "step" => a["step"], "start_hour" => a["start_hour"]),
                                        Dict("tiles" => b["tiles"], "master" => b["master"],
                                             "step" => b["step"], "start_hour" => b["start_hour"])))

function br_nc_diff(pa, pb)
    bad = Tuple{String,Float64}[]
    Scythe.NCDatasets.NCDataset(pa) do a
        Scythe.NCDatasets.NCDataset(pb) do b
            for k in keys(a)
                k == "time" && continue
                va = Array(a[k]); vb = Array(b[k])
                isequal(va, vb) || push!(bad, (k, br_maxdiff(coalesce.(va, NaN), coalesce.(vb, NaN))))
            end
        end
    end
    return bad
end

function br_report(name, bad)
    if isempty(bad)
        println("  $name: bitwise")
    else
        println("  $name: $(length(bad)) differing entr(y/ies):")
        for (k, d) in first(bad, 25)
            @printf("    %-60s max|diff| %.3e\n", k, d)
        end
    end
    return isempty(bad)
end

"""
    br_compare(cont_root, seg_root) -> Bool

The uninterrupted run (one segment in `cont_root`) against the chain (`seg_root`).
"""
function br_compare(cont_root, seg_root; fv::Bool, state::Bool = true)
    T = BR_NSEG * BR_SEG
    c_end = Scythe.checkpoint_path(joinpath(cont_root, "seg_01"), T)
    s_end = Scythe.checkpoint_path(joinpath(seg_root, Scythe.segment_dirname(BR_NSEG)), BR_SEG)
    ok = true
    ga = load_grid(c_end); gb = load_grid(s_end)
    ok &= br_report("final checkpoint spectral", br_bits(ga.spectral, gb.spectral) ? [] :
                    [("spectral", br_maxdiff(ga.spectral, gb.spectral))])
    ok &= br_report("final checkpoint physical", br_bits(ga.physical, gb.physical) ? [] :
                    [("physical", br_maxdiff(ga.physical, gb.physical))])
    if fv
        fa = JLD2.load(Scythe.fvw_sidecar_path(c_end)); fb = JLD2.load(Scythe.fvw_sidecar_path(s_end))
        ok &= br_report("final FV sidecar", br_diff_dict(fa, fb))
    end
    if state
        ok &= br_report("final restart state", br_state_diff(br_state(c_end), br_state(s_end)))
        # the second restart point: the uninterrupted run's own checkpoint there
        c_mid = Scythe.checkpoint_path(joinpath(cont_root, "seg_01"), 2 * BR_SEG)
        s_mid = Scythe.checkpoint_path(joinpath(seg_root, Scythe.segment_dirname(2)), BR_SEG)
        ok &= br_report("restart state at the 2nd restart", br_state_diff(br_state(c_mid), br_state(s_mid)))
    end
    ok &= br_report("final NetCDF", br_nc_diff(joinpath(cont_root, "seg_01", "$(T).nc"),
                                               joinpath(seg_root, Scythe.segment_dirname(BR_NSEG), "$(BR_SEG).nc")))
    return ok
end

function br_case(name, base, extra; fv::Bool, integrate = br_integrate_inprocess, tmp,
                 cont = nothing, seed! = br_seed!)
    cont === nothing &&
        (cont = br_run!(br_cfg(base, joinpath(tmp, name * "_cont"); segmented = false, extra);
                        integrate, seed!))
    # the chain restarts with the work space it does not carry NaN-poisoned
    # (`RESTART_SCRATCH`): bitwise only if every step writes it before reading it
    seg = br_run!(br_cfg(base, joinpath(tmp, name * "_seg"); segmented = true,
                         extra = vcat(extra, ["extra.options.restart_poison_scratch=true"]));
                  integrate, seed!)
    println("Bitwise restart, $name (3 segments of 13 steps vs one of 39):")
    return br_compare(cont, seg; fv), cont, seg
end

const BR_WARM = ["physics.microphysics.ice=none", "physics.radiation.scheme=none",
                 "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false"]
const BR_FV = ["physics.microphysics.condensate_transform=none",
               "physics.microphysics.rain_transform=none",
               "physics.microphysics.rain_number_transform=none",
               "physics.microphysics.ice_transform=none",
               "numerics.water_transport=fv_condensate", "numerics.si_water_slots=none",
               "physics.boundary_layer.mynn_interval=2.0"]
const BR_RAD = ["physics.radiation.interval=3.0"]
# The 3-D cylinder (moist_compressible_RLR, 4 radial cells: 12 rings, ragged truncation) with
# the opt-in axis keys (src/mc_geometry.jl), warm physics.
const BR_RLR = vcat(BR_WARM, ["run.equation_set=moist_compressible_RLR", "grid.geometry=RLR",
                              "grid.boundaries=[0.0,24000.0]", "grid.num_cells=[4]",
                              "initial_conditions.temperature_bubble.xc=0.0"])
const BR_AXIS = ["numerics.wavenumber_cut=ring_zeros", "numerics.axis_regularity=true"]

# The 3-D Cartesian box (moist_compressible_RRR, 6 x 3 x 50 cells) with the FV condensate,
# warm physics; br_seed! (x-z) plus a y modulation of the cloud and a v.
const BR_RRR = vcat(BR_WARM, BR_FV, ["run.equation_set=moist_compressible_RRR", "grid.geometry=RRR",
                                     "grid.boundaries_j=[0.0,24000.0]", "grid.num_cells_j=[3]",
                                     "initial_conditions.temperature_bubble.yc=12000.0"])
function br_seed_rrr!(path::String, model)
    br_seed!(path, model)
    df = CSV.read(path, DataFrame)
    V = model.grid_params.vars
    cname = first(k for (k, v) in V if v == Scythe.mc_slot(V, "rho_c"))
    for g in 1:size(df, 1)
        x = df[g, "r"]; y = df[g, "l"]; z = df[g, "z"]
        a = 0.3 * cos(2pi * y / 24000.0 + 0.4)
        df[g, "v"] += 2.0 * sin(pi * y / 24000.0) * cos(pi * z / 25000.0) * (1 + 0.4 * sin(2pi * x / 48000.0))
        df[g, cname] *= 1 + a
    end
    CSV.write(path, df)
    return path
end

# The intended 3-D bubble physics on the box: ISHMAEL ice, MYNN, surface fluxes (the OWB
# defaults), DG condensate (the FV keys of BR_FV with dg_condensate), radiation off.
const BR_RRR_DG = vcat(BR_FV, ["physics.radiation.scheme=none", "numerics.water_transport=dg_condensate",
                               "run.equation_set=moist_compressible_RRR", "grid.geometry=RRR",
                               "grid.boundaries_j=[0.0,24000.0]", "grid.num_cells_j=[3]",
                               "initial_conditions.temperature_bubble.yc=12000.0"])

# br_seed! (which is axisymmetric on the cylinder: r stands for x) plus azimuthal structure,
# so the per-wavenumber fits the axis keys change are loaded: wavenumbers 1-3 in the flow
# and the cloud, and a tangential wind v.
function br_seed_rlr!(path::String, model)
    br_seed!(path, model)
    df = CSV.read(path, DataFrame)
    V = model.grid_params.vars
    cname = first(k for (k, v) in V if v == Scythe.mc_slot(V, "rho_c"))
    for g in 1:size(df, 1)
        r = df[g, "r"]; l = df[g, "l"]; z = df[g, "z"]
        a = 0.3 * cos(l) + 0.2 * sin(2l) + 0.1 * cos(3l - 0.4)
        df[g, "u"] += 2.0 * sin(pi * r / 24000.0) * cos(pi * z / 25000.0) * a + 1.5 * cos(l)
        df[g, "v"] += 2.0 * sin(pi * r / 24000.0) * cos(pi * z / 25000.0) * (1 + 0.4 * sin(l + 0.7)) -
                      1.5 * sin(l)
        df[g, "w"] += 1.0 * cos(pi * r / 24000.0) * sin(pi * z / 25000.0) * a
        df[g, cname] *= 1 + a
    end
    CSV.write(path, df)
    return path
end

# BR_ONLY=warm,icefv,... (development) runs a subset of the cases
br_on(n) = (s = get(ENV, "BR_ONLY", ""); isempty(s) || n in split(s, ","))

# The segment-k model of a chain, pointed at checkpoint `cp` (what `_run_segment` builds).
br_segment_model(cfg, k, cp) =
    build_model(cfg; segment = merge(Scythe.segment_plan(cfg)[k], (initial_conditions = [cp],)))

@testset "bitwise restarts" begin
    # BR_TMP=<dir> (development) keeps the runs there
    tmp = isempty(get(ENV, "BR_TMP", "")) ? mktempdir() : mkpath(ENV["BR_TMP"])

    br_on("warm") && @testset "warm O01-like spline path (walls, bhyp transforms)" begin
        ok, cont, _ = br_case("warm", BR_OWB, BR_WARM; fv = false, tmp)
        @test ok
        # Without the restart-state sidecar (a checkpoint written before bitwise restarts)
        # the chain still runs -- warm, from step 1, as before -- and is NOT the
        # uninterrupted run: the comparison above is not vacuous.
        cfgw = br_cfg(BR_OWB, joinpath(tmp, "warm_fallback"); segmented = true, extra = BR_WARM)
        segw = br_run!(cfgw; warm = true)
        println("Warm fallback (restart state moved aside), expected NOT bitwise:")
        @test !br_compare(cont, segw; fv = false, state = false)
        cp = Scythe.checkpoint_path(joinpath(segw, "seg_01"), BR_SEG)
        m = br_segment_model(cfgw, 2, cp)
        @test Scythe.restart_state_probe(m, calcTileSizes(createGrid(m.grid_params), 1)) === nothing
    end

    br_on("icefv") && @testset "ice + FV condensate + MYNN + surface fluxes" begin
        @test br_case("icefv", BR_RCE, vcat(BR_FV, ["physics.radiation.scheme=none"]);
                      fv = true, tmp)[1]
    end

    br_on("icefv_ref") && @testset "reference-coefficient SI path (state_dependent_si = false, si_water_slots = none)" begin
        # the shipped cases run the state-dependent SI (config default); this one exercises the
        # reference-coefficient table (si_ref_coef), rebuilt from the reference at createModelTile
        @test br_case("icefv_ref", BR_RCE,
                      vcat(BR_FV, ["physics.radiation.scheme=none", "numerics.state_dependent_si=false"]);
                      fv = true, tmp)[1]
    end

    br_on("rce") && @testset "full 2-D RCE physics: ice + FV + MYNN + all-sky diurnal RRTMGP (sun up)" begin
        # start_hour 12: the sun is up, so the shortwave and the per-step rescale follow the
        # solar clock, which a restart must continue from the run's origin
        ok, _, seg = br_case("rce", BR_RCE, vcat(BR_FV, BR_RAD, ["physics.radiation.start_hour=12.0"]);
                             fv = true, tmp)
        @test ok
        # the probe: a restart state is refused (warm) for another tiling or time step
        cfgr = br_cfg(BR_RCE, seg; segmented = true,
                      extra = vcat(BR_FV, BR_RAD, ["physics.radiation.start_hour=12.0"]))
        cp = Scythe.checkpoint_path(joinpath(seg, "seg_01"), BR_SEG)
        m = br_segment_model(cfgr, 2, cp)
        patch = createGrid(m.grid_params)
        pr = Scythe.restart_state_probe(m, calcTileSizes(patch, 1))
        @test pr !== nothing && pr.step == 13 && pr.start_hour == 12.0
        @test Scythe.restart_state_probe(m, calcTileSizes(patch, 2)) === nothing
        cfgt = br_cfg(BR_RCE, seg; segmented = true,
                      extra = vcat(BR_FV, BR_RAD, ["timestep.ts=0.25"]))
        mt = br_segment_model(cfgt, 2, cp)
        @test Scythe.restart_state_probe(mt, calcTileSizes(createGrid(mt.grid_params), 1)) === nothing
        # what the sidecar costs beside its checkpoint
        @printf("  checkpoint %.0f kB, FV sidecar %.0f kB, restart state %.0f kB\n",
                filesize(cp) / 1e3, filesize(Scythe.fvw_sidecar_path(cp)) / 1e3,
                filesize(Scythe.restart_state_path(cp)) / 1e3)
    end

    # on the default water transport (dg_condensate, the ring-wise grid): its FV sidecar is compared too
    br_on("rlr_axis") && @testset "RLR cylinder with the axis keys (wavenumber_cut = ring_zeros, axis_regularity)" begin
        ok, cont, seg = br_case("rlr_axis", BR_OWB, vcat(BR_RLR, BR_AXIS); fv = true, tmp,
                                seed! = br_seed_rlr!)
        @test ok
        T = BR_NSEG * BR_SEG
        # not vacuous: the keys change this run (the same chain uninterrupted without them)
        off = br_run!(br_cfg(BR_OWB, joinpath(tmp, "rlr_axis_off"); segmented = false,
                             extra = BR_RLR); seed! = br_seed_rlr!)
        g_on = load_grid(Scythe.checkpoint_path(joinpath(cont, "seg_01"), T))
        g_off = load_grid(Scythe.checkpoint_path(joinpath(off, "seg_01"), T))
        d = maximum(abs, g_on.physical[:, :, 1] .- g_off.physical[:, :, 1])
        @printf("  keys on vs off after %d steps: max|diff| %.3e\n", round(Int, T / 0.5), d)
        @test d > 0.0
        # the archive carries the setting; a restart under another one is refused
        @test Scythe.axis_keys_active(g_on.params) && !Scythe.axis_keys_active(g_off.params)
        cp = Scythe.checkpoint_path(joinpath(seg, "seg_01"), BR_SEG)
        for extra in (BR_RLR, vcat(BR_RLR, ["numerics.axis_regularity=true"]))
            m = br_segment_model(br_cfg(BR_OWB, seg; segmented = true, extra), 2, cp)
            err = try
                Scythe.load_initial_conditions!(createGrid(m.grid_params), m); ""
            catch e
                sprint(showerror, e)
            end
            @test occursin("axis treatment", err)
        end
        # ...and the reverse: a keys-off archive into a keyed run
        cpo = Scythe.checkpoint_path(joinpath(off, "seg_01"), BR_SEG)
        m = br_segment_model(br_cfg(BR_OWB, off; segmented = true, extra = vcat(BR_RLR, BR_AXIS)), 2, cpo)
        @test_throws ErrorException Scythe.load_initial_conditions!(createGrid(m.grid_params), m)
    end

    br_on("rrr_fv") && @testset "3-D box (RRR) + FV condensate" begin
        @test br_case("rrr_fv", BR_OWB, BR_RRR; fv = true, tmp, seed! = br_seed_rrr!)[1]
    end

    br_on("rrr_dg_mynn") && @testset "3-D box (RRR) + DG condensate + MYNN + surface fluxes + ice" begin
        ok, _, seg = br_case("rrr_dg_mynn", BR_OWB, BR_RRR_DG; fv = true, tmp, seed! = br_seed_rrr!)
        @test ok
        cp = Scythe.checkpoint_path(joinpath(seg, "seg_01"), BR_SEG)
        st = Scythe.restart_state_path(cp)
        d = Scythe.restart_state_load(st)
        # the master's part holds no array of the patch's points: no work space, and not the
        # carried state the FV sidecar beside it has
        fields = length(JLD2.load(Scythe.fvw_sidecar_path(cp), "rhod_prev"))
        @test all(v -> !(v isa AbstractArray) || length(v) < fields ÷ 4, values(d["master"]))
        # the tile's state is the tile's own file; without it the restart is warm and says so
        tf = Scythe.restart_state_tile_path(st, 1)
        @test !haskey(JLD2.load(st), "tiles") && isfile(tf)
        m = br_segment_model(br_cfg(BR_OWB, seg; segmented = true, extra = BR_RRR_DG), 2, cp)
        shapes = calcTileSizes(createGrid(m.grid_params), 1)
        @test Scythe.restart_state_probe(m, shapes) !== nothing
        mv(tf, tf * ".aside")
        @test Scythe.restart_state_probe(m, shapes) === nothing
        mv(tf * ".aside", tf)
        # a version-1 state (one file; it repeated work space and the FV sidecar's state)
        # continues bitwise: segment 2 again from the first checkpoint in that layout
        old = joinpath(tmp, "rrr_dg_mynn_v1"); mkpath(old)
        cp1 = joinpath(mkpath(joinpath(old, "from")), basename(cp))
        Base.Filesystem.cp(cp, cp1)
        Base.Filesystem.cp(Scythe.fvw_sidecar_path(cp), Scythe.fvw_sidecar_path(cp1))
        meta = Dict(k => v for (k, v) in d if !(k in ("version", "tiles", "master")))
        master = merge(d["master"], Dict{String,Any}("fvw.tmpy" => fill(NaN, 3, 3),
                       "fvw.work.Gy" => fill(NaN, 3, 3), "fvw.sh.state" => fill(NaN, 3, 3)))
        JLD2.jldsave(Scythe.restart_state_path(cp1); (Symbol(k) => v for (k, v) in meta)...,
                     version = 1, tiles = d["tiles"], master = master)
        mo = br_segment_model(br_cfg(BR_OWB, seg; segmented = true, extra = BR_RRR_DG), 2, cp1)
        mo = ModelParameters(; (f => getfield(mo, f) for f in fieldnames(ModelParameters))..., output_dir = old)
        br_integrate_inprocess(mo)
        new = Scythe.checkpoint_path(joinpath(seg, Scythe.segment_dirname(2)), BR_SEG)
        @test br_report("segment 2 from a version-1 state", br_state_diff(br_state(new),
            br_state(Scythe.checkpoint_path(old, BR_SEG))))
    end

    # The limited refit of the vapor slot (`numerics.vapor_refit`): its carried state is the solve of
    # the checkpoint's own B, so the restart is bitwise with nothing added to the checkpoint; a
    # checkpoint of the full refit starts a limited run, and the log says so.
    br_on("vapor_refit") && @testset "limited vapor refit (RiRk, RRR, RLR; from a full-refit checkpoint)" begin
        dg = vcat(BR_WARM, ["numerics.water_transport=dg_condensate"]); lim = ["numerics.vapor_refit=limited"]
        ok, cont, seg = br_case("vr_xz", BR_OWB, vcat(dg, lim); fv = true, tmp)
        @test ok
        full = br_run!(br_cfg(BR_OWB, joinpath(tmp, "vr_full"); segmented = false, extra = dg))
        T = BR_NSEG * BR_SEG
        @test load_grid(Scythe.checkpoint_path(joinpath(cont, "seg_01"), T)).physical !=
              load_grid(Scythe.checkpoint_path(joinpath(full, "seg_01"), T)).physical
        @test br_case("vr_rrr", BR_OWB, vcat(BR_RRR, lim); fv = true, tmp, seed! = br_seed_rrr!)[1]
        @test br_case("vr_rlr", BR_OWB, vcat(BR_RLR, lim); fv = true, tmp, seed! = br_seed_rlr!)[1]
        for (from, extra, says) in ((full, vcat(dg, lim), "under vapor_refit = full"),
                                    (cont, dg, "under vapor_refit = limited"), (cont, vcat(dg, lim), nothing))
            cp = Scythe.checkpoint_path(joinpath(from, "seg_01"), BR_SEG)
            m = br_segment_model(br_cfg(BR_OWB, seg; segmented = true, extra), 2, cp)
            note = Scythe.vapor_refit_restart_note(m.initial_conditions, m.options)
            @test says === nothing ? note === nothing : occursin(says, note)
        end
    end

    # The FV/DG transport sub-steps (`numerics.wt_substeps`): nothing new is carried across a
    # step (each step's m comes from that step's state; the flux accumulator is work space),
    # so a chain is bitwise the uninterrupted run at a fixed m > 1 and under auto. The auto case
    # also runs the filter per unit time (`numerics.l_q_reference_ts`, here 1 s at ts = 0.5 s).
    br_on("dg_sub") && @testset "DG condensate, transport sub-steps m = 2 and auto (+ filter per unit time)" begin
        dg = vcat(BR_WARM, ["numerics.water_transport=dg_condensate"])
        @test br_case("dg_sub2", BR_OWB, vcat(dg, ["numerics.wt_substeps=2"]); fv = true, tmp)[1]
        auto = vcat(dg, ["numerics.wt_substeps=auto", "numerics.wt_substeps_courant=0.01",
                         "numerics.wt_substeps_max=64", "numerics.l_q_reference_ts=1.0"])
        ok, cont, seg = br_case("dg_auto", BR_OWB, auto; fv = true, tmp)
        @test ok
        # not vacuous: the same run at m = 1 (auto's target above every step) differs
        one = br_run!(br_cfg(BR_OWB, joinpath(tmp, "dg_auto_one"); segmented = false,
                             extra = vcat(dg, ["numerics.l_q_reference_ts=1.0"])))
        T = BR_NSEG * BR_SEG
        ga = load_grid(Scythe.checkpoint_path(joinpath(cont, "seg_01"), T))
        g1 = load_grid(Scythe.checkpoint_path(joinpath(one, "seg_01"), T))
        @test ga.physical != g1.physical
        # the archive's applied filter: a restart under another one is allowed and said
        cp = Scythe.checkpoint_path(joinpath(seg, "seg_01"), BR_SEG)
        m = br_segment_model(br_cfg(BR_OWB, seg; segmented = true,
                                    extra = vcat(dg, ["numerics.l_q_reference_ts=off"])), 2, cp)
        logf = joinpath(tmp, "dg_auto_lq.log")
        open(logf, "w") do io
            redirect_stdout(io) do
                Scythe.load_initial_conditions!(createGrid(m.grid_params), m)
            end
        end
        @test occursin("DIFFERENT spline filter", read(logf, String))
        m2 = br_segment_model(br_cfg(BR_OWB, seg; segmented = true, extra = auto), 2, cp)
        open(logf, "w") do io
            redirect_stdout(io) do
                Scythe.load_initial_conditions!(createGrid(m2.grid_params), m2)
            end
        end
        @test !occursin("DIFFERENT spline filter", read(logf, String))
    end

    # Horizontal water mixing on the DG condensate (`wt_horizontal_diffusion!` in the patch
    # step): its K is published by the columns every step and its work space (`fvw.KH`,
    # `fvw.hd`) is in RESTART_SCRATCH, NaN-poisoned on the chain's restarts.
    br_on("dg_hmix") && @testset "DG condensate + Smagorinsky horizontal mixing of heat and water" begin
        hm = vcat(BR_WARM, ["numerics.water_transport=dg_condensate",
                            "physics.horizontal_mixing.scheme=smagorinsky",
                            "physics.horizontal_mixing.water=true"])
        @test br_case("dg_hmix", BR_OWB, hm; fv = true, tmp)[1]
    end

    # Smagorinsky water mixing on the SPLINE water (the weak-form leg,
    # src/horizontal_mixing_weak.jl): its fluxes are recomputed by the columns from state n
    # every step and applied in `calcTendency`, so it carries no history across a restart.
    br_on("spline_hmix") && @testset "spline water + Smagorinsky weak-form water mixing" begin
        hm = vcat(BR_WARM, ["numerics.water_transport=spline",
                            "physics.horizontal_mixing.scheme=smagorinsky",
                            "physics.horizontal_mixing.water=true"])
        @test br_case("spline_hmix", BR_OWB, hm; fv = false, tmp)[1]
    end

    # The same on the RLR cylinder (2026-12): the weak legs' ring Fourier channel and, with the
    # Smagorinsky scheme, the weak momentum leg; per-step work only, nothing carried.
    br_on("rlr_hmix") && @testset "RLR + Smagorinsky weak-form mixing of heat, water and momentum" begin
        hm = vcat(BR_RLR, ["numerics.water_transport=spline",
                           "physics.horizontal_mixing.scheme=smagorinsky",
                           "physics.horizontal_mixing.water=true"])
        @test br_case("rlr_hmix", BR_OWB, hm; fv = false, tmp, seed! = br_seed_rlr!)[1]
    end

    # The RLR cylinder on a CAPPED ring rule (`grid.max_ring_points = 16`: rings 3-12 of the
    # 12 hold 16 points and k ≤ 3) with the Smagorinsky weak legs: the chain is bitwise the
    # uninterrupted run, the checkpoint and the NetCDF record the cap, and a restart onto
    # another ring rule is refused (the spectral array has the same shape under any cap).
    br_on("rlr_cap") && @testset "RLR on a capped ring rule (max_ring_points = 16) + weak-form mixing" begin
        capx = vcat(BR_RLR, ["numerics.water_transport=spline",
                             "physics.horizontal_mixing.scheme=smagorinsky",
                             "physics.horizontal_mixing.water=true", "grid.max_ring_points=16"])
        ok, cont, seg = br_case("rlr_cap", BR_OWB, capx; fv = false, tmp, seed! = br_seed_rlr!)
        @test ok
        T = BR_NSEG * BR_SEG
        g = load_grid(Scythe.checkpoint_path(joinpath(cont, "seg_01"), T))
        @test g.params.max_ring_points == 16 && g.params.capped_ring_layout === :cell_stagger
        @test [g.jbasis.data[q, 1].params.yDim for q in 1:g.params.iDim] ==
              [min(4 + 4 * q, 16) for q in 1:g.params.iDim]
        @test all(isfinite, g.physical)
        Scythe.NCDatasets.NCDataset(joinpath(cont, "seg_01", "$(T).nc"), "r") do ds
            @test ds.attrib["max_ring_points"] == 16
            @test ds.attrib["capped_ring_layout"] == "cell_stagger"
        end
        # not vacuous: the uncapped run differs
        unc = br_run!(br_cfg(BR_OWB, joinpath(tmp, "rlr_cap_off"); segmented = true,
                             extra = capx[1:end-1]); seed! = br_seed_rlr!)
        Scythe.NCDatasets.NCDataset(joinpath(unc, "seg_01", "$(BR_SEG).nc"), "r") do ds
            @test !haskey(ds.attrib, "max_ring_points")
        end
        gc = load_grid(Scythe.checkpoint_path(joinpath(seg, "seg_01"), BR_SEG))
        gu = load_grid(Scythe.checkpoint_path(joinpath(unc, "seg_01"), BR_SEG))
        @test size(gu.spectral) == size(gc.spectral) && gu.spectral != gc.spectral
        # a restart onto another ring rule is refused, in both directions and for the layout
        cp = Scythe.checkpoint_path(joinpath(seg, "seg_01"), BR_SEG)
        cpu = Scythe.checkpoint_path(joinpath(unc, "seg_01"), BR_SEG)
        for (extra, c) in ((capx[1:end-1], cp), (vcat(capx, ["grid.max_ring_points=20"]), cp),
                           (vcat(capx, ["grid.capped_ring_layout=aligned"]), cp), (capx, cpu))
            m = br_segment_model(br_cfg(BR_OWB, seg; segmented = true, extra), 2, c)
            err = try
                Scythe.load_initial_conditions!(createGrid(m.grid_params), m); ""
            catch e
                sprint(showerror, e)
            end
            @test occursin("ring rule", err)
        end
    end

    br_on("tiled") && @testset "two workers, two threads each (tiled; the real integrate_model)" begin
        added = addprocs(2; exeflags = ["--project=$(Base.active_project())", "--threads=2"])
        try
            @everywhere added using Springsteel
            @everywhere added using Scythe
            ok, _, seg = br_case("tiled", BR_RCE, vcat(BR_FV, BR_RAD, ["physics.radiation.start_hour=12.0"]);
                                 fv = true, integrate = integrate_model, tmp)
            @test ok
        finally
            rmprocs(added)
        end
    end
end
