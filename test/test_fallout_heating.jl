# test/test_fallout_heating.jl -- the heat of the condensate falling relative to the air
# (options[:fallout_heating], physics.microphysics.fallout_heating; on by default with the FV/DG
# condensate; src/fallout_heating.jl):
#     Qdot = -sum_k F_k d/dz (C_k T + g z + v^2/2),  F_k the upward-positive sedimentation flux,
# into p (R_m/C_vt) and Q_ss (the saturation chain rule); E_t has it already.
#
# (1) the option and the config key: on with FV/DG, off and refused with spline water;
# (2) the ledger identity: in every cell the E_t ledger is the falling mass at the cell's own
#     specific energy plus the heat, to rounding;
# (3) one step on every grid (x-z, axisymmetric, RRR, RLR; warm and ice): the option moves p and
#     Q_ss and nothing else, dp = (R_m/C_vt) Q, and the energy (p, rho) implies gains exactly Q;
# (4) a column of rain at rest: the heat is the analytic one, and E_t - E_implied, which the
#     step opens by Q without the option, stays closed with it;
# (5) absent key = true and != false on every grid, one and two tiles;
# (6) tiles, the tile-local remote transport and a nest: remote == shared bitwise with it on;
# (7) checkpoints record it, and a restart under the other setting is logged.

using Test
using Scythe
using Printf
using Distributed

isdefined(@__MODULE__, :fvm_model) || include("fvw_model_fixtures.jl")
import Springsteel.Thermodynamics: Cl, Ci, Cvd, Cvv, L_s

const FH_CASES = ((tag = "xz", kw = (;), ice = false), (tag = "xz_ice", kw = (;), ice = true),
                  (tag = "axisym_ice", kw = (; axisym = true), ice = true),
                  (tag = "rrr", kw = (; rrr = true), ice = false),
                  (tag = "rlr_ice", kw = (; rlr = true), ice = true))
fh_seedkw(kw) = merge(kw, haskey(kw, :axisym) || haskey(kw, :rlr) ? (; xr = 2000.0) : (;))
FHD(x...) = Dict{Symbol,Any}(x...)

# `nsteps` of a case with `extra` options; a deterministic start (the same bits for every arm)
function fh_run(tmp, c, tag, extra; nsteps = 1, ntiles = 1, seed = (;), modkw = (;), record = nothing,
                pre = nothing)
    model, patch, pts, col = fvm_model(tmp, c.tag * tag; mode = :dg_condensate, ice = c.ice,
                                       ts = 0.25, extra, c.kw..., modkw...)
    raw = fvm_seed!(patch, pts, model, col; fh_seedkw(c.kw)..., seed...)
    out, fp, mts = fvm_run(model, patch, ntiles, nsteps; raw, record, pre)
    return (; model, out, fp, mts, col, pts)
end

fh_vars(r) = r.model.grid_params.vars
fh_heat(fp) = fp.sh.out[:, Scythe.FVW_OUT_HEAT]

@testset "heat of the fallout in p and Q_ss (options[:fallout_heating])" begin
    tmp = mktempdir()

    @testset "(1) the option" begin
        @test haskey(Scythe.KNOWN_OPTION_KEYS, :fallout_heating)
        o(wt, x...) = FHD(:water_transport => wt, x...)
        @test all(Scythe.fallout_heating_on(o(wt)) for wt in (:dg_condensate, :fv_condensate, :dg, :fv))
        @test !Scythe.fallout_heating_on(FHD()) && !Scythe.fallout_heating_on(o(:spline))
        @test !Scythe.fallout_heating_on(o(:dg_condensate, :fallout_heating => false))
        @test !Scythe.fallout_heating_on(o(:spline, :fallout_heating => false))
        @test_throws ErrorException Scythe.fallout_heating_on(o(:spline, :fallout_heating => true))
        @test Scythe.fvw_nout(o(:dg_condensate)) == 3 &&
              Scythe.fvw_nout(o(:dg_condensate, :fallout_heating => false)) == 2
        model, patch, pts, col = fvm_model(tmp, "spl"; fv = false, extra = FHD(:fallout_heating => true))
        fvm_seed!(patch, pts, model, col)
        @test_throws ErrorException createModelTile(patch, patch, model,
            sparse(Int64[], Int64[], Float64[], size(patch.spectral)...))
        # the config key: "auto" writes no option and resolves with the water transport
        @test Scythe.Microphysics().fallout_heating === :auto
        @test Scythe.OWNED_OPTION_KEYS[:fallout_heating] == "physics.microphysics.fallout_heating"
        key = "physics.microphysics.fallout_heating"
        for case in ("ocean_warm_bubble", "ocean_2D_rce", "tc_axisym", "ocean_warm_bubble_3d")
            toml = joinpath(pkgdir(Scythe), "simulations", case, "scythe_config.toml")
            function opt(set...)
                m = build_model(load_config(toml; set = ["output.dir=$(tmp)", set...]))
                return (m isa NestedModelParameters ? m.base : m).options
            end
            @test !haskey(opt(), :fallout_heating) && Scythe.fallout_heating_on(opt())
            @test opt("$(key)=off")[:fallout_heating] === false
            @test opt("$(key)=on")[:fallout_heating] === true
            @test !Scythe.fallout_heating_on(opt("numerics.water_transport=spline"))
            @test_throws Exception opt("$(key)=on", "numerics.water_transport=spline")
            @test_throws Exception opt("extra.options.fallout_heating=false")
        end
    end

    @testset "(2) the E_t ledger = mass at the cell's own energy + heat" begin
        r = fh_run(tmp, FH_CASES[2], "_led", FHD(:fallout_heating => true))
        fp = r.fp; kD = fp.kDim; hz = fp.work.grid.az.h; dt = r.model.ts
        E = fp.sh.out[:, 1]; Q = fh_heat(fp); M = zeros(length(E))
        for m in 1:fp.nmom
            fp.ecol[m] == 0 && continue
            F = fp.work.Fsed[m]
            for i in 1:fp.iDim, k in 1:kD
                M[(i-1)*kD+k] += dt * (F[k+1, i] - F[k, i]) / hz[k] * fp.sh.cap[(i-1)*kD+k, fp.ecol[m]]
            end
        end
        @test maximum(abs, Q) > 0.0
        @test maximum(abs, E .- (M .+ Q)) < 1e-12 * maximum(abs, E)
        @test all(iszero, Q[kD:kD:end])            # nothing falls into the top cell
    end

    @testset "(3) one step, $(c.tag): p and Q_ss only, the implied energy gains Q" for c in FH_CASES
        on = fh_run(tmp, c, "_on", FHD(:fallout_heating => true, :energy_budget => true))
        off = fh_run(tmp, c, "_off", FHD(:fallout_heating => false, :energy_budget => true))
        V = fh_vars(on); a = on.mts[1].var_np1; b = off.mts[1].var_np1
        Q = fh_heat(on.fp)
        @test maximum(abs, Q) > 0.0
        for (nm, s) in V
            nm in ("p", "Q_ss") ? (@test a[:, s] != b[:, s]) : (@test isequal(a[:, s], b[:, s]))
        end
        @test on.fp.sh.out[:, 1:2] == off.fp.sh.out
        eb = on.mts[1].ebudget; kD = on.model.grid_params.kDim
        R(A, g) = Scythe._eb_point_RX(eb, A, g, 1, mod1(g, kD))[1]
        dR = [R(b, g) - R(a, g) for g in axes(a, 1)]
        err = maximum(abs, dR .- Q) / maximum(abs, Q)
        @printf("  %-10s max|Q| %.3e J/m3 per step; implied energy gained - Q: %.1e (relative)\n", c.tag,
                maximum(abs, Q), err)
        # E_t is O(1e5) J/m^3 and Q O(1): the bound is the rounding of the difference
        @test err < 1e-6
    end

    @testset "(4) a column of rain at rest" begin
        c = FH_CASES[1]
        still = (; wamp = 0.0, uamp = 0.0, amp = 0.0, ramp = 1.0e-3)
        mk = (; condensation = false)
        ref = fh_run(tmp, c, "_c1", FHD(:fallout_heating => true, :energy_budget => true); seed = still, modkw = mk)
        off = fh_run(tmp, c, "_c0", FHD(:fallout_heating => false, :energy_budget => true); seed = still, modkw = mk)
        fp = ref.fp; kD = fp.kDim; g = fp.work.grid; dt = ref.model.ts; hz = g.az.h
        # the analytic heat, P (C_l dT/dz + g), P the seeded rain times its fall speed and T the
        # model temperature of the column
        V = fh_vars(ref); ir = findfirst(==("rho_r"), fp.names); eb = ref.mts[1].ebudget
        Q = reshape(fh_heat(fp), kD, :); ic = argmax(vec(sum(abs, Q; dims = 1)))
        rows = (ic - 1) * kD .+ (1:kD)
        z = ref.pts[rows, end]; A = ref.mts[1].var_np1
        T = [Scythe.eos_temperature(A[q, V["p"]] + eb.pbar[k], A[q, V["rho_d"]] + eb.rho_dbar[k],
                                    Scythe.recover_rho_v(A[q, eb.irv], eb.nu_vbar[k], eb.vtr, eb.vmu)) for (k, q) in enumerate(rows)]
        Tz = [(T[min(k+1, kD)] - T[max(k-1, 1)]) / (z[min(k+1, kD)] - z[max(k-1, 1)]) for k in 1:kD]
        P = fp.sh.post[rows, ir] .* fp.sh.cap[rows, fp.wcol[ir]]           # downward flux
        qa = P .* ((Cl .* Tz) .+ gravity)
        num = sum(Q[:, ic] .* hz) / dt; ana = sum(qa .* hz)
        @printf("  column heat %.3f W/m2, analytic int P (C_l T_z + g) dz %.3f; rain path %.1f (kg/m2/s) m; per kg and m %.2f J\n",
                num, ana, sum(P .* hz), ana / sum(P .* hz))
        @test ana < 0 && abs(num / ana - 1) < 0.05
        # by spline cell (three transport cells: the heat of a face lands in the cell below it)
        cellmean(q) = [sum(q[j:j+2] .* hz[j:j+2]) / sum(hz[j:j+2]) for j in 1:3:kD]
        @printf("  largest cell-mean difference from the analytic profile %.3f of its maximum\n",
                maximum(abs, cellmean(Q[:, ic] ./ dt) .- cellmean(qa)) / maximum(abs, cellmean(qa)))
        @test maximum(abs, cellmean(Q[:, ic] ./ dt) .- cellmean(qa)) < 0.15 * maximum(abs, cellmean(qa))
        # and with the transport's own fluxes: Kirchhoff, C_l dT + g dz between the two levels
        Pf = fp.work.Fsed[ir][:, ic]
        qf = [Pf[k+1] * (Cl * (T[k+1] - T[k]) + gravity * (z[k+1] - z[k])) / hz[k] for k in 1:(kD-1)]
        @test maximum(abs, Q[1:(kD-1), ic] ./ dt .- qf) < 5e-3 * maximum(abs, qf)

        # the split over the transport step alone: the state before it is the state after it with the
        # water and the E_t ledger taken back
        # (what is left is the capture at state n against the state n+1: first order in ts)
        function split(r, off)
            fp = r.fp; eb = r.mts[1].ebudget; after = r.mts[1].var_np1; before = copy(after)
            for m in 1:fp.nmom
                before[:, fp.slots[m]] .= fp.sh.post[:, m]
            end
            before[:, V["E_t"]] .-= fp.sh.out[:, 1]
            if size(fp.sh.out, 2) > 2                      # p before the heat: the arm without it
                before[:, V["p"]] .= off.mts[1].var_np1[:, V["p"]]
            end
            return [Scythe._eb_point_RX(eb, after, q, 1, mod1(q, kD))[1] -
                    Scythe._eb_point_RX(eb, before, q, 1, mod1(q, kD))[1] for q in axes(after, 1)]
        end
        s1 = split(ref, off); s0 = split(off, off); qmax = maximum(abs, Q)
        @printf("  split opened by the transport step: %.2e of the heat without the option, %.2e with it\n",
                maximum(abs, s0) / qmax, maximum(abs, s1) / qmax)
        @test maximum(abs, s0 .- vec(Q)) < 0.04 * qmax
        e1 = maximum(abs, s1) / qmax
        @test e1 < 0.04
        mh = (; condensation = false, ts = 0.125)
        rh = fh_run(tmp, c, "_h1", FHD(:fallout_heating => true, :energy_budget => true); seed = still, modkw = mh)
        oh = fh_run(tmp, c, "_h0", FHD(:fallout_heating => false, :energy_budget => true); seed = still, modkw = mh)
        @test maximum(abs, split(rh, oh)) / maximum(abs, fh_heat(rh.fp)) < 0.6 * e1

        # a minute of fall: the domain's E_t - E_implied against the heat
        N = 240; w = fvm_weights(ref.model, ref.out)
        intR(eb, A) = sum(w[q] * Scythe._eb_point_RX(eb, A, q, 1, mod1(q, kD))[1] for q in axes(A, 1))
        dR = Dict{Bool,Float64}(); heat = 0.0
        for on in (true, false)
            acc = Ref(0.0); r0 = Ref(0.0)
            r = fh_run(tmp, c, "_l$(on)", FHD(:fallout_heating => on, :energy_budget => true); seed = still,
                       modkw = mk, nsteps = N,
                       pre = (t, j, mt) -> (t == 1 && (r0[] = intR(mt.ebudget, mt.tile.physical[:, :, 1]))),
                       record = (t, s, f) -> (on && (acc[] += sum(w .* fh_heat(f)))))
            dR[on] = intR(r.mts[1].ebudget, r.mts[1].var_np1) - r0[]
            on && (heat = acc[])
        end
        @printf("  %d steps: domain E_t - E_implied changed by %.4f of the heat without the option, %.4f with it\n",
                N, dR[false] / heat, dR[true] / heat)
        @test abs(dR[false] / heat - 1) < 0.1
        @test abs(dR[true] / heat) < 0.1
    end

    @testset "(5) absent = true, bitwise, $(c.tag); one and two tiles" for c in FH_CASES
        a = fh_run(tmp, c, "_abs", FHD(); nsteps = 4)
        b = fh_run(tmp, c, "_fal", FHD(:fallout_heating => false); nsteps = 4)
        @test size(a.fp.sh.out, 2) == 3 && size(b.fp.sh.out, 2) == 2
        t1 = fh_run(tmp, c, "_t1", FHD(:fallout_heating => true); nsteps = 4)
        t2 = fh_run(tmp, c, "_t2", FHD(:fallout_heating => true); nsteps = 4, ntiles = 2)
        @test isequal(t1.out.physical, a.out.physical) && isequal(t1.fp.sh.state, a.fp.sh.state)
        @test !isequal(t1.out.physical, b.out.physical)
        ip = fh_vars(a)["p"]
        @test maximum(abs, t1.out.physical[:, ip, 1] .- t2.out.physical[:, ip, 1]) <
              1e-6 * maximum(abs, t1.out.physical[:, ip, 1] .- b.out.physical[:, ip, 1]) + 1e-8
    end

    # rain put into the initial condition files (0.5 g/kg-class shaft across the interface)
    function fh_rain!(paths)
        for p in paths
            L = readlines(p); h = split(L[1], ',')
            ix = 1; iz = findfirst(==("z"), h); ir = findfirst(==("rho_r"), h); in_ = findfirst(==("n_r"), h)
            open(p, "w") do io
                println(io, L[1])
                for l in L[2:end]
                    f = split(l, ',')
                    d = hypot((parse(Float64, f[ix]) - 40.0e3) / 25.0e3, (parse(Float64, f[iz]) - 3.0e3) / 2.5e3)
                    rr = d < 1.0 ? 1.0e-3 * cos(pi * d / 2)^2 : 0.0
                    f[ir] = string(rr)
                    in_ === nothing || (f[in_] = string(rr / 5.0e-7))
                    println(io, join(f, ','))
                end
            end
        end
    end
    added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        common = ["run.integration_time=10.0", "run.segment_length=0.0", "output.interval=10.0",
                  "output.restart_interval=10.0", "grid.z_top=15000.0", "grid.num_cells_k=10",
                  "physics.radiation.scheme=none", "physics.microphysics.ice=none",
                  "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
                  "numerics.water_transport=dg_condensate", "timestep.ts=0.5"]
        owb = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
        tc = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
        function arm(case, name, transport, on)
            root = joinpath(tmp, "$(case)_$(name)")
            set = vcat(["output.dir=$root"], common, on === nothing ? String[] : ["physics.microphysics.fallout_heating=$(on)"],
                case == "xz" ? ["grid.boundaries=[0.0,80.0e3]", "grid.num_cells=[12]",
                                "initial_conditions.temperature_bubble.xc=36.0e3",
                                "initial_conditions.temperature_bubble.xr=12.0e3"] :
                               ["grid.boundaries=[0.0,40.0e3,80.0e3]", "grid.num_cells=[8,4]",
                                "initial_conditions.balanced_vortex.r_m=20.0e3",
                                "initial_conditions.balanced_vortex.r_0=70.0e3"])
            np = case == "xz" ? 1 : 2
            cfg = load_config(case == "xz" ? owb : tc; set)
            mkpath(root)
            seg1 = merge(Scythe.segment_plan(cfg)[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, np),))
            redirect_stdout(() -> initialize_case!(cfg, build_model(cfg; segment = seg1)), devnull)
            fh_rain!(seg1.initial_conditions)
            if np == 1
                Scythe._run_segment(cfg, 1, ExecutionEnv();
                    integrate = m -> integrate_model(m; workerids = added[1:2], spectral_transport = transport))
                gs = added[1:1]
            else
                Scythe._run_segment(cfg, 1, ExecutionEnv(workers_per_patch = [2, 1], worker_threads = 1);
                    integrate = m -> integrate_nested_model(m; spectral_transport = transport))
                gs = [added[1], added[3]]
            end
            return [(copy(Scythe.get_val_from(g, :(patch.spectral))), copy(Scythe.get_val_from(g, :(patch.physical)))) for g in gs]
        end
        @testset "(6) remote == shared with the option on and off; absent = on ($(case))" for case in ("xz", "axisym_nest")
            sh = arm(case, "sh", :auto, nothing); rm = arm(case, "rm", :remote, "on")
            no = arm(case, "no", :auto, "off"); fa = arm(case, "fa", :remote, "off")
            for i in eachindex(sh)
                @test all(isfinite, sh[i][1])
                @test rm[i] == sh[i]
                @test fa[i] == no[i]
                @test sh[i][1] != no[i][1]
            end
        end

        @testset "(7) checkpoints: recorded, and a changed setting is logged" begin
            # from the checkpoint of the on / off run at t = 10 s, 10 s more under each setting
            function restart(from, on)
                root = joinpath(tmp, "xz_$(from)")
                ck = only(filter(endswith("10.0.jld2"), [joinpath(d, f) for (d, _, fs) in walkdir(root) for f in fs]))
                recorded = Scythe.JLD2.jldopen(f -> haskey(f, "fallout_heating"), ck, "r")
                out = mktempdir()
                cfg = load_config(owb; set = vcat(["output.dir=$out"], common,
                    ["physics.microphysics.fallout_heating=$(on)", "grid.boundaries=[0.0,80.0e3]", "grid.num_cells=[12]"]))
                seg = merge(Scythe.segment_plan(cfg)[1], (initial_conditions = Scythe.initial_ics_paths(cfg, out, 1),))
                redirect_stdout(() -> initialize_case!(cfg, build_model(cfg; segment = seg)), devnull)
                model = build_model(cfg; segment = merge(seg, (initial_conditions = [ck],)))
                redirect_stdout(() -> integrate_model(model; workerids = added[1:2]), devnull)
                # (the restart is logged by the first worker, into the run's scythe_out.log)
                return recorded, read(joinpath(model.output_dir, "scythe_out.log"), String)
            end
            for (from, on, rec) in (("sh", "auto", true), ("sh", "off", true), ("no", "auto", false), ("no", "off", false))
                recorded, log = restart(from, on)
                same = (from == "sh") == (on == "auto")
                @test recorded == rec
                @test occursin("Scythe: BITWISE restart from", log)
                @test occursin("NOT a continuation of the archived run", log) == !same
            end
        end
    finally
        rmprocs(added)
    end
end
