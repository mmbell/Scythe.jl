# test/test_condensate_energy_carry.jl -- options[:condensate_energy_carry] (numerics.condensate_energy_carry,
# src/condensate_energy_carry.jl): under an FV/DG condensate the slot "E_t" holds E_t − Σ_k c_k ρ_k and the
# condensate-proportional energy travels with the condensate.
#
# (1) where it is on, what is refused, the constants;
# (2) the refit moves no condensate energy: at a sharp cloud edge the fitted total energy changes by what the
#     same fit does without the cloud, to rounding, and T_energy − T_eos by the small remainder;
# (3) on every grid: every slot but E_t is bit for bit the run without it, the energy census closes no worse,
#     its rows are of the total energy, and the residual row is ∫(E_t − E_implied(T_eos));
# (4) checkpoints: a restart is bit for bit the uninterrupted run; a checkpoint written the other way is
#     converted on load, both directions, with the energy integral unchanged and the same forecast;
# (5) every output holds the total energy.

using Test
using Scythe
using Springsteel
using Printf
using Distributed
using Scythe: JLD2, CSV, DataFrame, NCDatasets

isdefined(@__MODULE__, :mec_run) || include("mass_energy_census_fixtures.jl")
isdefined(@__MODULE__, :rcn_run) || include("rlr_nest_driver_helpers.jl")
isdefined(@__MODULE__, :nwm_run!) || include("nest_water_mixing_helpers.jl")

const CEC_GEO = (:xz, :axisym, :rrr, :rlr)
const CEC_TMP = mktempdir()
cec_opts(on) = Dict{Symbol,Any}(:condensate_energy_carry => on)
# K_h for the heat and the water, so every energy ledger (sedimentation, vertical and horizontal mixing) runs
const CEC_HM = Dict{Symbol,Float64}(:Khdiff => 2000.0, :Khdiff_water => 2000.0)

# E_t of the state as every reader forms it, at the mish
function cec_total(A, model, cl, ci)
    V = model.grid_params.vars
    s(n) = view(A, :, V[n], 1)
    e = s("E_t") .+ cl .* (s("rho_c") .+ s("rho_r"))
    haskey(V, "rho_i1") && (e .+= ci .* (s("rho_i1") .+ s("rho_i2") .+ s("rho_i3")))
    return e
end

@testset "condensate energy carriage" begin
    @testset "(1) mode, constants, refusals" begin
        o(w, x...) = Dict{Symbol,Any}(:water_transport => w, x...)
        @test Scythe.condensate_energy_carry(o(:dg_condensate))
        @test Scythe.condensate_energy_carry(o(:fv_condensate))
        @test !Scythe.condensate_energy_carry(o(:spline))
        @test !Scythe.condensate_energy_carry(Dict{Symbol,Any}())
        @test !Scythe.condensate_energy_carry(o(:dg_condensate, :temperature => :energy))
        @test Scythe.condensate_energy_carry(o(:dg_condensate, :temperature => :energy, :condensate_energy_carry => true))
        @test !Scythe.condensate_energy_carry(o(:dg_condensate, :condensate_energy_carry => false))
        @test_throws ErrorException Scythe.condensate_energy_carry(o(:spline, :condensate_energy_carry => true))
        @test Scythe.cec_constants(o(:spline)) === (0.0, 0.0)
        cl, ci = Scythe.cec_constants(o(:dg_condensate))
        T0 = Springsteel.Thermodynamics.T_0
        @test cl == Cpv * T0 - L_v(T0) && ci == Cpv * T0 - Scythe.L_s(T0)
        # what is left on the splines per kilogram is C_l (T − T_0), C_i (T − T_0)
        for T in (200.0, 250.0, 300.0)
            @test (Cpv * T - L_v(T)) - cl ≈ Scythe.Cl * (T - T0) rtol = 1e-9
            @test (Cpv * T - Scythe.L_s(T)) - ci ≈ Scythe.Ci * (T - T0) rtol = 1e-9
        end
        @test :condensate_energy_carry in fieldnames(Scythe.Numerics)
        base = joinpath(pkgdir(Scythe), "simulations", "ocean_2D_rce", "scythe_config.toml")
        opt(x...) = build_model(load_config(base; set = String["output.dir=$(CEC_TMP)/cfg", x...])).options
        @test !haskey(opt(), :condensate_energy_carry) && Scythe.condensate_energy_carry(opt())
        @test opt("numerics.condensate_energy_carry=off")[:condensate_energy_carry] === false
        @test opt("numerics.condensate_energy_carry=on")[:condensate_energy_carry] === true
        @test_throws Exception opt("numerics.condensate_energy_carry=on", "numerics.water_transport=spline")
    end

    @testset "(2) the refit at a cloud edge, $(geo)" for geo in CEC_GEO
        split = Dict{Bool,Float64}()
        for on in (false, true)
            model, patch, pts, col = fvm_model(CEC_TMP, "edge_$(geo)_$(on)"; mode = :dg_condensate, ice = true,
                                               mec_geokw(geo)..., extra = cec_opts(on))
            V = model.grid_params.vars; kD = model.grid_params.kDim
            cl, ci = Scythe.cec_constants(model.options)
            # a block of cloud and one of ice with one-cell edges, in a column otherwise at rest
            rc = [6e3 < x < 15e3 && 2e3 < z < 4e3 ? 1.0e-3 : 0.0 for (x, z) in zip(pts[:, 1], pts[:, end])]
            ri = [6e3 < x < 15e3 && 6e3 < z < 8e3 ? 5.0e-4 : 0.0 for (x, z) in zip(pts[:, 1], pts[:, end])]
            T = [col.Tk[mod1(g, kD)] for g in axes(pts, 1)]
            fit(E, c, i) = begin
                patch.physical .= 0.0
                patch.physical[:, V["E_t"], 1] .= E
                patch.physical[:, V["rho_c"], 1] .= c
                patch.physical[:, V["rho_i1"], 1] .= i
                Scythe.cec_slot!(patch.physical, model)
                spectralTransform!(patch); gridTransform!(patch)
                patch.physical[:, V["rho_c"], 1] .= c           # the condensate is the FV state, not its fit
                patch.physical[:, V["rho_i1"], 1] .= i
                cec_total(patch.physical, model, cl, ci)
            end
            # the constant part: with the cloud and without it the fit differs by the cloud's energy
            cL, cI = Scythe.CEC_LIQUID, Scythe.CEC_ICE
            smooth = 1.0e3 .* sin.(pts[:, 1] ./ 7.0e3) .* cos.(pts[:, end] ./ 3.0e3)
            e0 = cL .* rc .+ cI .* ri
            d = fit(smooth .+ e0, rc, ri) .- fit(smooth, zero(rc), zero(ri)) .- e0
            if on
                @test maximum(abs, d) <= 1e-11 * maximum(abs, e0)
            else
                @test maximum(abs, d) > 0.1 * maximum(abs, e0)
            end
            # the whole of e_k: E_t in balance with the state before the fit; after it, T_energy − T_eos = ΔE_t/D
            z = pts[:, end]
            E = rc .* (Cpv .* T .- L_v.(T) .+ gravity .* z) .+ ri .* (Cpv .* T .- Scythe.L_s.(T) .+ gravity .* z)
            D = [col.rho_d[mod1(g, kD)] * (Scythe.Cvd + Scythe.Rd) for g in axes(pts, 1)]
            split[on] = maximum(abs, (fit(E, rc, ri) .- E) ./ D)
        end
        @printf("  cloud edge %-6s: max |T_energy - T_eos| made by one refit: %.3f K without, %.3f K with the carriage\n",
                geo, split[false], split[true])
        @test split[true] < 0.15 * split[false]
    end

    @testset "(3) $(geo), $(arm)" for geo in CEC_GEO, arm in (:fall, :mixed)
        kw = arm === :fall ? (; ice = true) : (; ice = true, mynn = true, sfc = true, ppx = CEC_HM)
        nsteps = 10
        run(on) = begin
            model, patch, pts, col = fvm_model(CEC_TMP, "run_$(geo)_$(arm)_$(on)"; mode = :dg_condensate,
                                               mec_geokw(geo)..., kw..., extra = cec_opts(on))
            raw = mec_seed!(patch, pts, model, col; geo, lowrain = 5.0e-4)
            seen = Ref{Any}(nothing)          # the state the last record read
            pre = function (t, j, mt)
                seen[] = copy(mt.tile.physical)
                geo === :rlr && Scythe.hmix_weak_prepass!(mt)
                t == 1 ? Scythe._ecen_baseline!(mt) : Scythe.census_record!(mt, (t - 1) * model.ts, 1)
            end
            out, fp, mts = fvm_run(model, patch, 1, nsteps; raw, pre)
            rec = Scythe.census_take!(mts[1])
            st = Scythe.CensusDomain()
            R = [Scythe.census_domain_step!(st, rec[:, k]) for k in axes(rec, 2)]
            (; model, out, fp, mt = mts[1], A = seen[], R = R[2:end], R0 = R[1])
        end
        a = run(false); b = run(true)
        V = a.model.grid_params.vars
        for (n, s) in V
            n == "E_t" && continue
            @test a.out.spectral[:, s] == b.out.spectral[:, s]
            @test a.out.physical[:, s, :] == b.out.physical[:, s, :]
        end
        @test a.fp.sh.state == b.fp.sh.state
        # the same total energy, integrated: at the start and after every step
        E(r) = [x.E for x in r.R]
        scale = maximum(maximum(abs(x.d_E), init = 0.0) for x in (a.R[1], b.R[1]))
        @test a.R0.E ≈ b.R0.E rtol = 1e-13
        ground(r) = [x.src[Scythe.ECEN_A_FVSED] for x in r.R]
        @test ground(a) ≈ ground(b) rtol = 1e-10
        @test any(<(0.0), ground(b)) || any(>(0.0), ground(b))
        w(r) = maximum(abs(x.E_budget) / abs(x.E) for x in r.R)
        @printf("  %-6s %-5s: worst energy budget per step, relative: %.2e without, %.2e with; ground %.3e of %.3e\n",
                geo, arm, w(a), w(b), sum(ground(b)), b.R0.E)
        @test w(b) <= max(1.5 * w(a), 1.0e-13)
        # the residual row, written out here
        eb = b.mt.ebudget
        for r in (a, b)
            cl, ci = Scythe.cec_constants(r.model.options)
            A = r.A; kD = eb.kDim
            Et = cec_total(A, r.model, cl, ci)
            s = 0.0
            for g in axes(A, 1)
                k = mod1(g, kD); x(n) = A[g, V[n], 1]
                p = x("p") + eb.pbar[k]; rd = x("rho_d") + eb.rho_dbar[k]; rv = x("rho_v") + eb.rho_vbar[k]
                rl = x("rho_c") + x("rho_r"); ri = x("rho_i1") + x("rho_i2") + x("rho_i3")
                Tk = p / (rd * Scythe.Rd + rv * Rv)
                m = 0.5 * (x("u")^2 + x("w")^2 + (haskey(V, "v") ? x("v")^2 : 0.0)) + gravity * eb.z[k]
                imp = rd * Scythe.Cvd * Tk + rv * Scythe.Cvv * Tk + rl * (Cpv * Tk - L_v(Tk)) +
                      ri * (Cpv * Tk - Scythe.L_s(Tk)) + (rd + rv + rl + ri) * m
                s += eb.wnom[(g - 1) ÷ kD + 1] * eb.wz[k] * (Et[g] + eb.E_tbar[k] - imp)
            end
            @test r.R[end].R_int ≈ s atol = 1e-9 * abs(r.R[end].E)
            @test r.R[end].d_R_cum ≈ r.R[end].R_int - r.R0.R_int
            @test occursin("energy residual: int R=", Scythe.census_domain_line(r.R[end]))
        end
    end

    # ── (4), (5): the segment driver, in process ─────────────────────────────────────────
    base = joinpath(pkgdir(Scythe), "simulations", "ocean_2D_rce", "scythe_config.toml")
    cfg(root, seg, x...) = load_config(base; set = String["output.dir=$root", "grid.boundaries=[0.0,48000.0]",
        "grid.num_cells=[6]", "grid.z_top=25000.0", "grid.num_cells_k=50", "run.integration_time=8.0",
        "run.segment_length=$(seg)", "output.interval=4.0", "output.restart_interval=4.0",
        "physics.radiation.scheme=none", x...])
    function inproc(model)
        w = [Scythe.myid()]
        patch = initialize_model(model, w)
        wait(Scythe.save_at(w[1], :patch, patch))
        ctx = Scythe.netcdf_output_context(patch, model)
        run_model(patch, model, w; ctx = ctx)
        finalize_model(patch, model; ctx = ctx, workerids = w)
        return nothing
    end
    function seed!(path, model)
        df = CSV.read(path, DataFrame)
        for g in 1:size(df, 1)
            x = df[g, "r"]; z = df[g, "z"]; T = 300.0 - 0.0065 * z
            rc = 1.0e-3 * exp(-((z - 2000.0) / 600.0)^2); rr = 1.0e-3 * exp(-((z - 3000.0) / 700.0)^2 - ((x - 2.0e4) / 6.0e3)^2)
            qi = 3.0e-4 * exp(-((z - 7000.0) / 800.0)^2)
            df[g, "rho_c"] += rc; df[g, "rho_r"] += rr; df[g, "n_r"] += rr / 1.0e-7
            df[g, "rho_i1"] += qi; df[g, "n_i1"] += qi / 1.0e-10; df[g, "a_i1"] += qi / 1800.0; df[g, "c_i1"] += qi / 1800.0
            df[g, "E_t"] += (rc + rr) * (Cpv * T - L_v(T) + gravity * z) + qi * (Cpv * T - Scythe.L_s(T) + gravity * z)
            df[g, "w"] += 2.0 * sin(2pi * x / 48000.0) * sin(pi * z / 25000.0)
        end
        CSV.write(path, df)
    end
    # segment n runs under `modes[n]`; `warm`: the state sidecar moved aside before segment 2
    function chain!(tag, modes; warm = false)
        root = joinpath(CEC_TMP, tag); seg = length(modes) == 1 ? 0.0 : 4.0
        c(m) = cfg(root, seg, "numerics.condensate_energy_carry=$(m)")
        mkpath(root)
        s1 = merge(Scythe.segment_plan(c(modes[1]))[1], (initial_conditions = Scythe.initial_ics_paths(c(modes[1]), root, 1),))
        m1 = build_model(c(modes[1]); segment = s1)
        initialize_case!(c(modes[1]), m1)
        seed!(joinpath(root, "ics.csv"), m1)
        for (n, m) in enumerate(modes)
            if n == 2 && warm
                f = joinpath(root, Scythe.segment_dirname(1), "4.0_state.jld2"); mv(f, f * ".aside")
            end
            open(joinpath(root, "log_$(n).txt"), "w") do io
                redirect_stdio(() -> Scythe._run_segment(c(m), n, ExecutionEnv(); integrate = inproc); stdout = io, stderr = io)
            end
        end
        dir(n) = joinpath(root, Scythe.segment_dirname(n))
        n = length(modes); t = n == 1 ? "8.0" : "4.0"
        return (; dir, log = read(joinpath(root, "log_$(n).txt"), String), last = JLD2.load(joinpath(dir(n), "$(t).jld2")), grid = Scythe.load_grid(joinpath(dir(n), "$(t).jld2")),
                fv = JLD2.load(joinpath(dir(n), "$(t)_fvw.jld2")), nc = joinpath(dir(n), "$(t).nc"),
                census = [Scythe.read_census(dir(i)) for i in 1:n])
    end
    @testset "(4) checkpoints" begin
        one = chain!("one", ["on"]); two = chain!("two", ["on", "on"])
        key = "condensate_energy_carry"
        @test one.last[key] == [Scythe.CEC_LIQUID, Scythe.CEC_ICE] && one.fv[key] == one.last[key]
        @test one.grid.spectral == two.grid.spectral && one.grid.physical == two.grid.physical
        @test one.fv["state"] == two.fv["state"]
        offs = chain!("offoff", ["off", "off"]; warm = true)
        @test !haskey(offs.last, key) && !haskey(offs.fv, key)
        V = one.grid.params.vars; ie = V["E_t"]; others = [s for (n, s) in V if n != "E_t"]
        # (the uninterrupted `off` run: every other slot is the `on` run's)
        off1 = chain!("off1", ["off"])
        @test off1.grid.spectral[:, others] == one.grid.spectral[:, others] && off1.fv["state"] == one.fv["state"]
        for (tag, modes) in (("old_new", ["off", "auto"]), ("new_old", ["on", "off"]))
            r = chain!(tag, modes)
            # converted, and warm: the forecast is the warm restart's
            @test r.grid.spectral[:, others] == offs.grid.spectral[:, others]
            @test r.fv["state"] == offs.fv["state"]
            @test haskey(r.last, key) == (modes[2] == "auto")
            @test occursin("converted to", r.log) && occursin("WARM, NOT bitwise", r.log)
            # the energy integral carries over the boundary, and is the other convention's
            jump = r.census[2].E_int[1] / r.census[1].E_int[end] - 1
            @printf("  %s: energy integral across the restart %.2e relative; end of run against off/off %.2e\n",
                    tag, jump, r.census[2].E_int[end] / offs.census[2].E_int[end] - 1)
            @test abs(jump) < 1e-9
            @test r.census[2].E_int[end] ≈ offs.census[2].E_int[end] rtol = 1e-7
        end
        # (5) the outputs: total energy in the comprehensive file, whatever the slot holds; the gap no larger
        E(p) = NCDatasets.NCDataset(ds -> Float64.(ds["E_t"][:]), p)
        gap(p) = NCDatasets.NCDataset(ds -> (ds.attrib["T_split_max_abs"], ds.attrib["condensate_energy_carry"]), p)
        ea, eb = E(off1.nc), E(one.nc)
        # (the slot alone would be off by the whole condensate energy, a ratio of 1; what is left is the fit of
        # the 600 m layers against the sub-cell means the FV condensate is written with: 0.27)
        cq = NCDatasets.NCDataset(ds -> maximum(abs, Scythe.CEC_LIQUID .* Float64.(ds["rho_c"][:] .+ ds["rho_r"][:]) .+
            Scythe.CEC_ICE .* Float64.(ds["rho_i1"][:] .+ ds["rho_i2"][:] .+ ds["rho_i3"][:])), one.nc)
        println("  output E_t, on against off: max difference $(maximum(abs, ea .- eb)) of condensate energy $(cq) J/m3")
        @test maximum(abs, ea .- eb) < 0.5 * cq
        @test gap(one.nc)[2] == 1 && gap(off1.nc)[2] == 0
        println("  output max |T_energy - T_eos|: $(gap(off1.nc)[1]) K without, $(gap(one.nc)[1]) K with")
        @test gap(one.nc)[1] < gap(off1.nc)[1]
    end
    @testset "(5) the writers of the slots as they are" begin
        for on in (false, true)
            model, patch, pts, col = fvm_model(CEC_TMP, "wr$(on)"; mode = :dg_condensate, ice = true, extra = cec_opts(on))
            fvm_seed!(patch, pts, model, col)
            cl, ci = Scythe.cec_constants(model.options); ie = model.grid_params.vars["E_t"]
            sp = copy(patch.spectral); ph = copy(patch.physical)
            tot = cec_total(patch.physical, model, cl, ci)
            seen = Scythe.cec_with_total(() -> copy(patch.physical[:, ie, 1]), patch, model)
            @test seen ≈ tot rtol = 1e-14
            @test on == (seen != ph[:, ie, 1])
            @test patch.spectral == sp && patch.physical == ph
        end
    end

    # ── (6) nests: the register, the water mixing across the interface and the bookings ───
    @testset "(6) nests" begin
        added = addprocs(2; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
        @everywhere added using Springsteel, Scythe
        nk(on) = ["numerics.nest_interface_bookings=conservative", "numerics.condensate_energy_carry=$(on ? "on" : "off")"]
        final(i) = (p = Scythe.get_val_from(workers()[i], :(patch)); (p.params.vars, p.spectral, p.physical))
        worst(c) = maximum(abs, c.E_budget) / maximum(abs, c.E_int)
        try
            for case in (:xz, :axi, :rlr)
                r = map((false, true)) do on
                    if case === :rlr
                        o = rcn_run(joinpath(CEC_TMP, "nest_rlr_$(on)"), "pair 2:1"; wpp = [1, 1], extra = vcat(NWR_CONST, nk(on)))
                        (; dirs = o.dirs(1), st = [final(1), final(2)])
                    else
                        root = nwm_run!(nwm_cfg(case, mktempdir(), 40.0; out = 10.0,
                                                extra = vcat(NWM_CONST, ["physics.microphysics.ice=ishmael"], nk(on))); cloud = true)
                        nwm_books_close(root)
                        (; dirs = Scythe.segment_patch_dirs(root, 1, 2), st = [final(1), final(2)])
                    end
                end
                @testset "$(case): patch $(i)" for i in 1:2
                    a, b = r[1].st[i], r[2].st[i]
                    for (n, s) in a[1]
                        n == "E_t" && continue
                        @test a[2][:, s] == b[2][:, s] && a[3][:, s, :] == b[3][:, s, :]
                    end
                    @test a[2][:, a[1]["E_t"]] != b[2][:, b[1]["E_t"]]
                end
                ca, cb = Scythe.read_census.(getfield.(r, :dirs))
                println("  nest $(case): worst energy budget, relative: $(worst(ca)) without, $(worst(cb)) with; " *
                        "int R $(ca.R_int[end]) without, $(cb.R_int[end]) with, of $(cb.E_int[end])")
                # the same change of the energy; the start differs by c_k times the initial fit's mass error at
                # the interface (the FV condensate starts from the file's values, a total E_t slot from their fit)
                @test cb.E_int .- cb.E_int[1] ≈ ca.E_int .- ca.E_int[1] atol = 1e-9 * abs(ca.E_int[1])
                @test cb.E_int[1] ≈ ca.E_int[1] rtol = 1e-6
                @test worst(cb) <= max(1.5 * worst(ca), 1e-13)
                @test all(isfinite, cb.R_int)
            end
        finally
            rmprocs(added)
        end
    end
end
