# test/test_sponge_wind_target.jl -- the Rayleigh sponge relaxing the horizontal wind toward the
# run's initial wind profile (options[:sponge_wind_target] = :initial, config
# physics.sponge.wind_target; src/sponge_wind.jl).
#
#   1. the option: values, the refusal on the cylinders, the setup checks, the config key;
#   2. the target: the horizontal quadrature mean of the initial u, v at each level;
#   3. OFF is bitwise: the key absent == :zero == the code before the option (89d2b73);
#   4. the tendencies and the energy at a point: E_t follows the kinetic energy exactly;
#   5. a horizontally uniform sheared wind is kept under :initial and decays under :zero;
#   6. a perturbation about the target decays as exp(tau(z) t) with the sponge's own tau(z);
#   7. the total-energy census closes, its sponge row and the target's share of it are the applied
#      work; one tile and two;
#   8. the sponge, and the driver's column with it, allocate nothing.
#
# The restart chain and the worker runs are test_sponge_wind_restart.jl.

using Test
using Printf
using Random

include("mass_energy_census_fixtures.jl")

const SWT_ON = Dict{Symbol,Any}(:sponge_wind_target => :initial)
const SWT_PP = Dict{Symbol,Float64}(:alpha => 0.05, :z_damp => 6000.0)

swt_model(tmp, tag, geo; extra = Dict{Symbol,Any}(), kw...) =
    fvm_model(tmp, tag; fv = false, precipitation = false, condensation = false,
              mec_geokw(geo)..., ppx = copy(SWT_PP), extra = copy(extra), kw...)

# a smooth sheared profile, flat at the ground and the lid (the grid's Neumann walls hold it)
swt_U(z) = 2.0 - 6.0 * cos(pi * z / FVM_ZTOP)
swt_V(z) = 4.0 * cos(pi * z / FVM_ZTOP)

# u = U(z) + du(x, z), v likewise (RRR), and the kinetic energy they carry into E_t; every
# thermodynamic field the resting reference
function swt_seed!(patch, pts, model, col; du = 0.0, dv = 0.0)
    V = model.grid_params.vars
    kDim = model.grid_params.kDim
    patch.physical .= 0.0
    for g in 1:size(patch.physical, 1)
        k = mod1(g, kDim); z = pts[g, end]
        u = swt_U(z) + du
        v = haskey(V, "v") ? swt_V(z) + dv : 0.0
        patch.physical[g, V["u"], 1] = u
        haskey(V, "v") && (patch.physical[g, V["v"], 1] = v)
        patch.physical[g, V["E_t"], 1] = 0.5 * (col.rho_d[k] + col.rho_v[k]) * (u^2 + v^2)
    end
    spectralTransform!(patch)
    gridTransform!(patch)
    return patch
end

swt_col(patch, model, name) = patch.physical[1:model.grid_params.kDim, model.grid_params.vars[name], 1]

@testset "sponge wind target" begin
    tmp = mktempdir()

    @testset "the option, the refusals and the config key" begin
        S = Scythe
        @test S.sponge_wind_target_mode(Dict{Symbol,Any}()) === :zero
        @test S.sponge_wind_target_mode(Dict{Symbol,Any}(:sponge_wind_target => :zero)) === :zero
        @test S.sponge_wind_target_mode(SWT_ON) === :initial
        @test_throws ErrorException S.sponge_wind_target_mode(Dict{Symbol,Any}(:sponge_wind_target => :mean))
        # the cylinders are refused, by name, wherever the model can enter
        for geo in (:axisym, :rlr)
            model, patch, pts, col = swt_model(tmp, "refuse_$(geo)", geo; extra = SWT_ON)
            err = try S.sponge_wind_target_setup!(model, patch); "" catch e; sprint(showerror, e) end
            @test occursin("sponge_wind_target", err) && occursin(model.equation_set, err)
            @test_throws ErrorException createModelTile(patch, patch, model, sparse([1], [1], [1.0]))
        end
        # a tile without a captured target is an error, not a sponge toward something else
        model, patch, pts, col = swt_model(tmp, "nocapture", :xz; extra = SWT_ON)
        @test_throws ErrorException createModelTile(patch, patch, model, sparse([1], [1], [1.0]))
        # the config key: "zero" by default, not written to the canonical text, not an option key
        base = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
        c0 = load_config(base; set = ["output.dir=$(tmp)"])
        cz = load_config(base; set = ["output.dir=$(tmp)", "physics.sponge.wind_target=zero"])
        ci = load_config(base; set = ["output.dir=$(tmp)", "physics.sponge.wind_target=initial"])
        @test c0.physics.sponge.wind_target === :zero
        @test S.config_hash(c0) == S.config_hash(cz) != S.config_hash(ci)
        @test !haskey(S.to_dict(c0)["physics"]["sponge"], "wind_target")
        @test S.to_dict(ci)["physics"]["sponge"]["wind_target"] == "initial"
        @test !haskey(build_model(c0).options, :sponge_wind_target)
        @test build_model(ci).options[:sponge_wind_target] === :initial
        p = joinpath(tmp, "back.toml"); write_config(ci, p)
        @test load_config(p).physics.sponge.wind_target === :initial
        @test_throws ErrorException load_config(base; set = ["physics.sponge.wind_target=mean"])
        @test S.OWNED_OPTION_KEYS[:sponge_wind_target] == "physics.sponge.wind_target"
        tc = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
        err = try
            build_model(load_config(tc; set = ["output.dir=$(tmp)", "physics.sponge.wind_target=initial"])); ""
        catch e; sprint(showerror, e) end
        @test occursin("physics.sponge.wind_target", err)
    end

    @testset "the target is the horizontal mean of the initial wind: $(geo)" for geo in (:xz, :rrr)
        model, patch, pts, col = swt_model(tmp, "mean_$(geo)", geo; extra = SWT_ON, periodic = true)
        V = model.grid_params.vars; kDim = model.grid_params.kDim
        # periodic modulations: their quadrature mean is 0, their plain point mean is not (Gauss
        # points are not equally spaced), plus the profile
        patch.physical .= 0.0
        for g in axes(patch.physical, 1)
            x = pts[g, 1]; z = pts[g, end]
            y = geo === :rrr ? pts[g, 2] : 0.0
            m = 3.0 * cos(2pi * x / FVM_SPAN + 0.3) * (geo === :rrr ? 1 + cos(2pi * y / FVM_SPAN_J + 0.2) : 1.0)
            patch.physical[g, V["u"], 1] = swt_U(z) + m
            geo === :rrr && (patch.physical[g, V["v"], 1] = swt_V(z) + m)
        end
        Scythe.sponge_wind_target_setup!(model, patch)
        t = Scythe.sponge_wind_profile(model)
        z = pts[1:kDim, end]
        @test t.z == z
        @test maximum(abs, t.U .- swt_U.(z)) < 2.0e-3
        @test maximum(abs, t.V .- (geo === :rrr ? swt_V.(z) : zero(z))) < 2.0e-3
        w = fvm_weights(model, patch)
        ex = [sum(w[g] * patch.physical[g, V["u"], 1] for g in k:kDim:length(w)) /
              sum(w[g] for g in k:kDim:length(w)) for k in 1:kDim]
        @test maximum(abs, t.U .- ex) < 1.0e-12
    end

    @testset "OFF is bitwise: absent == :zero == the code before the option ($(geo))" for geo in (:xz, :rrr)
        a = mec_run(tmp, "off_a_$(geo)", geo, :sponge)
        b = mec_run(tmp, "off_b_$(geo)", geo, :sponge; extra = Dict{Symbol,Any}(:sponge_wind_target => :zero))
        @test a.out.spectral == b.out.spectral && a.out.physical == b.out.physical
        # every slot of the final state, value and derivatives, recorded at 89d2b73 with this
        # construction (test_mass_energy_census.jl's `(geo, :sponge)` goldens, the same numbers)
        # JULIA 1.13.6 (2027-01-01): re-seeded with no code change. A bitwise value holds for one Julia
        # version and architecture (here macOS aarch64; 1.12.5 before); the fields moved by rounding.
        golden = Dict(:xz => (0x00000000001614ede3625ed0badbfecf, 0x000000003e85c62dbc83037d7d52fc9d),
                      :rrr => (0x0000000003c53aab1adbc2d6e2a82162, 0x000000301525d76a7ae8dab01ea0fcc8))
        @test mec_checksums(a) == golden[geo]
        @test [r.E_budget for r in a.R] == [r.E_budget for r in b.R]
        @test all(r -> r.sponge_wind_forcing === nothing, a.R)
    end

    @testset "tendencies and energy at every point: $(geo)" for geo in (:xz, :rrr)
        model, patch, pts, col = swt_model(tmp, "tend_$(geo)", geo; extra = SWT_ON, periodic = true)
        V = model.grid_params.vars; kDim = model.grid_params.kDim
        rng = Xoshiro(7)
        z = Float64.(pts[1:kDim, end])
        t = Scythe.SpongeWindTarget(z, 10.0 .* randn(rng, kDim), 10.0 .* randn(rng, kDim))
        P = patch.physical; P .= 0.0
        for n in ("u", "v", "w"); haskey(V, n) && (P[:, V[n], 1] .= 10.0 .* randn(rng, size(P, 1))); end
        rho = 1.2 .* exp.(-z ./ 8000.0)
        D = zeros(size(P, 1), size(P, 2)); cs = kDim + 1          # the second column
        Scythe.mc_sponge_target!(D, P, V, cs, t, 0.05, 6000.0, z, rho)
        r = cs:(cs + kDim - 1)
        tau = Scythe.Rayleigh_damping.(0.05, z, 6000.0, z[end])
        u = P[r, V["u"], 1]; w = P[r, V["w"], 1]
        v = haskey(V, "v") ? P[r, V["v"], 1] : zeros(kDim)
        @test D[r, V["u"]] ≈ tau .* (u .- t.U) rtol = 1e-14
        @test D[r, V["w"]] ≈ tau .* w rtol = 1e-14
        haskey(V, "v") && @test D[r, V["v"]] ≈ tau .* (v .- t.V) rtol = 1e-14
        dv = haskey(V, "v") ? D[r, V["v"]] : zeros(kDim)
        # E_t takes the kinetic energy's change, rho_t (u du/dt + v dv/dt + w dw/dt)
        @test D[r, V["E_t"]] ≈ rho .* (u .* D[r, V["u"]] .+ v .* dv .+ w .* D[r, V["w"]]) rtol = 1e-13
        # nothing else, no other column, nothing below z_damp
        moved = [V[n] for n in ("u", "v", "w", "E_t") if haskey(V, n)]
        @test all(iszero, D[:, setdiff(axes(D, 2), moved)])
        @test all(iszero, D[setdiff(axes(D, 1), r), :])
        @test all(iszero, D[r[z .<= 6000.0], :])
        # a zero target is the zero sponge
        D0 = zero(D); Dz = zero(D)
        Scythe.mc_sponge_target!(D0, P, V, cs, Scythe.SpongeWindTarget(z, zeros(kDim), zeros(kDim)),
                                 0.05, 6000.0, z, rho)
        geom = geo === :rrr ? Scythe.MCCartesianRRR() : Scythe.MCCartesianXZ()
        Scythe.mc_sponge!(Dz, geom, cs, 0.05, 6000.0, z, u, w, (; f = v), rho, 0.5 .* (u .^ 2 .+ v .^ 2 .+ w .^ 2))
        @test D0 ≈ Dz rtol = 1e-13
        # on the target there is no tendency at all, exactly
        P[r, V["u"], 1] .= t.U; P[r, V["w"], 1] .= 0.0
        haskey(V, "v") && (P[r, V["v"], 1] .= t.V)
        D .= 0.0
        Scythe.mc_sponge_target!(D, P, V, cs, t, 0.05, 6000.0, z, rho)
        @test all(iszero, D)
        @test (@allocated Scythe.mc_sponge_target!(D, P, V, cs, t, 0.05, 6000.0, z, rho)) == 0
    end

    @testset "the driver's column allocates nothing with the target on: $(geo)" for geo in (:xz, :rrr)
        model, patch, pts, col = swt_model(tmp, "alloc_$(geo)", geo; extra = SWT_ON, periodic = true)
        swt_seed!(patch, pts, model, col; du = 1.0)
        Scythe.sponge_wind_target_setup!(model, patch)
        mt = createModelTile(patch, calcTileSizes(patch, 1)[1], model,
                             sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2)))
        mt.tile.physical .= patch.physical
        step! = geo === :rrr ? Scythe.moist_compressible_RRR : Scythe.moist_compressible_XZ
        kDim = model.grid_params.kDim
        step!(mt, 1, kDim, 2)
        @test (@allocations step!(mt, 1, kDim, 2)) == 0
    end

    # one run of `n` steps from u = U(z) + du; `du` enters after the target is captured
    function wind_run(geo, tag, mode, n; du = 0.0, dv = 0.0)
        extra = mode === :initial ? SWT_ON : Dict{Symbol,Any}()
        model, patch, pts, col = swt_model(tmp, tag, geo; extra, periodic = true)
        swt_seed!(patch, pts, model, col)
        Scythe.sponge_wind_target_setup!(model, patch)
        (du == 0.0 && dv == 0.0) || swt_seed!(patch, pts, model, col; du, dv)
        z = Float64.(pts[1:model.grid_params.kDim, end])
        u0 = swt_col(patch, model, "u")
        v0 = geo === :rrr ? swt_col(patch, model, "v") : zero(u0)
        out, _, _ = fvm_run(model, patch, 1, n)
        iw = model.grid_params.vars["w"]
        return (; z, u0, v0, u = swt_col(out, model, "u"),
                v = geo === :rrr ? swt_col(out, model, "v") : zero(u0),
                w = maximum(abs, out.physical[:, iw, 1]), T = n * model.ts)
    end

    @testset "a uniform sheared wind: kept with :initial, lost with :zero ($(geo))" for
            (geo, n) in ((:xz, 300), (:rrr, 60))
        a = wind_run(geo, "keep_$(geo)", :initial, n)
        b = wind_run(geo, "lose_$(geo)", :zero, n)
        top = a.z .> 6000.0
        da = maximum(abs, (a.u .- a.u0)); db = maximum(abs, (b.u .- b.u0)[top])
        @printf("  uniform shear %-3s, %d steps: max|du| initial %.2e, zero %.2e m/s; max|w| %.2e, %.2e m/s\n",
                geo, n, da, db, a.w, b.w)
        @test da < 1.0e-3
        @test maximum(abs, a.v .- a.v0) < 1.0e-3
        @test db > 1.0
        # :zero decays at tau(z). Over 20 s: later the vertical l_q filter smooths the shear the
        # decay leaves at the sponge's bottom (after 300 steps 0.43 m/s off exp(tau t) at l_q = 2,
        # 0.09 at l_q = 1, at z = 6250 m)
        c = wind_run(geo, "rate_$(geo)", :zero, 40)
        tau = Scythe.Rayleigh_damping.(0.05, c.z, 6000.0, c.z[end])
        @test maximum(abs, (c.u .- c.u0 .* exp.(tau .* c.T))[top]) < 0.03 * maximum(abs, c.u0)
    end

    @testset "a perturbation about the target decays as exp(tau t) ($(geo))" for
            (geo, n) in ((:xz, 40), (:rrr, 40))
        d = 1.5
        a = wind_run(geo, "decay_$(geo)", :initial, n; du = d, dv = -d)
        t = wind_run(geo, "decay_ref_$(geo)", :initial, 1)      # its u0 is the target
        tau = Scythe.Rayleigh_damping.(0.05, a.z, 6000.0, a.z[end])
        eu = maximum(abs, (a.u .- t.u0) .- d .* exp.(tau .* a.T))
        @printf("  decay %-3s over %.0f s: max error of u - U_s against exp(tau t): %.2e of %.1f m/s\n",
                geo, a.T, eu, d)
        @test eu < 0.02 * d
        geo === :rrr && @test maximum(abs, (a.v .- t.v0) .+ d .* exp.(tau .* a.T)) < 0.02 * d
    end

    # `lag` = -1.5: the wind lags the target (positive aloft), so the sponge puts energy in;
    # +1.5: it leads it, and the sponge takes energy out
    @testset "the energy census closes: $(geo), $(nt) tile(s), u - U_s = $(lag)" for (geo, nt, lag) in
            ((:xz, 1, -1.5), (:xz, 1, 1.5), (:xz, 2, -1.5), (:rrr, 1, -1.5))
        # the census fixture's flow (u - U_s and w nonzero in the sponge) on a mean wind
        function census_run(tag, extra, lag)
            model, patch, pts, col = swt_model(tmp, tag, geo; extra, periodic = true)
            mec_seed!(patch, pts, model, col; geo)
            V = model.grid_params.vars; kDim = model.grid_params.kDim
            for g in axes(patch.physical, 1)
                k = mod1(g, kDim); z = pts[g, end]
                u = patch.physical[g, V["u"], 1]; un = u + swt_U(z)
                patch.physical[g, V["u"], 1] = un
                patch.physical[g, V["E_t"], 1] += 0.5 * (col.rho_d[k] + col.rho_v[k]) * (un^2 - u^2)
            end
            spectralTransform!(patch); gridTransform!(patch)
            Scythe.sponge_wind_target_setup!(model, patch)
            # then the whole wind 1.5 m/s off the target
            for g in axes(patch.physical, 1)
                k = mod1(g, kDim)
                u = patch.physical[g, V["u"], 1]
                patch.physical[g, V["u"], 1] = u + lag
                patch.physical[g, V["E_t"], 1] += 0.5 * (col.rho_d[k] + col.rho_v[k]) * ((u + lag)^2 - u^2)
            end
            spectralTransform!(patch); gridTransform!(patch)
            pre = (t, j, mt) -> t == 1 ? Scythe._ecen_baseline!(mt) :
                                         Scythe.census_record!(mt, (t - 1) * model.ts, 1)
            _, _, mts = fvm_run(model, patch, nt, 12; pre)
            recs = [Scythe.census_take!(mt) for mt in mts]
            st = Scythe.CensusDomain()
            R = [Scythe.census_domain_step!(st, Scythe.census_combine([Vector(q[:, k]) for q in recs]); ntiles = nt)
                 for k in 1:size(recs[1], 2)]
            return R[2:end], mts
        end
        eb = Dict{Symbol,Any}(:energy_budget => true)
        off, mt0 = census_run("cen_off_$(geo)_$(nt)_$(lag)", eb, lag)
        on, mts = census_run("cen_on_$(geo)_$(nt)_$(lag)", merge(SWT_ON, eb), lag)
        rel(R) = maximum(abs(r.E_budget) / abs(r.E) for r in R)
        is = findfirst(==("sponge"), Scythe.ECEN_SRC_NAMES)
        sp = [r.src[is] for r in on]; fo = [r.sponge_wind_forcing for r in on]
        @printf("  census %-3s %d tile(s): rel budget off %.2e, on %.2e; per step sponge %.3e, of which target %.3e (off: %.3e) J\n",
                geo, nt, rel(off), rel(on), sp[end], fo[end], off[end].src[is])
        # the target's share has the sign of the push, and here it is the larger part
        @test all(sign.(fo) .== -sign(lag)) && all(sign.(sp) .== -sign(lag))
        # to the tolerance it closes with the option off
        @test rel(on) <= max(10.0 * rel(off), 1.0e-14)
        @test maximum(abs(r.E_budget) for r in on) <=
              max(10.0 * maximum(abs(r.E_budget) for r in off), 1.0e-6 * maximum(abs, sp))
        # what is left without the target's share is the damping of the departure, a sink
        @test all(sp .- fo .< 0.0)
        # the budget is of the total row: the share is not booked twice
        @test all(r -> r.src_total == sum(r.src), on)
        @test all(r -> r.sponge_wind_forcing === nothing, off)
        # the log line and the file name the share, only with the option
        @test occursin("wind target", Scythe.census_domain_line(on[end]))
        @test !occursin("wind target", Scythe.census_domain_line(off[end]))
        d = mkpath(joinpath(tmp, "cen_nc_$(geo)_$(nt)_$(lag)"))
        for r in on
            Scythe.write_census_netcdf((; output_dir = d, equation_set = "x"), r)
        end
        @test Scythe.read_census(d).sponge_wind_forcing == fo
        # the per-operator budget (energy against the state's own energy): what the sponge stage
        # leaves is a small part of its work, as without the option (measured 5e-4 to 2e-3 of it)
        stage(m) = only(r for r in Scythe.energy_budget_rows([Scythe.energy_budget_snapshot!(mt) for mt in m])
                        if r.stage == "explicit:sponge").dR_dt_Wm2
        W = sum(sum(mt.ebudget.wnom) for mt in mts); T = length(on) * mts[1].model.ts
        flux(R) = sum(abs(r.src[is]) for r in R) / W / T
        qo = abs(stage(mt0)) / flux(off); qn = abs(stage(mts)) / flux(on)
        @printf("    residual of the sponge stage per unit of its work: off %.2e, on %.2e\n", qo, qn)
        @test qn < 5.0e-3 && qo < 5.0e-3
    end
end
