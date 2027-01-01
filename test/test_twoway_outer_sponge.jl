# test_twoway_outer_sponge.jl -- the opt-in outer sponge of Twoway_PV_mixing (closed-domain option).
#
# The sponge (physical_params :sponge_width, :sponge_tau, :sponge_radius; see the set's docstring)
# relaxes, inside the zone R_s - L < r <= R_s with the ramp s(r) = sin²(π/2 (r - R_s + L)/L):
#   u  (every azimuthal wavenumber) toward 0,
#   h, v  (wavenumbers k >= 1 only: the ring mean is left alone) toward 0,
# at the rate s(r)/tau, integrated exactly (exponential Adams-Bashforth, `etd_step_weights`), and
# tapers the S1 mass-sink coupling by (1 - s(r)) (:sponge_S1_taper, default 1). Because the h
# damping has zero ring mean, the sponge creates or destroys no free-layer mass; because k = 0 of
# h and v is untouched, an axisymmetric vortex with u = 0 is not relaxed.
#
# What is tested:
#   1. parameter validation (refused at createModelTile);
#   2. OFF is bitwise: absent keys == :sponge_width = 0, and == the pre-sponge code (15a1fec) over
#      300 steps (a recorded checksum; exact on the platform it was recorded on, 1e-12 elsewhere);
#   3. the sponge's own mass change (h with sponge - h without, same state and history) is zero to
#      rounding, S1 = 0, radial weight on; and the ring means of h and v are untouched;
#   4. an axisymmetric balanced state (u = 0) gets a ZERO sponge increment in h, u, v;
#   5. pure relaxation is exact and stable for tau down to (and below) one time step;
#   6. a gravity-wave pulse is absorbed: reflected energy against the closed wall without a sponge;
#   7. the tendency stays allocation-free with the sponge on.

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using SHA
using Printf

const TWS_VARS = ["h", "u", "v", "ub", "vb", "wb"]
# state columns by NAME (this file's grids are built with vars = TWS_VARS in this order)
const TWS = (; (Symbol(v) => i for (i, v) in enumerate(TWS_VARS))...)

function tws_model(; num_cells = 16, iMax = 3.0e5, S1 = 1.0e-5, closed = false, i_weight = :none,
                   notch = true, sponge = Dict{Symbol,Float64}(), ts = 3.0, axisreg = false)
    CB = Springsteel.CubicBSpline
    extra = notch ? (; fourier_filter = Dict("default" => Springsteel.SpectralFilter(notch = [1]))) : (;)
    axisreg && (extra = merge(extra, (; axis_regularity = Dict{String,Symbol}("h" => :scalar,
        "wb" => :scalar, "u" => :vector, "v" => :vector, "ub" => :vector, "vb" => :vector))))
    wallu = closed ? CB.R1T0 : CB.R1T1
    gp = SpringsteelGridParameters(; geometry = "RL", iMin = 0.0, iMax = iMax,
        num_cells = num_cells, i_weight = i_weight,
        BCL = Dict("h" => CB.R1T1, "u" => CB.R1T0, "v" => CB.R1T0, "ub" => CB.R1T0,
                   "vb" => CB.R1T0, "wb" => CB.R1T1),
        BCR = Dict("h" => CB.R0, "u" => wallu, "v" => CB.R0, "ub" => wallu,
                   "vb" => CB.R0, "wb" => CB.R0),
        vars = Dict(v => i for (i, v) in enumerate(TWS_VARS)), extra...)
    pp = merge(Dict(:g => 9.81, :Ls_free => 500.0, :Ls_bl => 2000.0, :K_min_free => 0.0,
              :K_min_bl => 1000.0, :Cd => 2.4e-3, :Hfree => 2000.0, :Hb => 1000.0,
              :f => 5.0e-5, :S1 => S1), sponge)
    return ModelParameters(ts = ts, integration_time = 30.0, output_interval = 30.0,
        equation_set = "Twoway_PV_mixing", initial_conditions = "", grid_params = gp,
        physical_params = pp,
        options = Dict{Symbol,Any}(:semiimplicit => false, :exact_reference_state => false))
end

# A vortex with azimuthal wavenumbers 2-3 in h and the winds (amplitude `asym`), reaching the wall
function tws_patch(model; asym = 1.0)
    patch = createGrid(model.grid_params)
    pts = getGridpoints(patch)
    V = model.grid_params.vars
    for g in 1:size(pts, 1)
        r = pts[g, 1]; l = pts[g, 2]
        vt = 30.0 * (r / 50.0e3) * exp(1.0 - r / 50.0e3) + 1.5e6 * r / (r^2 + 1.0e10)
        az = 1.0 + asym * (0.08 * sin(2l + 0.3) + 0.05 * cos(3l - 1.0))
        patch.physical[g, V["h"], 1] = -60.0 * exp(-(r / 80.0e3)^2) * az
        patch.physical[g, V["u"], 1] = -0.05 * vt * az
        patch.physical[g, V["v"], 1] = vt * az
        patch.physical[g, V["ub"], 1] = -0.15 * vt * az
        patch.physical[g, V["vb"], 1] = 0.8 * vt * az
    end
    spectralTransform!(patch)
    gridTransform!(patch)
    return patch
end

# The model's own cylindrical quadrature weight of every RL mish point: W_r r (2π / N_ring)
function tws_weights(patch)
    isb = patch.ibasis.data[1, 1]
    _, qw = CubicBSpline._quadrature_rule(isb.params.mubar, isb.params.quadrature)
    rm = isb.mishPoints
    W = Float64[]
    for i in eachindex(rm)
        n = patch.jbasis.data[i, 1].params.yDim
        append!(W, fill(qw[mod1(i, isb.params.mubar)] * isb.params.DX * rm[i] * (2π / n), n))
    end
    return W
end

function tws_tile(model, patch)
    tiles = calcTileSizes(patch, 1)
    shared = SharedArray{Float64}(size(patch.spectral)); shared .= patch.spectral
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mt = createModelTile(patch, tiles[1], model, firstMap)
    splineTransform!(shared, patch, mt.tile)
    return mt, shared
end

# One tile, the model loop's order; `hook(mt, t)` runs after the dynamics, before the refit
function tws_run!(mt, shared, patch, nsteps; hook = (mt, t) -> nothing, t0 = 0)
    for t in (t0 + 1):(t0 + nsteps)
        shared .= 0.0
        tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
        Scythe.advance_column(mt, -1, t)
        hook(mt, t)
        Scythe.calcTendency(mt)
        halo = Scythe.extract_halo_values(mt.tile)
        Scythe.write_tile_to_shared!(shared, mt.tile, mt.patch_b_iDim)
        Scythe.accumulate_at_map!(shared, mt.haloSendMap, halo)
        splineTransform!(shared, patch, mt.tile)
    end
    shared .= 0.0
    tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
    return mt
end

tws_state_sha(mt) = bytes2hex(sha256(reinterpret(UInt8, vec(copy(mt.tile.spectral)))))

# ring index ranges of a tile (consecutive points of one radius)
function tws_rings(r)
    rings = UnitRange{Int}[]; s = 1
    for p in 2:length(r)
        r[p] != r[s] && (push!(rings, s:(p-1)); s = p)
    end
    push!(rings, s:length(r))
    return rings
end

const TWS_SPONGE = Dict(:sponge_width => 1.2e5, :sponge_tau => 600.0, :sponge_radius => 3.0e5)

@testset "Twoway_PV_mixing outer sponge" begin

    @testset "parameter validation" begin
        p = createGrid(tws_model().grid_params)
        mk(d) = createModelTile(p, p, tws_model(sponge = d), spzeros(1, 1))
        @test mk(Dict{Symbol,Float64}()) isa Scythe.ModelTile          # off: no keys
        @test mk(Dict(:sponge_width => 0.0)) isa Scythe.ModelTile      # off: width 0
        @test mk(TWS_SPONGE) isa Scythe.ModelTile
        @test_throws ErrorException mk(Dict(:sponge_width => -1.0))
        @test_throws ErrorException mk(Dict(:sponge_width => 6.0e4))                      # no tau, radius
        @test_throws ErrorException mk(Dict(:sponge_width => 6.0e4, :sponge_tau => 900.0)) # no radius
        @test_throws ErrorException mk(merge(TWS_SPONGE, Dict(:sponge_tau => 0.0)))
        @test_throws ErrorException mk(merge(TWS_SPONGE, Dict(:sponge_tau => Inf)))
        @test_throws ErrorException mk(merge(TWS_SPONGE, Dict(:sponge_width => 4.0e5)))   # width > radius
        @test_throws ErrorException mk(merge(TWS_SPONGE, Dict(:sponge_S1_taper => 0.5)))   # 0 or 1
        @test_throws ErrorException mk(Dict(:sponge_tau => 900.0))      # sponge keys without a width
        @test mk(merge(TWS_SPONGE, Dict(:sponge_S1_taper => 0.0))) isa Scythe.ModelTile
    end

    @testset "OFF is bitwise: absent keys == width 0 == the pre-sponge code" begin
        shas = String[]
        local mt0
        for sp in (Dict{Symbol,Float64}(), Dict(:sponge_width => 0.0))
            m = tws_model(sponge = sp)
            patch = tws_patch(m)
            mt, sh = tws_tile(m, patch)
            tws_run!(mt, sh, patch, 300)
            @test all(isfinite, mt.tile.spectral)
            push!(shas, tws_state_sha(mt))
            mt0 = mt
        end
        @test shas[1] == shas[2]
        # Recorded with this test's construction at 15a1fec (before the sponge existed), macOS
        # aarch64. Exact there; elsewhere (other SIMD/FMA paths) a tight relative tolerance on the
        # state norm, recorded at the same time.
        # JULIA 1.13.6 (2027-01-01): re-seeded with no code change. A bitwise value holds for one Julia
        # version and architecture (here macOS aarch64; 1.12.5 before); the fields moved by rounding.
        ref_sha = "74a2acdcaadb0b424e17a33d735201da0753f55e04dde5d424ba548fcf7b87d2"
        ref_norm = 495.93230071404696
        nrm = sqrt(sum(abs2, mt0.tile.spectral))
        @printf("  off-path state: sha %s  norm %.17g\n", shas[1], nrm)
        if Sys.isapple() && Sys.ARCH === :aarch64
            @test shas[1] == ref_sha
        else
            @test isapprox(nrm, ref_norm; rtol = 1e-12)
        end
    end

    # A sponge tile and a sponge-free twin at the SAME state and AB3 history: one step of each;
    # the difference of var_np1 is exactly the sponge's increment.
    function tws_increment(m_on, m_off, patch; steps_before = 20, t_probe = steps_before + 1)
        mt, sh = tws_tile(m_on, patch)
        tws_run!(mt, sh, patch, steps_before)
        twin = createModelTile(patch, mt.tile, m_off, sparse([1], [1], [1.0], size(patch.spectral)...))
        twin.tile.physical .= mt.tile.physical
        twin.expdot_nm1 .= mt.expdot_nm1
        twin.expdot_nm2 .= mt.expdot_nm2
        Scythe.advance_column(mt, -1, t_probe)
        Scythe.advance_column(twin, -1, t_probe)
        return mt.var_np1 .- twin.var_np1, mt, twin
    end

    @testset "no free-layer mass is created or destroyed; ring means of h and v untouched" begin
        for closed in (true, false), t_probe in (1, 2, 21)
            m_on = tws_model(S1 = 0.0, closed = closed, i_weight = :radial, sponge = TWS_SPONGE)
            m_off = tws_model(S1 = 0.0, closed = closed, i_weight = :radial)
            patch = tws_patch(m_on)
            W = tws_weights(patch)
            sb = t_probe == 1 ? 0 : 20
            d, mt, _ = tws_increment(m_on, m_off, patch; steps_before = sb, t_probe = t_probe)
            M = sum(W .* (2000.0 .+ view(mt.tile.physical, :, TWS.h, 1)))
            dM = sum(W .* view(d, :, TWS.h))
            @test abs(dM) / M < 1e-15
            rings = tws_rings(getGridpoints(mt.tile)[:, 1])
            @test maximum(abs(sum(view(d, rr, TWS.h)) / length(rr)) for rr in rings) < 1e-12
            @test maximum(abs(sum(view(d, rr, TWS.v)) / length(rr)) for rr in rings) < 1e-13
            # ...while the k >= 1 parts and u ARE damped in the zone, and nothing moves inside it
            r = getGridpoints(mt.tile)[:, 1]
            inner = r .<= 3.0e5 - 1.2e5
            @test maximum(abs, view(d, inner, :)) == 0.0
            @test maximum(abs, view(d, .!inner, TWS.h)) > 1e-6
            @test maximum(abs, view(d, .!inner, TWS.u)) > 1e-8
            @test maximum(abs, view(d, .!inner, TWS.v)) > 1e-6
            # the slab winds are not relaxed (the S1 taper is the slab treatment)
            @test maximum(abs, view(d, :, TWS.ub)) == 0.0 && maximum(abs, view(d, :, TWS.vb)) == 0.0
            @printf("  sponge mass increment (closed=%s, t=%d): |dM|/M %.1e\n", closed, t_probe, abs(dM) / M)
        end
    end

    @testset "the S1 taper: the sink is unchanged inside the zone and scaled by 1 - s(r) in it" begin
        m_on = tws_model(S1 = 1.0e-5, closed = true, i_weight = :radial, sponge = TWS_SPONGE)
        m_off = tws_model(S1 = 1.0e-5, closed = true, i_weight = :radial)
        m_nt = tws_model(S1 = 1.0e-5, closed = true, i_weight = :radial,
                         sponge = merge(TWS_SPONGE, Dict(:sponge_S1_taper => 0.0)))
        patch = tws_patch(m_on)
        for (sb, tp) in ((0, 1), (20, 21))
            _, mt, twin = tws_increment(m_on, m_off, patch; steps_before = sb, t_probe = tp)
            _, mnt, twin2 = tws_increment(m_nt, m_off, patch; steps_before = sb, t_probe = tp)
            r = getGridpoints(mt.tile)[:, 1]
            h = view(mt.tile.physical, :, TWS.h, 1); w = view(mt.tile.physical, :, TWS.wb, 1)
            L = 1.2e5; s = [x > 3.0e5 - L ? sin(0.5π * (x - 3.0e5 + L) / L)^2 : 0.0 for x in r]
            # the h TENDENCY (the sponge's damping is not in it) differs by + s (Hfree + h) w S1
            dT = view(mt.expdot_n, :, TWS.h) .- view(twin.expdot_n, :, TWS.h)
            @test maximum(abs, dT .- s .* (2000.0 .+ h) .* w .* 1.0e-5) <=
                  1e-12 * maximum(abs, view(twin.expdot_n, :, TWS.h))
            @test maximum(abs, view(dT, r .<= 3.0e5 - L)) == 0.0
            # every other tendency is untouched, and without the taper the h tendency is too
            @test view(mt.expdot_n, :, TWS.u:TWS.wb) == view(twin.expdot_n, :, TWS.u:TWS.wb)
            @test mnt.expdot_n == twin2.expdot_n
        end
    end

    @testset "an axisymmetric balanced vortex (u = 0) is left alone" begin
        # f-plane gradient balance, slab = free layer, no drag/mixing: a discrete near-steady state
        sp = TWS_SPONGE
        base = Dict(:S1 => 0.0)
        function balanced_model(sponge)
            m = tws_model(S1 = 0.0, closed = true, i_weight = :radial, sponge = sponge)
            pp = merge(m.physical_params, Dict(:Cd => 0.0, :Ls_free => 0.0, :Ls_bl => 0.0,
                                                :K_min_free => 0.0, :K_min_bl => 0.0))
            return ModelParameters(ts = m.ts, integration_time = m.integration_time,
                output_interval = m.output_interval, equation_set = m.equation_set,
                initial_conditions = "", grid_params = m.grid_params, physical_params = pp,
                options = m.options)
        end
        vfun(r) = 30.0 * (r / 50.0e3) * exp(1.0 - r / 50.0e3) + 1.5e6 * r / (r^2 + 1.0e10)
        rf = range(0.0, 3.0e5; length = 300001)
        dhdr = [(5.0e-5 * vfun(x) + (x > 0 ? vfun(x)^2 / x : 0.0)) / 9.81 for x in rf]
        hf = cumsum(vcat(0.0, 0.5 .* (dhdr[1:end-1] .+ dhdr[2:end]) .* step(rf)))
        hf .-= hf[end]
        mk_patch(m) = begin
            p = createGrid(m.grid_params); pts = getGridpoints(p)
            p.physical .= 0.0
            for g in 1:size(pts, 1)
                r = pts[g, 1]; k = clamp(round(Int, r / step(rf)) + 1, 1, length(rf))
                p.physical[g, TWS.h, 1] = hf[k]
                p.physical[g, TWS.v, 1] = vfun(r); p.physical[g, TWS.vb, 1] = vfun(r)
            end
            spectralTransform!(p); gridTransform!(p); p
        end
        res = Dict{Bool,Any}()
        for on in (true, false)
            m = balanced_model(on ? sp : Dict{Symbol,Float64}())
            p = mk_patch(m)
            mt, sh = tws_tile(m, p)
            tws_run!(mt, sh, p, 200)
            res[on] = copy(mt.tile.physical[:, :, 1])
        end
        dh = maximum(abs, res[true][:, TWS.h] .- res[false][:, TWS.h])
        dv = maximum(abs, res[true][:, TWS.v] .- res[false][:, TWS.v])
        um = maximum(abs, res[false][:, TWS.u])
        @printf("  balanced vortex, 200 steps: max|dh| %.1e m, max|dv| %.1e m/s (on - off); max|u| off %.1e\n",
                dh, dv, um)
        # the state is not a DISCRETE steady state (u grows to ~0.1 m/s from the spline
        # gradient-wind residual), and the sponge damps that u in the zone, which moves h by
        # < 1 mm; v (k = 0) is untouched to 1e-6 m/s
        @test dv < 1e-6
        @test dh < 1e-3
        @test maximum(abs, res[true][:, TWS.u]) <= um + 1e-12
        # ...and on an axisymmetric state the sponge's h and v increments are ZERO to rounding at
        # every integrator stage (the k >= 1 part of a ring-constant field), while u's is its ETD
        # relaxation alone
        m_on = balanced_model(sp); m_off = balanced_model(Dict{Symbol,Float64}())
        p = mk_patch(m_on)
        for (sb, tp) in ((0, 1), (1, 2), (20, 21))
            d, mt, _ = tws_increment(m_on, m_off, p; steps_before = sb, t_probe = tp)
            @test maximum(abs, view(d, :, TWS.h)) < 1e-12
            @test maximum(abs, view(d, :, TWS.v)) < 1e-12
        end
    end

    @testset "the tendency stays allocation-free with the sponge on" begin
        m = tws_model(closed = true, sponge = TWS_SPONGE)
        p = tws_patch(m)
        mt = createModelTile(p, p, m, spzeros(1, 1))
        @test mt.sw_scratch.sponge isa Scythe.TwowaySponge
        @test isconcretetype(typeof(mt.sw_scratch))
        N = size(p.physical, 1)
        for t in (1, 2, 3)
            Scythe.Twoway_PV_mixing(mt, 1, N, t)                # compile every stage
            @test (@allocations Scythe.Twoway_PV_mixing(mt, 1, N, t)) == 0
        end
        @test createModelTile(p, p, tws_model(), spzeros(1, 1)).sw_scratch.sponge === nothing
    end

    @testset "pure relaxation is exact and stable for tau down to below one time step" begin
        # g = f = 0, winds 0: every tendency vanishes, so the sponge is the whole update
        for tau_over_dt in (0.3, 1.0, 5.0)
            sp = Dict(:sponge_width => 1.2e5, :sponge_tau => 3.0 * tau_over_dt, :sponge_radius => 3.0e5)
            m0 = tws_model(S1 = 0.0, closed = true, i_weight = :radial, sponge = sp)
            m = ModelParameters(ts = m0.ts, integration_time = m0.integration_time,
                output_interval = m0.output_interval, equation_set = m0.equation_set,
                initial_conditions = "", grid_params = m0.grid_params,
                physical_params = merge(m0.physical_params, Dict(:g => 0.0, :f => 0.0)), options = m0.options)
            p = createGrid(m.grid_params); pts = getGridpoints(p)
            p.physical .= 0.0
            for g in 1:size(pts, 1)
                p.physical[g, TWS.h, 1] = 5.0 + cos(2 * pts[g, 2]) * exp(-((pts[g, 1] - 2.4e5) / 4.0e4)^2)
            end
            spectralTransform!(p); gridTransform!(p)
            mt, sh = tws_tile(m, p)
            r = pts[:, 1]
            rings = tws_rings(r)
            E(x) = sum(abs2, x .- 5.0)
            ok = Ref(true); e = Float64[]
            # every step: the provisional state is EXACTLY the relaxed one (ring mean kept, the
            # k >= 1 part times e^{-dt s/tau}); the energy of h - 5 never grows
            check = function (mt, t)
                h0 = view(mt.tile.physical, :, TWS.h, 1)
                push!(e, E(h0))
                for rr in rings
                    s = r[rr[1]] > 1.8e5 ? sin(0.5π * (r[rr[1]] - 1.8e5) / 1.2e5)^2 : 0.0
                    m0r = sum(h0[rr]) / length(rr)
                    want = m0r .+ (h0[rr] .- m0r) .* exp(-3.0 * s / (3.0 * tau_over_dt))
                    ok[] &= maximum(abs, mt.var_np1[rr, TWS.h] .- want) < 1e-12
                end
            end
            tws_run!(mt, sh, p, 60; hook = check)
            @test ok[]
            @test all(isfinite, mt.tile.physical)
            @test all(diff(e) .<= 1e-12 * e[1])
            @test e[end] < 0.5 * e[1]
        end
    end

    @testset "a gravity-wave pulse is absorbed by the measured factor" begin
        # The prototype's pulse test at 6 km / 6 s (Twoway_PV_mixing_sponge_proto.jl --dr 6 --ts 6
        # --ic pulse; reference/session_2026-11_psd_aerosol/twoway_outer_sponge): at rest,
        # h = exp(-((r - 100 km)/15 km)^2)(1 + cos 2λ) m, S1 = 0, notch + axis regularity + radial
        # weight, wall at 300 km. Measure: the perturbation energy inside r <= 200 km, as a fraction
        # of the pulse's, k = 0 and k >= 1 apart, its maximum over 45-75 min (the pulse has left
        # r <= 200 km by then: 0.012 / 1.7e-4 remain with a far wall at 900 km). The prototype
        # (Lie-split exact relaxation) measured: closed wall alone 0.931 / 0.948; L = 60 km,
        # tau = 100 s: 0.2115 / 1.866e-3 (amplitudes 0.46 / 0.043).
        function pulse_run(sponge)
            m = tws_model(num_cells = 50, S1 = 0.0, closed = true, i_weight = :radial, axisreg = true,
                          sponge = sponge, ts = 6.0)
            p = createGrid(m.grid_params); pts = getGridpoints(p)
            p.physical .= 0.0
            for g in 1:size(pts, 1)
                p.physical[g, TWS.h, 1] = exp(-((pts[g, 1] - 1.0e5) / 1.5e4)^2) * (1 + cos(2 * pts[g, 2]))
            end
            spectralTransform!(p)
            mt, sh = tws_tile(m, p)
            W = tws_weights(p); r = pts[:, 1]; rings = tws_rings(r)
            function energy(rmax)
                e0 = 0.0; ea = 0.0
                for rr in rings
                    r[rr[1]] <= rmax || break
                    for (v, c) in ((TWS.h, 9.81), (TWS.u, 2000.0), (TWS.v, 2000.0))
                        x = mt.tile.physical[rr, v, 1]; mm = sum(x) / length(x)
                        e0 += 0.5c * W[rr[1]] * length(rr) * mm^2
                        ea += 0.5c * sum(W[rr] .* (x .- mm) .^ 2)
                    end
                end
                return e0, ea
            end
            shared = sh; shared .= 0.0
            tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
            E0 = energy(3.0e5)
            best = [0.0, 0.0]
            for t in 1:750
                tws_run!(mt, sh, p, 1; t0 = t - 1)
                if t % 50 == 0 && t >= 450
                    e = energy(2.0e5)
                    best .= max.(best, [e[1] / E0[1], e[2] / E0[2]])
                end
            end
            return best
        end
        closed = pulse_run(Dict{Symbol,Float64}())
        sp = pulse_run(Dict(:sponge_width => 6.0e4, :sponge_tau => 100.0, :sponge_radius => 3.0e5))
        @printf("  pulse, max E(r<=200 km)/E0 over 45-75 min: closed k0 %.4f k>=1 %.4f; sponge k0 %.4f k>=1 %.3e\n",
                closed..., sp...)
        @test isapprox(closed[1], 0.931; rtol = 0.02) && isapprox(closed[2], 0.948; rtol = 0.02)
        @test isapprox(sp[1], 0.2115; rtol = 0.05)
        @test isapprox(sp[2], 1.866e-3; rtol = 0.10)
        @test sp[2] < 0.01 * closed[2]
    end
end
