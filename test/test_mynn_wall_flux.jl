using Test
using Scythe
using Springsteel
using SparseArrays

isdefined(Main, :MYNNTestFixtures) || include("mynn_test_fixtures.jl")
using .MYNNTestFixtures

# THE BOUNDARY LAYER'S FLUX FITS CARRY NOTHING THROUGH THE WALLS (water-budget closure, option B).
#
# Every MYNN eddy-flux leg is `ν̇ = D[S]` with `S = Π[K_h ∂z ν']` a fitted B-spline column, and
# the exact column integral of the divergence is `∫ D[S] dz = S(H) − S(0)`. The surface
# exchange is delivered IN FULL as the analytic profile `F g(z)`, `∫ g dz = 1`, and the closure
# has `K_h = 0` at the lowest mish level, so the fitted column must not carry anything through
# the ground (or the rigid lid) as well: a free (natural) end extrapolates to `S(0) ≠ 0`, a
# second, unbooked surface flux that the water ledger never sees (measured on the 12 h
# axisymmetric TC: −3.6e-3 kg m⁻² h⁻¹, ~55 % of the local surface moisture flux under the rain).
#
# The idiom is test_mynn_bl.jl's: the same state through `advance_column` with the closure on
# and off, so everything but the boundary layer cancels in the difference. Per step (the first
# step is forward Euler) the column water then changes by `Δt` times the closure's
# tendency, and the assertion is that this equals `Δt F_q` -- the booked surface source; the
# fixture has no sedimentation -- for the vapor, and zero for every condensate leg.

@testset "MYNN flux fits: zero flux through the ground and the lid" begin

    # Column integrals on the mish (`gauss_weights`), one interior column.
    function closure_tendencies(tmp; num_cells_k = 50, ts = 0.5, kMax = 25.0e3)
        m_on, p_on, mo, gpo, z, col = make_mynn_tile(tmp; mynn = true, num_cells_k = num_cells_k,
                                                     ts = ts, kMax = kMax, fluxes = true)
        m_off, p_off, mf, _, _, _ = make_mynn_tile(tmp; mynn = false, num_cells_k = num_cells_k,
                                                   ts = ts, kMax = kMax, fluxes = false)
        kDim = gpo.kDim
        set_state!(p_on, mo, kDim, z, col)
        set_state!(p_off, mf, kDim, z, col)
        step_all!(m_on, p_on, kDim)
        step_all!(m_off, p_off, kDim)
        c = 6
        rng = ((c - 1) * kDim + 1):(c * kDim)
        wq = gauss_weights(kDim, num_cells_k, gpo.kMax - gpo.kMin)
        IS = Scythe.mc_slots(mo)
        alpha = Scythe.water_anchor_set(mo.options, mo.physical_params, IS).alpha
        d(slot) = m_on.expdot_n[rng, slot] .- m_off.expdot_n[rng, slot]
        return (; m_on, mo, gpo, c, rng, wq, IS, alpha, d, kDim, ts)
    end

    @testset "vapor and liquid legs, $(nk) cells, ts = $(ts)" for nk in (50, 100), ts in (0.5, 0.25)
        mktempdir() do tmp
            r = closure_tendencies(tmp; num_cells_k = nk, ts = ts)
            Kh = r.m_on.mynn.K_h[r.rng]
            # the premise: the closure mixes, and not at the lowest mish level
            @test maximum(Kh) > 0.0
            @test Kh[1] == 0.0
            F_q = r.m_on.surface.F_q[r.c]
            @test F_q > 0.0                              # a live surface moisture flux
            av, ac, ar = r.alpha[1], r.alpha[2], r.alpha[3]
            dv = r.d(r.IS.rho_v); dc = r.d(9); dr = r.d(8)
            # per step: Δt ∫ α_v Δν̇_v dz = Δt F_q, nothing through the ground or the lid
            Wv = ts * sum(r.wq .* (av .* dv))
            scale_v = ts * (sum(r.wq .* abs.(av .* dv)) + abs(F_q))
            @test abs(Wv - ts * F_q) <= 1.0e-12 * scale_v
            # the condensate legs on the spline path have no surface source: zero column change
            for (a, dx) in ((ac, dc), (ar, dr))
                @test maximum(abs.(dx)) > 0.0            # the leg is live
                Wx = ts * sum(r.wq .* (a .* dx))
                @test abs(Wx) <= 1.0e-12 * ts * sum(r.wq .* abs.(a .* dx))
            end
            # the total water: the booked surface source and nothing else
            Wt = ts * sum(r.wq .* ((av .* dv) .+ (ac .* dc) .+ (ar .* dr)))
            @test abs(Wt - ts * F_q) <= 1.0e-12 * (scale_v + ts * sum(r.wq .* abs.(ac .* dc .+ ar .* dr)))
            if !(abs(Wv - ts * F_q) <= 1.0e-12 * scale_v)
                @info "vapor leg wall flux" nk ts Wv F_q rel = (Wv - ts * F_q) / (ts * F_q)
            end
        end
    end

    @testset "no surface exchange: the column energy is invariant (Cd = $(Cd))" for Cd in (0.0, -1.0)
        # The D3 identity `Σ w (ΔE_t + Δρ_e) = bdry_E` holds whatever the fits' ends are
        # (test_mynn_bl.jl), with `bdry_E` the edge values of the fitted momentum-energy,
        # heat, water-energy and TKE columns plus the surface exchange. With the surface
        # fluxes off and the drag work cancelled pointwise by the surface TKE production
        # (`Cd < 0`), the only energy the boundary layer may put into the column is what its
        # fits carry through the walls -- which must be nothing. The wind is given a real
        # surface shear (not the fixture's zero-slope jet) so the momentum columns' ground
        # values are live, and the water bump, the stratification and the TKE profile make
        # the heat, water-energy and TKE columns live.
        mktempdir() do tmp
            for nk in (50, 100), ts in (0.5, 0.25)
                m_on, p_on, mo, gpo, z, col = make_mynn_tile(tmp; mynn = true, num_cells_k = nk,
                                                             ts = ts, Cd = Cd, fluxes = false)
                m_off, p_off, mf, _, _, _ = make_mynn_tile(tmp; mynn = false, num_cells_k = nk,
                                                           ts = ts, Cd = Cd, fluxes = false)
                kDim = gpo.kDim
                for (pp, mm) in ((p_on, mo), (p_off, mf))
                    set_state!(pp, mm, kDim, z, col)
                    ui = mm.grid_params.vars["u"]
                    for j in axes(pp.physical, 1)
                        k = mod1(j, kDim)
                        pp.physical[j, ui, 1] += 6.0 * (1.0 - exp(-z[k] / 400.0)) * exp(-z[k] / 3000.0)
                    end
                    spectralTransform!(pp); gridTransform!(pp)
                end
                step_all!(m_on, p_on, kDim)
                step_all!(m_off, p_off, kDim)
                re_i = mo.grid_params.vars["rho_e"]
                wq = gauss_weights(kDim, nk, gpo.kMax - gpo.kMin)
                c = 6
                rng = ((c - 1) * kDim + 1):(c * kDim)
                @test maximum(m_on.mynn.K_h[rng]) > 0.0
                @test maximum(abs.(m_on.expdot_n[rng, 4] .- m_off.expdot_n[rng, 4])) > 0.0
                dE = m_on.expdot_n[rng, 6] .- m_off.expdot_n[rng, 6]
                de = m_on.expdot_n[rng, re_i]
                lhs = sum(wq .* (dE .+ de))
                scale = sum(wq .* abs.(dE)) + sum(wq .* abs.(de))
                bE = m_on.mynn.bdry_E[c]
                @test abs(lhs - bE) <= 1.0e-12 * scale       # the ledger stays exact
                @test abs(bE) <= 1.0e-12 * scale              # and its wall terms vanish
                @test abs(lhs) <= 1.0e-12 * scale
                if !(abs(bE) <= 1.0e-12 * scale)
                    @info "BL wall energy flux" nk ts Cd bE lhs scale rel = abs(bE) / scale
                end
            end
        end
    end
end
