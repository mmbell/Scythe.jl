# test_water_source_census.jl -- the water census books the surface source as the model
# integrates it.
#
# The model advances every spline slot with Adams-Bashforth weights (Euler on step 1, AB2 on
# step 2, AB3 after; `explicit_timestep`), so the surface moisture flux F_q and the spline
# sedimentation's flux through the ground enter the water anchor ρ_w as
#
#     Δt Σ_j a_j S^{n-j},   S = F_q − ∫ ∂z F_sed dz,
#
# not as Δt S^n. The FV/DG sedimentation leaves through the ground inside the SSP-RK3 transport
# and is booked from its own step-mean ledger. `MC_W_SRC` must be exactly that, so that the
# per-step domain budget  r_n = W_{n+1} − W_n − MC_W_SRC_n  (W = Σ_c wx_c ∫ρ_w dz, read where the
# census reads it) is rounding of W -- during the flux spin-up, where S changes quickly, and
# with rain reaching the ground. Fixture: test/fvw_model_fixtures.jl (8 x 20 cells; the box
# 8 x 3 x 20), MYNN + surface fluxes, stepped in one process.

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf
using Springsteel: NeumannBC, DirichletBC, NaturalBC
import Springsteel.Thermodynamics: rho_v_sat, L_v, Rd, Rv, Cpv, gravity

include("fvw_model_fixtures.jl")

const WSC_RRR_OK = hasmethod(Springsteel.tileTransform!,
    Tuple{SharedArray{Float64}, Scythe.RRR_Grid, Array{Float64}, Array{Float64}})

# The fixture's seed with a second rain layer resting on the ground (`lowrain` kg/m^3 at
# z = 0, 600 m deep), so the sedimentation flux through the ground is a leading term of the
# source from the first step.
function wsc_seed!(patch, pts, model, col; rrr = false, lowrain = 0.0)
    raw = fvm_seed!(patch, pts, model, col; rrr)
    lowrain == 0.0 && return raw
    V = model.grid_params.vars
    kDim = model.grid_params.kDim
    patch.physical .= raw
    rr_i = Scythe.mc_slot(V, "rho_r")
    for g in 1:size(patch.physical, 1)
        z = pts[g, end]; k = mod1(g, kDim)
        T = col.Tk[k]
        rr = lowrain * exp(-(z / 600.0)^2)
        patch.physical[g, rr_i, 1] += rr
        haskey(V, "n_r") && (patch.physical[g, V["n_r"], 1] += rr / 1.0e-7)
        patch.physical[g, V["E_t"], 1] += rr * ((Cpv * T) - L_v(T) + (gravity * z))
    end
    raw = copy(patch.physical)
    spectralTransform!(patch)
    gridTransform!(patch)
    return raw
end

# Per step, from the census's own pieces: W_n (state n as the columns read it), the step's
# MC_W_SRC (re-weighted to the raw wx), and r_n = W_{n+1} − W_n − S_n.
# `restore_at`: at that step, round-trip the tile through the restart state with the census
# histories poisoned in between (what a bitwise restart does to a fresh process).
function wsc_run(tmp, tag; rrr, mode, nsteps = 40, lowrain = 0.0, sfc = true, restore_at = 0)
    fv = mode !== :spline
    model, patch, pts, col = fvm_model(tmp, tag; rrr, fv, mode = fv ? mode : :fv, mynn = true,
                                       sfc, ts = 0.5)
    raw = wsc_seed!(patch, pts, model, col; rrr, lowrain)
    W = Float64[]; S = Float64[]; problems = String[]
    pre = function (t, j, mt)
        eb = mt.ebudget; st = mt.mc_water_stats; kD = eb.kDim
        w = 0.0
        for c in eachindex(eb.wx)
            w += eb.wx[c] * Scythe._eb_water_column(eb, mt.tile.physical, (c - 1) * kD, 1)[1]
        end
        push!(W, w)
        t > 1 && push!(S, sum(view(st, Scythe.MC_W_SRC, :)) * sum(eb.wx))
        fill!(view(st, Scythe.MC_W_SRC, :), 0.0)
        if t == restore_at
            d = Scythe.restart_state_tile_snapshot(mt)
            @test any(!=(0.0), eb.wsrc_nm1) && any(!=(0.0), eb.wsrc_nm2)
            fill!(eb.wsrc_nm1, NaN); fill!(eb.wsrc_nm2, NaN)
            append!(problems, Scythe.restart_state_tile_restore!(mt, d))
        end
    end
    fvm_run(model, patch, 1, nsteps; raw = fv ? raw : nothing, pre)
    r = [W[i+1] - W[i] - S[i] for i in eachindex(S)]
    return (; r, S, W, problems)
end

@testset "the water census books the surface source with the model's time weights" begin
    tmp = mktempdir()
    cases = Any[("xz", false)]
    WSC_RRR_OK && push!(cases, ("rrr", true))

    @testset "$(geo) $(mode): the budget closes to rounding during the flux spin-up" for
            (geo, rrr) in cases, mode in (:spline, :fv_condensate, :dg_condensate)
        o = wsc_run(tmp, "sp_$(geo)_$(mode)"; rrr, mode)
        sumS = sum(abs, o.S); n = length(o.S)
        rel = abs(sum(o.r)) / sumS
        rms = sqrt(sum(abs2, o.r) / n) / (sumS / n)
        # rounding of W: one ulp of the domain water against a step's source
        ulp = eps(maximum(abs, o.W)) / (sumS / n)
        @printf("  water source census %-4s %-14s: source %.3e/step, budget %.2e of it (rms per step %.2e; one ulp of W = %.1e of a step's source)\n",
                geo, mode, sumS / n, rel, rms, ulp)
        @test sumS > 0.0
        # the source changes quickly here (a booking at the state-n value leaves ~1e-2)
        @test abs(o.S[end] - o.S[2]) > 0.05 * abs(o.S[end])
        @test rel <= 1.0e-7
        @test rms <= 1.0e-6
        # the start-up steps on their own: Euler on step 1, AB2 on step 2
        @test abs(o.r[1]) <= 1.0e-6 * abs(o.S[1])
        @test abs(o.r[2]) <= 1.0e-6 * abs(o.S[2])
    end

    @testset "xz $(mode): rain through the ground (sfc flux $(sfc))" for
            mode in (:spline, :fv_condensate, :dg_condensate), sfc in (true, false)
        o = wsc_run(tmp, "rain_$(mode)_$(sfc)"; rrr = false, mode, lowrain = 5.0e-4, sfc,
                    nsteps = 30)
        sumS = sum(abs, o.S); n = length(o.S)
        rel = abs(sum(o.r)) / sumS
        rms = sqrt(sum(abs2, o.r) / n) / (sumS / n)
        @printf("  water source census xz   %-14s rain at the ground, sfc %-5s: source %.3e/step (first %.3e, last %.3e), budget %.2e of it (rms %.2e)\n",
                mode, sfc, sumS / n, o.S[1], o.S[end], rel, rms)
        # the rain leaving is a leading term: without the surface flux the source is negative
        sfc || @test all(<(0.0), o.S)
        @test rel <= 1.0e-7
        @test rms <= 1.0e-6
    end

    @testset "the census's source history rides the restart state" begin
        a = wsc_run(tmp, "rs_a"; rrr = false, mode = :spline, lowrain = 5.0e-4, nsteps = 12)
        b = wsc_run(tmp, "rs_b"; rrr = false, mode = :spline, lowrain = 5.0e-4, nsteps = 12,
                    restore_at = 7)
        @test isempty(b.problems)
        @test reinterpret(UInt64, a.S) == reinterpret(UInt64, b.S)
        @test reinterpret(UInt64, a.W) == reinterpret(UInt64, b.W)
    end
end
