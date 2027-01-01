# test_water_transport_trace_ratio.jl -- the face ratio of a family's non-lead moments next to a TRACE of the
# lead. n/q of a trace is a finite number however small the trace, so `ratio_reconstruction = :limited`,
# where any neighbour with mass counts in full, moves the number of a cell full of rain by a finite
# amount when 1e-23 of the lead arrives next to it. In the RLR bubble one point of a ring received such a trace
# before the others and the ring lost its symmetry (reference/session_2026-11_psd_aerosol/trace_rain_symmetry).
# `:continuous`, the default, weighs a neighbour by its mass below WT_RATIO_TRACE of the cell's own.
using Test
using Scythe
const WTR_ = Scythe
const TRV = Vector{Union{Nothing,Matrix{Float64}}}

# a band of rain with n/q growing linearly along the horizontal axis coordinate `s`, a hole beyond it; the flow blows it back
tr_grid(kind) = begin
    az = WTR_.WTAxis(0.0, 3000.0, 2); t = WTR_.WTAxis(0.0, 2000.0, 2; periodic = true)
    x(cyl = false) = WTR_.WTAxis(0.0, 12000.0, 6; periodic = !cyl, cylindrical = cyl)
    kind === :slice ? WTR_.WTGrid(x(), az) : kind === :axisym ? WTR_.WTGrid(x(true), az) :
    kind === :box_x ? WTR_.WTGrid(x(), t, az) : kind === :box_y ? WTR_.WTGrid(t, x(), az) :
        (N = [4 + 4i for i in 1:18]; WTR_.WTRingGrid(12000.0, 6, N, zeros(18), az))
end
function tr_index(g, kind)                       # the index along the band's axis of every column
    kind === :ring && return g.row
    [(ij = WTR_._wt_ij(g, c); kind === :box_y ? ij[2] : ij[1]) for c in 1:g.ncol]
end
function tr_step(kind, recon, rat; trace = 0.0, at = nothing, threaded = false, fill_all = false)
    g = tr_grid(kind); ix = tr_index(g, kind); nz = g.nz; dt = 20.0
    fam = [WTR_.WTFamily([1, 2])]
    w = kind === :ring ? WTR_.WTRingWork(g, 2, fam; reconstruction = recon, dg_limiter = :subcell, ratio_reconstruction = rat) :
                         WTR_.WTWork(g, 2, fam; reconstruction = recon, dg_limiter = :subcell, ratio_reconstruction = rat)
    rho = ones(nz, g.ncol); V = -8.0
    rv(x) = V * x * (x / 12000.0) * (1 - (x / 12000.0)^2)        # r v_r on a disc: none through the axis and the wall
    if kind === :ring
        Gr = [rv(g.ar.xf[g.sf[s]]) * (g.sb[s] - g.sa[s]) for k in 1:nz, s in 1:g.nseg]
        Gz = zeros(nz + 1, g.ncol)                # (the closure of the disc: a uniform change of the dry density)
        WTR_.wt_set_fluxes!(w, Gr, zeros(nz, g.ncol), Gz, rho)
    else
        a(f) = kind === :axisym ? (f == 1 ? 0.0 : g.ax.a[f] * rv(g.ax.xf[f]) / g.ax.xf[f]) : V
        Gx = zeros(nz, WTR_._wt_nfx(g)); Gz = zeros(nz + 1, g.ncol)
        if kind === :box_y
            WTR_.wt_set_fluxes!(w, Gx, fill(V, nz, WTR_._wt_nfy(g)), Gz, rho)
        else
            for f in 1:g.nx+1, j in 1:g.ny; Gx[:, WTR_._wt_fx(g, f, j)] .= a(f); end
            g.threeD ? WTR_.wt_set_fluxes!(w, Gx, zeros(nz, WTR_._wt_nfy(g)), Gz, rho) : WTR_.wt_set_fluxes!(w, Gx, Gz, rho)
        end
    end
    q = [fill_all || 5 <= ix[c] <= 11 ? 1.0e-3 : 0.0 for k in 1:nz, c in 1:g.ncol]
    n = [q[k, c] * 1.0e6 * (1 + 0.5 * ix[c]) for k in 1:nz, c in 1:g.ncol]
    c0 = findfirst(==(12), ix)                    # one cell of the hole beside the band; on rings an arc of
    c0 = kind === :ring ? (c0:c0+7) : (c0:c0)     # cells: a ring has a radial slope where all its neighbours have a ratio
    if trace > 0.0
        q[4, c0] .= trace; n[4, c0] .= trace * 1.0e7
    end
    U = [q, n]
    for _ in 1:(at === nothing ? 1 : at)
        WTR_.wt_ssprk3!(U, w, TRV([nothing, nothing]), dt; threaded)
        copyto!(w.rhod_a, w.rhod_end)
    end
    return U, g, w, c0
end

@testset "face ratio beside a trace" begin
    @testset "the neighbour's ratio" begin
        f = WTR_._wt_ratio_nb; b = WTR_.WT_RATIO_TRACE
        @test f(false, 1.0, 7.0, 1.0, 1.0e-30) === 7.0 && isnan(f(false, 1.0, NaN, 1.0, 0.0))     # :limited: as it is
        @test f(true, 1.0, NaN, 1.0, 0.0) === 1.0                      # a hole: the cell's own
        @test f(true, 1.0, 7.0, 1.0, b) === 7.0 && f(true, 1.0, 7.0, 1.0, 2.0) === 7.0
        @test f(true, 1.0, 7.0, 1.0, b / 2) ≈ 4.0
        @test f(true, 1.0, 7.0, 1.0, 1.0e-23) ≈ 1.0 atol = 1.0e-19
        @test isnan(f(true, NaN, NaN, 0.0, 0.0))
        x = f.(true, 1.0, 7.0, 1.0, range(0.0, 2b; length = 2001))
        @test all(diff(x) .>= 0) && maximum(diff(x)) < 0.01
    end

    kinds = (:slice, :axisym, :box_x, :box_y, :ring)
    @testset "$(kind), $(recon): a trace beside a band of rain" for kind in kinds, recon in (:plm, :dg)
        jump = Dict{Symbol,Vector{Float64}}()
        for rat in (:limited, :continuous)
            U0, g, _, c0 = tr_step(kind, recon, rat); s = maximum(U0[2])
            jump[rat] = [(U1 = tr_step(kind, recon, rat; trace = e)[1];
                          D = abs.(U1[2] .- U0[2]); D[4, c0] .= 0.0; maximum(D) / s) for e in (1.0e-23, 1.0e-15, 1.0e-9)]
            @test minimum(U0[2]) >= 0.0
        end
        @info "a trace beside a band: $(kind) $(recon) limited $(jump[:limited]) continuous $(jump[:continuous])"
        @test jump[:limited][1] > 1.0e-3 && isapprox(jump[:limited][1], jump[:limited][2]; rtol = 1.0e-3)    # finite, whatever the trace
        @test jump[:continuous][1] < 1.0e-14 && jump[:continuous][2] < 1.0e-10 && jump[:continuous][3] < 1.0e-4
    end

    @testset "$(kind), $(recon): no trace neighbour, the bits of :limited; threads" for kind in kinds, recon in (:plm, :dg)
        A = tr_step(kind, recon, :limited; at = 5, fill_all = true)[1]; B = tr_step(kind, recon, :continuous; at = 5, fill_all = true)[1]
        @test A == B
        C = tr_step(kind, recon, :continuous; at = 5)[1]; D = tr_step(kind, recon, :continuous; at = 5, threaded = true)[1]
        @test C == D
    end

    @testset "$(kind), $(recon): mass, number, sign, range of n/q" for kind in kinds, recon in (:plm, :dg)
        ns = kind in (:ring, :axisym) ? 12 : 40       # (the disc's flow thins the air at the wall)
        U0, g, _, _ = tr_step(kind, recon, :continuous; at = 0); U, _, _, _ = tr_step(kind, recon, :continuous; at = ns)
        for m in 1:2
            @test WTR_.wt_total(U[m], g) ≈ WTR_.wt_total(U0[m], g) rtol = 1.0e-12
            @test minimum(U[m]) >= 0.0
        end
        r0 = [U0[2][i] / U0[1][i] for i in eachindex(U0[1]) if U0[1][i] > 0]
        r = [U[2][i] / U[1][i] for i in eachindex(U[1]) if U[1][i] > 1.0e-250]
        @test minimum(r) >= minimum(r0) * (1 - 1.0e-9) && maximum(r) <= maximum(r0) * (1 + 1.0e-9)
    end

    # The cut of a nest (x-z and axisymmetric): the trace is in the frozen ghost columns, the band beside it
    @testset "nest border, cylinder $(cyl), $(recon): a trace in the ghost columns" for cyl in (false, true), recon in (:plm, :dg)
        g = WTR_.WTGrid(WTR_.WTAxis(cyl ? 6000.0 : 0.0, 18000.0, 6; cylindrical = cyl), WTR_.WTAxis(0.0, 3000.0, 2)); nz = g.nz
        function border(rat, e)
            w = WTR_.WTWork(g, 2, [WTR_.WTFamily([1, 2])]; reconstruction = recon, dg_limiter = :subcell, ratio_reconstruction = rat)
            face = WTR_.WTOpenFace(g, 2, :left, 3; free = false); op = WTR_.wt_open_check(g, WTR_.WTOpen(4, g.nx, [face]), 2)
            Gx = [f == 1 || f == g.nx + 1 ? 0.0 : (cyl ? 8.0e4 : 8.0) for k in 1:nz, f in 1:g.nx+1]
            face.G .= Gx[:, 4]; face.rin .= 0.0
            WTR_.wt_set_fluxes!(w, Gx, zeros(nz + 1, g.nx), ones(nz, g.nx))
            q = [4 <= i <= 12 ? 1.0e-3 : 0.0 for k in 1:nz, i in 1:g.nx]; n = [q[k, i] * 1.0e6 * (20 - i) for k in 1:nz, i in 1:g.nx]
            q[:, 1:3] .= e; n[:, 1:3] .= e * 4.0e7
            U = [q, n]; WTR_.wt_ssprk3!(U, w, TRV([nothing, nothing]), 10.0; open = op); U[2][:, 4:end]
        end
        d(rat, e) = (A = border(rat, 0.0); maximum(abs, border(rat, e) .- A) / maximum(A))
        @info "a trace in the ghost columns: cylinder $(cyl) $(recon) limited $(d.(:limited, (1e-23, 1e-9))) continuous $(d.(:continuous, (1e-23, 1e-9)))"
        @test d(:limited, 1.0e-23) > 1.0e-3 && isapprox(d(:limited, 1.0e-23), d(:limited, 1.0e-9); rtol = 1.0e-3)
        @test d(:continuous, 1.0e-23) < 1.0e-14 && d(:continuous, 1.0e-9) < 1.0e-4
    end
end
