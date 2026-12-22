# test_water_transport_rlr_annulus.jl -- stage R0 of the RLR nest condensate register: the ring
# grid on an ANNULUS [r_min, r_max] and the sweep closure and SSP-RK3 step of a grid cut at an
# open radial face (`WTRingOpen`, src/water_transport_rlr.jl). No nest exchange yet (R1): the
# frozen rows beyond a cut hold given values.
#
# The contract: an annulus cut out of a from-axis grid, given the from-axis closure's segment
# fluxes on its cut face, IS the from-axis grid's interior to rounding: the same cells and mortar
# segments, the same closure (its rate included), the same transported water. The from-axis path
# itself (r_min = 0, no cut) is the code without the feature, bitwise.

using Test
using Printf
using Scythe

const WA = Scythe

# the present Springsteel ring rule at GLOBAL ring indices i0+1:i0+nr (or a capped one)
function wa_rule(nr; i0 = 0, cap = 0)
    N = [cap > 0 ? min(4 + 4i, cap) : 4 + 4i for i in (i0+1):(i0+nr)]
    org = [0.5 * (2π / N[i]) * (i0 + i - 1) for i in 1:nr]
    return N, org
end

const WA_D = 4.0e3                # spline cell [m]
wa_az() = WA.WTAxis(0.0, 9.0e3, 3)
# spline cells j0+1:j1 of the disc
wa_grid(j0, j1; cap = 0) = WA.WTRingGrid(j0 * WA_D, j1 * WA_D, j1 - j0,
                                         wa_rule(WA.WT_NQ * (j1 - j0); i0 = WA.WT_NQ * j0, cap)..., wa_az())
wa_r(g, c) = g.ar.xg[g.row[c]]

# a divergent, non-axisymmetric flow's mish mass fluxes and two dry densities (ε ≠ 0), as
# functions of position, so every grid that shares a mish point shares its value
function wa_flow(g, R; t = 0.0)
    H = g.az.xf[end]
    f(F) = [F(wa_r(g, c), g.lam[c], g.az.xg[k]) for k in 1:g.nz, c in 1:g.ncol]
    ρ0(z) = 1.1 * exp(-z / 8000.0)
    a(r, λ, z) = ρ0(z) * (1 + 0.05 * sin(pi * r / R) * cos(λ - 0.3 + t) * cos(pi * z / H))
    ra = f(a)
    rb = f((r, λ, z) -> a(r, λ, z) * (1 + 1.0e-4 * cos(2pi * r / R + λ) * sin(pi * z / H) + 2.0e-6))
    ru = f((r, λ, z) -> ρ0(z) * (8.0 * sin(pi * r / R) * cos(pi * z / H) + 5.0 * cos(λ) * (1 - (r / R)^2)
                                 + 2.0 * cos(5λ + r / 9.0e3)))
    rv = f((r, λ, z) -> ρ0(z) * (-5.0 * sin(λ) * (1 - (r / R)^2) + 3.0 * r / R))
    return ru, rv, ra, rb
end

reldiff(a, b) = maximum(abs.(a .- b)) / maximum(abs, b)
# the column range of rows i1:i2
wa_cols(g, i1, i2) = (g.off[i1]+1):(g.off[i2]+g.N[i2])

@testset "RLR ring transport on an annulus (R0)" begin
    NQ = WA.WT_NQ
    nc = 8; R = nc * WA_D            # the disc: 8 cells

    @testset "the from-axis constructor is the annulus one at r_min = 0, bitwise" begin
        for cap in (0, 32)
            N, org = wa_rule(NQ * nc; cap)
            a = WA.WTRingGrid(R, nc, N, org, wa_az()); b = WA.WTRingGrid(0.0, R, nc, N, org, wa_az())
            for f in fieldnames(WA.WTRingGrid)
                f in (:ar, :az) && continue
                @test getfield(a, f) == getfield(b, f)
            end
            @test a.ar.xf == b.ar.xf && a.ar.v == b.ar.v
        end
        N, org = wa_rule(NQ * 2)
        @test_throws ArgumentError WA.WTRingGrid(-1.0, R, 2, N, org, wa_az())
        @test_throws ArgumentError WA.WTRingGrid(R, R, 2, N, org, wa_az())
    end

    @testset "the annulus grid is the disc's outer part (cap $(cap))" for cap in (0, 32)
        g = wa_grid(0, nc; cap); a = wa_grid(3, nc; cap)
        i0 = NQ * 3; c0 = g.off[i0+1]; s0 = g.fseg[i0+2] - 1
        @test a.nr == g.nr - i0 && a.ncol == g.ncol - c0
        @test isapprox(sum(a.area), π * (R^2 - (3 * WA_D)^2); rtol = 1e-13)
        @test maximum(abs.(a.area .- g.area[(c0+1):end]) ./ a.area) < 1e-12
        # no segment on the innermost and outermost faces; every other face's mortar is the disc's
        @test a.fseg[1] == a.fseg[2] == 1 && a.fseg[a.nr+1] == a.fseg[a.nr+2]
        @test a.nseg == g.nseg - s0
        @test a.sL .+ c0 == g.sL[(s0+1):end] && a.sR .+ c0 == g.sR[(s0+1):end]
        @test maximum(abs.(a.sa .- g.sa[(s0+1):end])) < 1e-12
    end

    # an annulus of cells 3..8 whose first cell (3 rows) is frozen: the cut face at 12 km
    cutpair(cap) = (g = wa_grid(0, nc; cap); a = wa_grid(2, nc; cap);
                    (g, a, g.off[NQ*2+1], g.fseg[NQ*2+2] - 1))

    @testset "the closure seeded at the inner face reproduces the disc's (cap $(cap))" for cap in (0, 32)
        g, a, c0, s0 = cutpair(cap)
        w = WA.WTRingWork(g, 1, [WA.WTFamily([1])]); wa = WA.WTRingWork(a, 1, [WA.WTFamily([1])])
        ru, rv, ra, rb = wa_flow(g, R)
        WA.wt_ring_first_guess!(w, ru, rv)
        ε = WA.wt_mass_closure!(w, ra, rb, 2.0)
        op = WA.WTRingOpen(a; left = NQ, left_free = false)
        face = op.faces[1]
        @test face.side == -1 && face.face == NQ + 1 && op.ia == NQ + 1 && op.ib == a.nr
        # the disc's segment fluxes imposed on the cut face
        copyto!(face.G, view(w.Gr, :, face.segs .+ s0))
        ru2, rv2, ra2, rb2 = wa_flow(a, R)
        WA.wt_ring_first_guess!(wa, ru2, rv2)
        εa = WA.wt_mass_closure!(wa, ra2, rb2, 2.0; open = op)
        ca = wa_cols(a, op.ia, op.ib); sg = first(face.segs):a.nseg
        dr = reldiff(wa.Gr[:, sg], w.Gr[:, sg .+ s0]); dl = reldiff(wa.Gl[:, ca], w.Gl[:, ca .+ c0])
        dz = reldiff(wa.Gz[:, ca], w.Gz[:, ca .+ c0])
        @printf("  annulus closure (cap %d): eps %.6e vs disc %.6e; max rel diff Gr %.1e Gl %.1e Gz %.1e\n", cap, εa, ε, dr, dl, dz)
        @test abs(ε) > 0 && isapprox(εa, ε; rtol = 1e-8)
        @test max(dr, dl, dz) < 1e-11
        # nothing moves in the frozen rows
        fr = wa_cols(a, 1, op.ia - 1)
        @test all(iszero, wa.Gl[:, fr]) && all(iszero, wa.Gz[:, fr])
        @test all(iszero, wa.Gr[:, 1:(first(face.segs)-1)])
        # imposed fluxes are taken as given, bitwise
        @test wa.Gr[:, face.segs] == face.G
        # on every active sub-cell the divergence is the dry density's increment minus ε ρ_d
        res = 0.0; tgt = 0.0
        for c in ca, k in 1:a.nz
            tg = (rb2[k, c] - ra2[k, c]) / 2.0 - εa * ra2[k, c]
            dv = WA._wtr_hdiv(a, wa.Gr, wa.Gl, k, c) + (wa.Gz[k+1, c] - wa.Gz[k, c]) / a.az.h[k]
            res = max(res, abs(tg + dv)); tgt = max(tgt, abs(tg))
        end
        @test res / tgt < 1e-11
    end

    @testset "a mismatch of the imposed total goes into ε; k ≥ 1 mismatch does not" begin
        _, a, _, _ = cutpair(0)
        wa = WA.WTRingWork(a, 1, [WA.WTFamily([1])])
        ru, rv, ra, rb = wa_flow(a, R)
        op = WA.WTRingOpen(a; left = NQ, left_free = false); face = op.faces[1]
        WA.wt_ring_first_guess!(wa, ru, rv)
        G0 = wa.Gr0[:, face.segs]
        run(G) = (copyto!(face.G, G); WA.wt_mass_closure!(wa, ra, rb, 2.0; open = op))
        ε0 = run(G0)
        len = [a.sb[s] - a.sa[s] for s in face.segs]; mid = [0.5 * (a.sa[s] + a.sb[s]) for s in face.segs]
        hz = a.az.h
        M = sum(a.area[c] * hz[k] * ra[k, c] for c in wa_cols(a, op.ia, op.ib), k in 1:a.nz)
        d = 1.0e3
        ε1 = run(G0 .+ d .* len')
        @test isapprox(ε1 - ε0, -d * 2π * sum(hz) / M; rtol = 1e-6)
        # a pure k = 7 change of the imposed flux (exact segment integrals): the ring total, and
        # with it ε, is unchanged; the innermost active row's azimuthal faces take it
        Gl0 = copy(wa.Gl)
        p7 = [(sin(7 * a.sb[s]) - sin(7 * a.sa[s])) / 7 for s in face.segs]
        Gl1 = (run(G0); copy(wa.Gl)); ε7 = run(G0 .+ d .* p7')
        @test abs(ε7 - ε0) < 1e-9 * abs(ε1 - ε0)
        dG = abs.(wa.Gl .- Gl1)
        @test maximum(dG[:, wa_cols(a, op.ia, op.ia)]) > 0.05 * d
        @test maximum(dG[:, wa_cols(a, op.ia + 1, op.ib)]) < 1e-8 * d
    end

    @testset "free faces: ε = 0, the face takes the column budget; imposed right end (a child)" begin
        # the parent side: the inner face free, the outer end a wall
        _, a, _, _ = cutpair(0)
        wa = WA.WTRingWork(a, 1, [WA.WTFamily([1])])
        ru, rv, ra, rb = wa_flow(a, R)
        op = WA.WTRingOpen(a; left = NQ, left_free = true); face = op.faces[1]
        WA.wt_ring_first_guess!(wa, ru, rv)
        @test WA.wt_mass_closure!(wa, ra, rb, 2.0; open = op) == 0.0
        hz = a.az.h
        tot(G) = sum(hz[k] * G[k, j] for k in 1:a.nz, j in axes(G, 2))
        dM = sum(a.area[c] * hz[k] * (rb[k, c] - ra[k, c]) for c in wa_cols(a, op.ia, op.ib), k in 1:a.nz) / 2.0
        @test isapprox(tot(face.G), dM; rtol = 1e-9)
        @test face.G == wa.Gr[:, face.segs]
        # the child side: from the axis, the outer cell frozen, the parent's total imposed
        g = wa_grid(0, 4); w = WA.WTRingWork(g, 1, [WA.WTFamily([1])])
        ru, rv, ra, rb = wa_flow(g, R)
        opc = WA.WTRingOpen(g; right = NQ, right_free = false); fc = opc.faces[1]
        @test fc.side == 1 && fc.face == g.nr - NQ + 1 && opc.ia == 1 && opc.ib == g.nr - NQ
        WA.wt_ring_first_guess!(w, ru, rv)
        copyto!(fc.G, view(w.Gr0, :, fc.segs))
        ε = WA.wt_mass_closure!(w, ra, rb, 2.0; open = opc)
        ca = wa_cols(g, 1, opc.ib)
        dM = sum(g.area[c] * hz[k] * (rb[k, c] - ra[k, c]) for c in ca, k in 1:g.nz) / 2.0
        M = sum(g.area[c] * hz[k] * ra[k, c] for c in ca, k in 1:g.nz)
        @test isapprox(ε, (tot(fc.G) + dM) / M; rtol = 1e-9)
        # both ends free (the middle of a chain whose neighbours are its children)
        b = wa_grid(1, 7); wb = WA.WTRingWork(b, 1, [WA.WTFamily([1])])
        ru, rv, ra, rb = wa_flow(b, R)
        opb = WA.WTRingOpen(b; left = NQ, right = NQ, left_free = true, right_free = true)
        WA.wt_ring_first_guess!(wb, ru, rv)
        @test WA.wt_mass_closure!(wb, ra, rb, 2.0; open = opb) == 0.0
        dM = sum(b.area[c] * hz[k] * (rb[k, c] - ra[k, c]) for c in wa_cols(b, opb.ia, opb.ib), k in 1:b.nz) / 2.0
        @test isapprox(tot(opb.faces[1].G) - tot(opb.faces[2].G), dM; rtol = 1e-9)
    end

    # water that stays away from the axis and from the cut face: the annulus step IS the disc's.
    # Under the :limited ratio only the leads are held to rounding: the number of a compact blob
    # is not reproducible to rounding there at all (the ratio's limiter branches on nearly empty
    # cells: the DISC against itself with its water scaled by 1 + 4 eps differs by 1.4e-6 in the
    # number, 9e-16 in the mass; measured 2026-12-22). The :upwind ratio has no such branch.
    @testset "the step: annulus against the disc, $(rec)/$(az)/$(rat), cap $(cap)" for (rec, az, rat, cap) in
            ((:dg, :wenoz, :limited, 0), (:dg, :wenoz, :upwind, 0), (:plm, :plm, :upwind, 0),
             (:dg, :wenoz, :upwind, 32))
        g, a, c0, s0 = cutpair(cap)
        fams = [WA.WTFamily([1, 2]), WA.WTFamily([3])]
        mk(gr) = WA.WTRingWork(gr, 3, fams; reconstruction = rec, azimuthal = az,
                                  ratio_reconstruction = rat)
        w = mk(g); wa = mk(a)
        q(r, λ, z) = (d = hypot(r * cos(λ) - 22.0e3 * cos(0.4), r * sin(λ) - 22.0e3 * sin(0.4), 2 * (z - 4.0e3));
                      d < 5.0e3 ? 1.0e-3 * cos(pi * d / 1.0e4)^2 : 0.0)
        init(gr) = (u = [q(wa_r(gr, c), gr.lam[c], gr.az.xg[k]) for k in 1:gr.nz, c in 1:gr.ncol];
                    [u, 1.0e5 .* u, 0.3 .* u])
        U = init(g); Ua = init(a)
        W = [fill(3.0, g.nz, g.ncol), fill(2.0, g.nz, g.ncol), nothing]
        Wa = [fill(3.0, a.nz, a.ncol), fill(2.0, a.nz, a.ncol), nothing]
        op = WA.WTRingOpen(a; left = NQ, left_free = false); face = op.faces[1]
        dt = 4.0
        _, _, ra, _ = wa_flow(g, R); rap = ra[:, (c0+1):end]
        ca = wa_cols(a, op.ia, op.ib); mn = 0.0; εm = 0.0
        for n in 1:20
            ru, rv, r0, r1 = wa_flow(g, R; t = 0.02n)
            rb = ra .* (r1 ./ r0)
            WA.wt_ring_first_guess!(w, ru, rv)
            ε = WA.wt_mass_closure!(w, ra, rb, dt); WA.wt_ssprk3!(U, w, W, dt)
            copyto!(face.G, view(w.Gr, :, face.segs .+ s0))
            ru2, rv2, _, _ = wa_flow(a, R; t = 0.02n)
            WA.wt_ring_first_guess!(wa, ru2, rv2)
            εa = WA.wt_mass_closure!(wa, rap, rb[:, (c0+1):end], dt; open = op)
            WA.wt_ssprk3!(Ua, wa, Wa, dt; open = op)
            εm = max(εm, abs(εa - ε) / abs(ε))
            ra = copy(w.rhod_end); rap = ra[:, (c0+1):end]
            mn = min(mn, minimum(minimum.(Ua)))
        end
        d = maximum(reldiff(Ua[m][:, ca], U[m][:, ca .+ c0]) for m in (rat === :limited ? (1, 3) : (1, 2, 3)))
        @printf("  annulus step %s/%s/%s cap %d: 20 steps, max rel diff from the disc %.1e, eps %.1e, min %.1e\n",
                rec, az, rat, cap, d, εm, mn)
        # the water has not reached the cut (the scheme's numerical front is below rounding)
        @test maximum(U[1][:, 1:(c0+a.off[op.ia])]) < 1e-16 * maximum(U[1])
        @test d < 1e-10
        @test mn >= 0.0
    end

    @testset "frozen rows keep their values; a constant mixing ratio holds; no cut = no change" begin
        _, a, _, _ = cutpair(0)
        fams = [WA.WTFamily([1])]
        ru, rv, ra, rb = wa_flow(a, R)
        op = WA.WTRingOpen(a; left = NQ, left_free = true)
        w = WA.WTRingWork(a, 1, fams)
        U = [2.0e-3 .* ra]; u0 = copy(U[1])
        WA.wt_ring_first_guess!(w, ru, rv)
        WA.wt_mass_closure!(w, ra, rb, 4.0; open = op)
        WA.wt_ssprk3!(U, w, Union{Nothing,Matrix{Float64}}[fill(3.0, a.nz, a.ncol)], 4.0; open = op)
        fr = wa_cols(a, 1, op.ia - 1); ca = wa_cols(a, op.ia, op.ib)
        @test U[1][:, fr] == u0[:, fr] && all(iszero, w.Fsed[1][:, fr])
        @test w.rhod_end[:, fr] == ra[:, fr]
        U = [2.0e-3 .* ra]
        WA.wt_ssprk3!(U, w, Union{Nothing,Matrix{Float64}}[nothing], 4.0; open = op)
        @test maximum(abs.(U[1][:, ca] ./ (2.0e-3 .* w.rhod_end[:, ca]) .- 1)) < 1e-12
        # a cut without open faces is the uncut code, bitwise
        g = wa_grid(0, 4); ru, rv, ra, rb = wa_flow(g, R)
        out = map((nothing, WA.WTRingOpen(g))) do o
            w = WA.WTRingWork(g, 1, fams); U = [1.0e-3 .* ra .* (1 .+ sin.(3 .* g.lam'))]
            WA.wt_ring_first_guess!(w, ru, rv)
            WA.wt_mass_closure!(w, ra, rb, 4.0; open = o)
            WA.wt_ssprk3!(U, w, Union{Nothing,Matrix{Float64}}[nothing], 4.0; open = o)
            (U[1], copy(w.Gr), copy(w.Gl), copy(w.Gz))
        end
        @test all(out[1] .== out[2])
        # a cut that is not whole cells, or that leaves nothing active, is refused
        @test_throws ArgumentError WA.WTRingOpen(a; left = 2)
        @test_throws ArgumentError WA.WTRingOpen(g; left = 2NQ, right = 2NQ)
    end

    @testset "a threaded cut step is bitwise the serial one; it allocates nothing" begin
        _, a, _, _ = cutpair(0)
        ru, rv, ra, rb = wa_flow(a, R)
        U0 = [1.0e-3 .* ra .* (1 .+ 0.5 .* cos.(a.lam'))]
        Wf = Union{Nothing,Matrix{Float64}}[fill(3.0, a.nz, a.ncol)]
        op = WA.WTRingOpen(a; left = NQ, left_free = true)
        step!(U, w, thr) = (WA.wt_ring_first_guess!(w, ru, rv; threaded = thr);
                            WA.wt_mass_closure!(w, ra, rb, 2.0; threaded = thr, open = op);
                            WA.wt_ssprk3!(U, w, Wf, 2.0; threaded = thr, open = op); nothing)
        res = map(((false, 0), (true, 7))) do (thr, nch)
            w = WA.WTRingWork(a, 1, [WA.WTFamily([1])]); w.nchunk[] = nch
            U = [copy(U0[1])]
            for _ in 1:5; step!(U, w, thr); end
            U[1]
        end
        @test res[1] == res[2]
        w = WA.WTRingWork(a, 1, [WA.WTFamily([1])]); U = [copy(U0[1])]
        al() = (step!(U, w, false); step!(U, w, false); @allocated step!(U, w, false))
        n = al()
        @printf("  allocations of one cut first guess + closure + step: %d bytes\n", n)
        @test n == 0
    end
end
