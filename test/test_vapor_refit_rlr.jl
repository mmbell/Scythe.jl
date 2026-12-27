# test/test_vapor_refit_rlr.jl -- the limited vapor refit on rings (numerics.vapor_refit = "limited" on
# RLR; src/vapor_refit_rlr.jl).
#
#   A. the operator on bare grids (one patch, a parent, a child's pinned border on either side, capped
#      rings): the full refit with the limiter off; conservative in the ring quadrature; no ring value
#      outside its box by more than the net, after the model's own transform.
#   B. refusals.
#   C. nested runs: the interface books, remote transport (a restart: test_bitwise_restart.jl).

using Test
using Scythe
using Springsteel
using Distributed
using LinearAlgebra
using Random

# nbr_run, nbr_rows and the layouts: the interface bookings' fixtures
isdefined(@__MODULE__, :nbr_run) || include("rlr_booking_helpers.jl")

const VRR = Scythe
const VRR_CB = Springsteel.CubicBSpline

function vrr_grid(; cells = 8, i0 = 0, dr = 5.0, bcl = VRR_CB.R1T1, bcr = VRR_CB.R1T1, nk = 8, cap = 0, vars = Dict("nu_v" => 1), kw...)
    return createGrid(SpringsteelGridParameters(; geometry = "RLR", iMin = i0 * dr, iMax = (i0 + cells) * dr,
        num_cells = cells, patchOffsetL = 3i0, BCL = Dict("nu_v" => bcl), BCR = Dict("nu_v" => bcr), vars,
        l_q = Dict("default" => 2.0), i_weight = :radial, max_ring_points = cap, kMin = 0.0, kMax = 4.0, kDim = 3nk,
        BCB = Dict("nu_v" => VRR_CB.R1T2), BCT = Dict("nu_v" => VRR_CB.R0), kw...))
end
vrr_nubar(g) = 5.0 .* exp.(-g.kbasis.data[1].mishPoints ./ 1.5)
vrr_values(g, B) = (g.spectral .= B; gridTransform!(g); copy(g.physical[:, 1, 1]))
vrr_load(g, f) = (g.physical[:, 1, 1] .= f; spectralTransform!(g); copy(g.spectral))
function vrr_weights(g)
    wr = vec(sum(g.ibasis.data[1, 1]._sb_matrix; dims = 1)); wz = vec(sum(g.kbasis.data[1]._sb_matrix; dims = 1))
    w = Float64[]
    for r in 1:g.params.iDim, _ in 1:(N = g.jbasis.data[r, 1].params.yDim)
        append!(w, (wr[r] / g.jbasis.data[r, 1].params.yDim) .* wz)
    end
    return w
end
# a moist layer whose top is a sharp edge, with a dry pocket off the axis; or a smooth field
function vrr_field(g, kind; xc = 0.35, mirror = 1.0)
    pts = getGridpoints(g); nb = vrr_nubar(g); L = g.params.iMax - g.params.iMin; f = zeros(size(pts, 1))
    for q in axes(pts, 1)
        r, l, z = pts[q, 1], mirror * pts[q, 2], pts[q, end]
        x = r * cos(l) - (g.params.iMin + xc * L); y = r * sin(l)
        pocket = kind === :axisym ? r - g.params.iMin - 0.4L : hypot(x, 1.3y - 0.1L) - 0.25L
        f[q] = kind === :smooth ? 1.0e-3 * cos(pi * (r - g.params.iMin) / L) :
               0.05 + 6.0 * 0.5 * (1 + tanh((2.0 - z) / 0.3)) * 0.5 * (1 + tanh(pocket / 3.0)) - nb[mod1(q, length(nb))]
    end
    return f
end
# a child's border data: the trio of the free fit of f, k <= kc, times (1 + eps)
function vrr_pin!(g, f, eps; kc = 12)
    g.ibasis.data[1, 1]._ahat_bc || return nothing
    right = haskey(g.params.BCR["nu_v"], "R3X"); gp = g.params
    free = vrr_grid(; cells = gp.num_cells, i0 = gp.patchOffsetL ÷ 3, bcl = right ? VRR_CB.R1T1 : VRR_CB.R0, bcr = right ? VRR_CB.R0 : VRR_CB.R1T1)
    B = vrr_load(free, f); n = gp.b_iDim; ns = 1 + 2 * (gp.iDim + gp.patchOffsetL)
    for z in 1:gp.b_kDim, s in 1:ns
        c = (z - 1) * ns + s
        h = Springsteel._get_wavenumber_ahat(g, 1, c - 1); h .= 0.0
        s ÷ 2 <= kc || continue
        a = VRR_CB.SAtransform(free.ibasis.data[1, 1], B[(c-1)*n+1:c*n, 1])
        q = right ? (n-2:n) : (1:3)
        h[q] .= a[q] .* (1 + eps)
    end
    return nothing
end
# lowest value of the free vertical coefficients at the ring points
function vrr_levels(r, B, g)
    VRR.vapor_refit_start!(r, B, g); L = r.lim; n = r.li.n; m = r.lk.m; y = zeros(n * r.ns * m)
    VRR._vr_bc!(y, r.li, r.c, 1, r.ns * m, true)
    for s in 1:r.ns, a in 1:m, i in 1:n; L.xf[i, a, s] = y[i+n*((s-1)+r.ns*(a-1))]; end
    return minimum(VRR._vrr_values!(zeros(L.npt, m), L, L.xf, m) .+ r.bar[r.lk.rL+1:r.lk.rL+m]')
end
function vrr_child(side)
    g = side === :right ? vrr_grid(; bcr = VRR_CB.R3X) : vrr_grid(; i0 = 4, bcl = VRR_CB.R3X)
    vrr_register!(g)
    return g
end
vrr_cases() = [("one patch", vrr_grid()), ("a parent (rings from 13)", vrr_grid(; i0 = 4, bcl = VRR_CB.R0)),
               ("rings capped at 40 points", vrr_grid(; cap = 40)),
               ("child, right border", vrr_child(:right)), ("child, left border", vrr_child(:left))]
vrr_register!(g) = (n = 1 + 2 * (g.params.iDim + g.params.patchOffsetL);
    for c in 0:(n * g.params.b_kDim - 1); Springsteel._set_wavenumber_ahat!(g, 1, c, zeros(g.params.b_iDim), n * g.params.b_kDim); end)

# one step of the refit: state n from the load of f0, end state f = state n + d
function vrr_step(g, f0, d; trio = 0.0, limit = true)
    r = VRR.vapor_refit_ring_build(g, 1, vrr_nubar(g); icols = [[1, 2, 3]])
    vrr_pin!(g, f0, 0.0)
    B0 = vrr_load(g, f0); VRR.vapor_refit_start!(r, B0, g); v0 = vrr_values(g, B0)
    f = v0 .+ d; Bf = vrr_load(g, f)
    vrr_pin!(g, f0, trio); full = vrr_values(g, Bf)
    B = copy(Bf); VRR.vapor_refit_apply!(r, B, g; limit)
    return (; r, v0, f, Bf, B, full, lim = vrr_values(g, B))
end

@testset "limited vapor refit on rings" begin

@testset "A. the operator: $(name)" for (name, g) in vrr_cases()
    rng = MersenneTwister(1); W = vrr_weights(g); nb = repeat(vrr_nubar(g), g.params.jDim)
    pinned = g.ibasis.data[1, 1]._ahat_bc
    # every change whole: the full refit, moving trio included
    q = vrr_step(g, vrr_field(g, :edge), 1.0e-2 .* randn(rng, length(nb)); trio = 1.0e-3, limit = false)
    @test maximum(abs, q.lim .- q.full) <= 1.0e-11 * maximum(abs, q.full)
    @test maximum(abs, q.full .- q.f) > 1.0e-2
    # a state that stands still is its own safe state (the start's coefficients are the model's)
    let f0 = vrr_field(g, :edge), r = VRR.vapor_refit_ring_build(g, 1, vrr_nubar(g))
        vrr_pin!(g, f0, 0.0); B = vrr_load(g, f0); VRR.vapor_refit_start!(r, B, g); c0 = copy(r.c)
        Bn = vrr_load(g, vrr_values(g, B)); VRR.vapor_refit_apply!(r, Bn, g)
        V = r.x[3][1:length(c0)]; VRR.vapor_refit_start!(r, Bn, g)
        @test maximum(abs, r.c .- c0 .- V) <= 1.0e-11 * maximum(abs, c0)
    end
    # limited: conservative; the border face's gain is what the load does not show
    f0 = vrr_field(g, :edge)
    s = vrr_step(g, f0, 1.0e-3 .* randn(rng, length(nb)); trio = 1.0e-4)
    @test maximum(abs, s.lim .- s.full) > 1.0e-3
    m(f) = dot(W, f); scale = dot(W, abs.(s.f .+ nb))
    k0(B) = (n = g.params.b_iDim; ns = 1 + 2 * (g.params.iDim + g.params.patchOffsetL);
             sum(sum(view(B, ((z-1)*ns*n+1):((z-1)*ns*n+n), 1)) for z in 1:g.params.b_kDim))
    if !pinned
        @test abs(m(s.lim) - m(s.f)) <= 1.0e-12 * scale
        @test all(iszero, s.r.gain)
    else
        @test abs((m(s.lim) - k0(s.Bf)) - (m(s.lim) - k0(s.B) + sum(s.r.gain))) <= 1.0e-12 * scale
        @test abs(sum(s.r.gain)) > 1.0e-9 * scale
    end
    ns = s.r.ns; v0 = [s.r.vshare[(z-1)*ns+1, 1] for z in 1:g.params.b_kDim]
    @test abs(sum(v0)) <= 1.0e-12 * scale                 # a collar's vertical share: no net
    # a standing field refitted again and again, through the model's own transform: the change of the
    # minimum, of the field and of the free vertical coefficients on the rings (what the limiter bounds)
    digs = map((false, true)) do lim
        r = VRR.vapor_refit_ring_build(g, 1, vrr_nubar(g)); vrr_pin!(g, f0, 0.0)
        B = vrr_load(g, f0); lo0, hi0 = extrema(vrr_values(g, B) .+ nb); c0 = vrr_levels(r, B, g); lo = 0.0; cl = 0.0
        for _ in 1:60
            VRR.vapor_refit_start!(r, B, g)
            Bn = vrr_load(g, vrr_values(g, B)); lim && VRR.vapor_refit_apply!(r, Bn, g)
            B = Bn; lo = min(lo, minimum(vrr_values(g, B) .+ nb) - lo0); cl = min(cl, vrr_levels(r, B, g) - c0)
        end
        (lo, cl) ./ (hi0 - lo0)
    end
    println("  limited refit on rings, $(name): lowest change of the minimum in 60 refits, full ", digs[1], ", limited ", digs[2])
    @test digs[1][1] < -5.0e-2 && digs[1][2] < -5.0e-2
    @test digs[2][1] > -1.0e-2 && digs[2][2] > -1.0e-4
end

@testset "B. configuration and refusals" begin
    od = ["output.dir=$(mktempdir())"]; on = ["numerics.vapor_refit=limited"]
    tc = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
    rlr = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "examples", "rlr.toml")
    msg(f) = try; f(); ""; catch e; sprint(showerror, e); end
    ms = first(build_nest(build_model(load_config(tc, rlr; set = vcat(od, on)))))
    @test all(m -> VRR.vapor_refit_mode(m.options) === :limited && m.grid_params.geometry == "RLR", ms)
    @test all(m -> VRR.validate_vapor_refit(m) === nothing, ms)
    # one radial spline for every wavenumber is what the operator is built on
    one = ["grid.boundaries=[0.0,160.0e3]", "grid.num_cells=[16]"]
    for key in ("wavenumber_cut=ring_zeros", "axis_regularity=true")
        cfg = load_config(tc, rlr; set = vcat(od, one, on, ["numerics.$(key)"]))
        @test occursin("radial spline per wavenumber", msg(() -> VRR.validate_vapor_refit(build_model(cfg))))
    end
    @test !("RL" in VRR.VAPOR_REFIT_GEOMETRIES)
end

@testset "C. runs" begin
    added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        tmp = mktempdir(); lim = ["numerics.vapor_refit=limited"]; relax = ["numerics.nest_border_relax=0.9"]
        # a sharp dry sector across the first junction, off the axis
        function edge!(paths)
            for path in paths
                df = CSV.read(path, DataFrame)
                x = df.r .* cos.(df.l) .- 4.0e4; y = df.r .* sin.(df.l) .- 8.0e3
                df.nu_v .-= 4.0e-3 .* exp.(-df.z ./ 2.5e3) .* 0.5 .* (1 .+ tanh.((1.5e4 .- hypot.(x, y)) ./ 2.0e3))
                CSV.write(path, df)
            end
        end
        run(name, layout; extra = String[], wpp = [1, 1], kw...) =
            nbr_run(joinpath(tmp, name), layout; wpp, extra = vcat(NBR_ON, extra), tweak! = edge!, kw...)
        rows(r, lab) = nbr_rows(r.dirs[1], "limited vapor refit, " * lab)
        same(a, b) = all(a.spectral[i] == b.spectral[i] for i in eachindex(a.spectral))
        full = run("full", "pair"; extra = relax); on = run("on", "pair"; extra = vcat(relax, lim))
        @testset "the books, $(lab)" for (lab, r) in (("relaxed", () -> on), ("reset", () -> run("reset", "pair"; extra = lim)),
                ("chain, relaxed", () -> run("chain", "chain"; extra = vcat(relax, lim), wpp = [1, 1, 1])))
            b = r(); y = rows(b, lab)
            @test all(v -> all(isfinite, v), b.physical)
            @test y.dry < NBR_TOL.dry && y.energy < NBR_TOL.energy && y.water < NBR_TOL.water
            @test occursin("vapor_refit cost", read(joinpath(b.dirs[1][1], "scythe_out.log"), String))
        end
        @test !same(full, on)
        x = rows(full, "relaxed, full refit"); y = rows(on, "relaxed, again")
        @test y.water < 1.5 * x.water
        @testset "a parent on two workers, shared and remote" begin
            a = run("sh", "pair"; extra = vcat(relax, lim), wpp = [1, 2])
            b = run("rm", "pair"; extra = vcat(relax, lim), wpp = [1, 2], transport = :remote)
            @test same(a, b)
            v(r, i) = view(r.physical[i], :, on.vars["nu_v"], 1); sc = maximum(maximum(abs, v(on, i)) for i in 1:2)
            @test all(maximum(abs, v(a, i) .- v(on, i)) <= 1.0e-8 * sc for i in 1:2)
        end
    finally
        rmprocs(added)
    end
end
end
