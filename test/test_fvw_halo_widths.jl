using Test
using Scythe
using Random

# The halo widths of the tile-local FV/DG condensate (`fvw_halo_widths`,
# src/water_transport_tile_run.jl): a tile's step on halos that hold the patch's values only as far
# as the widths say, and WRONG FINITE values beyond (a NaN is swallowed by a comparison and passes
# where a wrong value does not), is the patch's step bit for bit; with any one width one sub-column
# less it is not. In process, from the winds to the end of the sub-steps, on random fields. The
# same on workers, with the model's own fields: test_spectral_transport.jl.

const HW = Scythe

# families (lead first) and the captured column of each moment's fall speed: all fall (the lone lead
# as well: under :subcell its speed is read in the halo)
const HW_FAMS = [[1], [2, 3], [4, 5, 6, 7]]
const HW_WCOL = [7, 1, 2, 3, 4, 5, 6]
const HW_NCAP = 9                                   # two captured energies nobody pulls

hw_widths(recon, lim, threeD) =
    HW.fvw_halo_widths(HW_FAMS, HW_WCOL, recon, lim, threeD ? HW.FVW_NAUX3 : HW.FVW_NAUX, HW_NCAP)

# a patch of random step inputs: moments with holes and decades of amplitude (`:rough`), or
# within 30 % of a constant (`:filled`)
function hw_patch(rng; threeD, periodic, cyl, rough, ncx = 12, ncy = 2, ncz = 3, fall = 1.0)
    ax = HW.WTAxis(0.0, 3.0e3 * ncx, ncx; periodic, cylindrical = cyl)
    az = HW.WTAxis(0.0, 750.0 * ncz, ncz)
    g = threeD ? HW.WTGrid(ax, HW.WTAxis(0.0, 3.0e3 * ncy, ncy; periodic), az) : HW.WTGrid(ax, az)
    nz, nc = g.nz, g.ncol
    aux = Dict(n => zeros(nz, nc) for n in (:u0, :u1, :v0, :v1, :rd0, :rd1))
    for n in (:rd0, :rd1); aux[n] .= 1.0 .+ 0.02 .* rand(rng, nz, nc); end
    aux[:rd1] .= aux[:rd0] .* (1.0 .+ 1.0e-4 .* randn(rng, nz, nc))
    for n in (:u0, :u1, :v0, :v1); aux[n] .= 12.0 .* randn(rng, nz, nc); end
    # decades of amplitude from element to element in x
    e = [10.0^(-3.0 * rand(rng)) for _ in 1:ncx]
    amp = [e[(HW._wt_ij(g, c)[1] - 1) ÷ 3 + 1] for _ in 1:nz, c in 1:nc]
    U = map(1:7) do m
        s = m in (3, 5, 6, 7) ? 1.0e4 : 1.0e-3
        rough ? s .* amp .* (rand(rng, nz, nc) .> 0.2) .* rand(rng, nz, nc) :
                s .* (1.0 .+ 0.3 .* rand(rng, nz, nc))
    end
    W = Union{Nothing,Matrix{Float64}}[HW_WCOL[m] == 0 ? nothing : fall .* (1.0 .+ 9.0 .* rand(rng, nz, nc)) for m in 1:7]
    return (; g, aux, U, W)
end

hw_work(g, recon, lim, rat) = HW.WTWork(g, 7, [HW.WTFamily(f) for f in HW_FAMS]; reconstruction = recon,
                                        dg_limiter = lim, ratio_reconstruction = rat)

# `_fvw_k_load!`'s and `_fvw_first_guess!`'s mass fluxes
function hw_guess!(w, a)
    g = w.grid
    HW.wt_face_values_x!(w.Gx0, 0.5 .* (a[:rd0] .* a[:u0] .+ a[:rd1] .* a[:u1]), g)
    g.threeD && HW.wt_face_values_y!(w.Gy0, 0.5 .* (a[:rd0] .* a[:v0] .+ a[:rd1] .* a[:v1]), g)
    g.ax.cylindrical && (w.Gx0 .*= g.ax.a')
    return nothing
end

# the step whose outflow Courant number is 0.4 per sub-step
function hw_dt(p, nsub)
    w = hw_work(p.g, :plm, :mood_outflow, :limited)
    hw_guess!(w, p.aux)
    c(dt) = (HW.wt_mass_closure!(w, p.aux[:rd0], p.aux[:rd1], dt); HW._wt_ph_rhoend!(w, 1, p.g.ncol, dt);
             HW.wt_courant(w, p.W, dt))
    dt = 0.1
    for _ in 1:6
        dt *= 0.4 * nsub / c(dt)
    end
    return dt
end

# the patch step (`_fvw_substeps!`): the new moments and the last sub-step's sedimentation ledger
function hw_patch_step(p, dt, recon, lim, rat, nsub)
    w = hw_work(p.g, recon, lim, rat)
    hw_guess!(w, p.aux)
    HW.wt_mass_closure!(w, p.aux[:rd0], p.aux[:rd1], dt)
    U = copy.(p.U)
    for j in 1:nsub
        HW.wt_ssprk3!(U, w, p.W, dt / nsub)
        j < nsub && copyto!(w.rhod_a, w.rhod_end)
    end
    return U, w
end

# local columns farther than `width` sub-columns from the tile's own range, and the spoiling of them
hw_far(m, width) = [(i - 1) * m.ny + j for i in eachindex(m.gidx)
                    if (first(m.own) - i > width || i - last(m.own) > width) for j in 1:m.ny]
function hw_spoil!(rng, A, m, width)
    s = maximum(abs, A)
    for c in hw_far(m, width), k in axes(A, 1)
        A[k, c] = (A[k, c] + 0.2 * s * rand(rng)) * (0.2 + 4.8 * rand(rng))
    end
    return A
end

# The same step on tiles, every halo value beyond `hw` spoiled at the step's start and after every
# exchange; the exchange after the last stage left out (`drop`) and that halo spoiled whole.
function hw_tiles_equal(rng, p, recon, lim, rat, nsub, hw; cells = [4, 3, 5])
    g = p.g; dt = hw_dt(p, nsub)
    Ug, wg = hw_patch_step(p, dt, recon, lim, rat, nsub)
    maps = HW.WTTileMap[]
    a = 1
    for n in cells
        push!(maps, HW.wt_tile_map(a, a + 3n - 1, g.nx, g.ny, g.nz, g.ax.periodic)); a += 3n
    end
    nt = length(maps)
    pw = hw_work(g, recon, lim, rat)
    works = [HW.wt_tile_work(pw, m) for m in maps]
    loc(A, m, width) = hw_spoil!(rng, HW.wt_tile_cols!(zeros(g.nz, length(m.gidx) * g.ny), A, m), m, width)
    col = Dict(:u0 => HW.FVW_U0, :u1 => HW.FVW_U1, :rd0 => HW.FVW_RD0, :rd1 => HW.FVW_RD1,
               :v0 => HW.FVW_V0, :v1 => HW.FVW_V1)
    as = [Dict(n => loc(A, m, col[n] <= length(hw.aux) ? hw.aux[col[n]] : 0) for (n, A) in p.aux) for m in maps]
    Us = [[loc(p.U[k], m, hw.post[k]) for k in 1:7] for m in maps]
    Ws = [Union{Nothing,Matrix{Float64}}[p.W[k] === nothing ? nothing : loc(p.W[k], m, hw.cap[HW_WCOL[k]]) for k in 1:7]
          for m in maps]
    foreach(hw_guess!, works, as)
    sums = [HW.wt_tile_closure_sums!(works[t], maps[t], as[t][:rd0], as[t][:rd1]) for t in 1:nt]
    ε = HW.wt_closure_eps(g, reduce(vcat, first.(sums)), reduce(vcat, last.(sums)), dt)
    rates = [HW.wt_tile_closure_rates!(works[t], maps[t], as[t][:rd1], dt, ε) for t in 1:nt]
    colU, colV = HW.wt_closure_sweep!(pw, (reduce(vcat, getindex.(rates, i)) for i in 1:3)...)
    fy(v, m) = g.threeD ? HW.wt_tile_colfy(v, m) : Float64[]
    for (t, m) in enumerate(maps)
        HW.wt_tile_closure_apply!(works[t], m, HW.wt_tile_colfx(colU, m), HW.wt_tile_colfx(pw.colU0, m),
                                  fy(colV, m), fy(pw.colV0, m), as[t][:rd1], dt, ε)
    end
    ts = HW.WTTileSet(works, maps)
    plans = Dict(v => HW.wt_halo_plan(maps, v) for v in unique(hw.stage))
    for j in 1:nsub
        for t in 1:nt
            HW.wt_tile_prepare!(works[t], maps[t], Us[t], Ws[t], dt / nsub)
        end
        for stage in 1:3
            stage == 3 && foreach(w -> HW._wt_ph_rhomean!(w, 1, w.grid.ncol), works)
            Uin = [stage == 1 ? Us[t] : works[t].u1 for t in 1:nt]
            rh = [stage == 1 ? w.rhod_a : stage == 2 ? w.rhod_end : w.rhod_s for w in works]
            HW.wt_tiles_stage!(ts, Uin, rh, Ws, Us, stage, dt / nsub)
            last_one = stage == 3 && j == nsub
            for k in 1:7
                arr = [(stage < 3 ? works[t].u1 : Us[t])[k] for t in 1:nt]
                last_one || HW.wt_halo_exchange!([[A] for A in arr], plans[hw.stage[k]])
                foreach((A, m) -> hw_spoil!(rng, A, m, last_one ? 0 : hw.stage[k]), arr, maps)
            end
        end
        j < nsub && foreach(w -> copyto!(w.rhod_a, w.rhod_end), works)
    end
    own(A, B, m) = all(view(A, :, c) == view(B, :, HW._wt_tile_gcol(m, c)) for c in HW._wt_tile_owncols(m))
    return all(own(Us[t][k], Ug[k], maps[t]) && own(works[t].Fsed[k], wg.Fsed[k], maps[t]) for t in 1:nt for k in 1:7)
end

# bitwise cases of `n` random states (half rough, half filled) of one configuration
function hw_count(hw, n; threeD, periodic, cyl = false, recon, lim = :mood_outflow, rat = :limited, nsub = 1,
                  rough = nothing, fall = 1.0)
    count(1:n) do seed
        rng = MersenneTwister(seed)
        p = hw_patch(rng; threeD, periodic, cyl, rough = something(rough, isodd(seed)), fall)
        hw_tiles_equal(rng, p, recon, lim, rat, nsub, hw)
    end
end

const HW_CONFIGS = [(; recon, lim, rat, nsub) for (recon, lim) in ((:dg, :mood_outflow), (:dg, :subcell), (:dg, :mood), (:dg, :none), (:plm, :mood_outflow))
                    for rat in (:limited, :continuous, :upwind) for nsub in (1, 2)]
const HW_GRIDS = [(; threeD = false, periodic = true), (; threeD = false, periodic = false),
                  (; threeD = false, periodic = false, cyl = true),
                  (; threeD = true, periodic = true), (; threeD = true, periodic = false)]

@testset "tile halo widths of the FV/DG condensate" begin
    @testset "widths by field" begin
        w = hw_widths(:dg, :mood_outflow, true)
        @test w.post == w.stage == [6, 6, 2, 6, 2, 2, 2]
        @test w.cap == [0, 1, 0, 1, 1, 1, 0, 0, 0]           # a lead's fall speed and the energies: none
        @test [w.aux[c] for c in (HW.FVW_RD0, HW.FVW_RD1, HW.FVW_U0, HW.FVW_U1)] == fill(9, 4)
        @test [w.aux[c] for c in (HW.FVW_V0, HW.FVW_V1)] == [6, 6]
        @test [w.aux[c] for c in (HW.FVW_W0, HW.FVW_W1, HW.FVW_KH)] == [0, 0, 0]
        f = hw_widths(:plm, :mood_outflow, false)
        @test f.post == fill(2, 7) && maximum(f.aux) == 3
        # a limiter the stencils were not derived for keeps the uniform halo
        s = hw_widths(:dg, :zhangshu, true)
        @test all(==(HW.WT_TILE_HALO), vcat(s.post, s.aux, s.cap)) && all(==(HW.WT_TILE_STAGE_HALO), s.stage)
        # :subcell: the default's widths but for the fall speeds, the leads' included
        s = hw_widths(:dg, :subcell, true)
        @test (s.post, s.aux, s.stage) == (w.post, w.aux, w.stage)
        @test s.cap == [2, 2, 2, 2, 2, 2, 1, 0, 0]
        # a fall-speed column shared by a lead and a non-lead moment is pulled
        @test HW.fvw_halo_widths([[1, 2]], [1, 1], :dg, :mood_outflow, HW.FVW_NAUX, 1).cap == [1]
        @test maximum(vcat(w.post, w.aux, w.cap, f.post, f.aux)) <= HW.WT_TILE_HALO
    end
    @testset "wrong values beyond the widths change no bit: $(gr), $(c)" for gr in HW_GRIDS, c in HW_CONFIGS
        @test hw_count(hw_widths(c.recon, c.lim, gr.threeD), 6; gr..., c...) == 6
    end
    # The control: one sub-column less, of any class, and some state is not reproduced (the test sees
    # a halo that is too narrow). Many states: the outermost columns reach the result only through a
    # limiter that acts next to the tile's edge.
    @testset "one sub-column less is seen: $(recon), $(lim)" for (recon, lim) in ((:dg, :none), (:dg, :mood_outflow), (:dg, :subcell), (:plm, :mood_outflow))
        gr = (; threeD = false, periodic = true)
        w = hw_widths(recon, lim, false)
        less(field, cols) = (x = deepcopy(w); getfield(x, field)[cols] .-= 1; x)
        leads = first.(HW_FAMS); others = setdiff(1:7, leads)
        mass = [HW.FVW_RD0, HW.FVW_RD1, HW.FVW_U0, HW.FVW_U1]
        cases = ["lead, stage" => less(:stage, leads), "others, input" => less(:post, others),
                 "others, stage" => less(:stage, others), "fall speeds" => less(:cap, findall(>(0), w.cap))]
        # (:subcell reads the fall speeds 2 out only where θ(2) < 1: seldom, less so in a slow fall)
        lim === :subcell && append!(cases, ["fall speed, lone lead" => less(:cap, [HW_WCOL[1]]),
            "slow fall speeds, leads" => less(:cap, HW_WCOL[leads[2:end]]), "slow fall speeds, others" => less(:cap, HW_WCOL[others])])
        # (the outermost dry density and wind change few states: the unlimited DG shows them)
        lim in (:mood_outflow, :subcell) && recon === :dg || push!(cases, "dry density and wind" => less(:aux, mass))
        n = 400
        for (name, x) in cases
            nb = hw_count(x, n; gr..., recon, lim, rough = true, fall = startswith(name, "slow") ? 0.02 : 1.0)
            @info "halo $(recon) $(lim), $(name) one less: $(nb) of $(n) states bitwise"
            @test nb < n
        end
        @test hw_count(w, n; gr..., recon, lim, rough = true) == n
    end
end
