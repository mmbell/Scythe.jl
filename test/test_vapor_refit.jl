# test/test_vapor_refit.jl -- the limited refit of the vapor slot (numerics.vapor_refit = full |
# limited, options[:vapor_refit]; src/vapor_refit.jl).
#
#   A. the operator on bare grids (x-z walls, x-z periodic, axisymmetric, a child's pinned border,
#      RRR): equal to the model's full refit where the filter makes no new extremum; conservative in
#      the mish quadrature; no coefficient of the full vapor outside the range of the safe state's
#      neighbours; the interface books of a child (open face) and of a parent (collar).
#   B. configuration and refusals.
#   C. runs (workers, shared and remote transport, restarts, nests): see the testset names.

using Test
using Scythe
using Springsteel
using Distributed
using LinearAlgebra
using Random

const VRT = Scythe
const VRT_CB = Springsteel.CubicBSpline

function vrt_grid(geom; bcl = VRT_CB.R1T1, bcr = VRT_CB.R1T1, weight = :none, ni = 14, nj = 7, nk = 12,
                  xmin = 0.0, lq = 2.0)
    var = Dict("nu_v" => 1)
    kw = (; geometry = geom, iMin = xmin, iMax = xmin + 14.0, num_cells = ni, BCL = Dict("nu_v" => bcl),
          BCR = Dict("nu_v" => bcr), kMin = 0.0, kMax = 6.0, kDim = 3nk, vars = var,
          BCB = Dict("nu_v" => VRT_CB.R1T2), BCT = Dict("nu_v" => VRT_CB.R0),
          l_q = Dict("default" => lq))
    geom == "RRR" && (kw = merge(kw, (; jMin = 0.0, jMax = 7.0, jDim = 3nj,
                                      BCU = Dict("nu_v" => VRT_CB.PERIODIC), BCD = Dict("nu_v" => VRT_CB.PERIODIC))))
    weight === :none || (kw = merge(kw, (; i_weight = weight)))
    return createGrid(SpringsteelGridParameters(; kw...))
end

# the model's own solve of the B in column 1: values at the mish points
vrt_values(g, B) = (g.spectral .= B; gridTransform!(g); copy(g.physical[:, 1, 1]))
vrt_load(g, f) = (g.physical[:, 1, 1] .= f; spectralTransform!(g); copy(g.spectral))
# mish quadrature weights, the census's measure
function vrt_weights(g)
    p = g.params
    rrr = p.geometry == "RRR"
    wi = vec(sum((rrr ? g.ibasis.data[1, 1, 1] : g.ibasis.data[1, 1])._sb_matrix; dims = 1))
    wk = vec(sum((rrr ? g.kbasis.data[1, 1, 1] : g.kbasis.data[1])._sb_matrix; dims = 1))
    wj = rrr ? vec(sum(g.jbasis.data[1, 1, 1]._sb_matrix; dims = 1)) : [1.0]
    return [wi[i] * wj[j] * wk[k] for k in eachindex(wk), j in eachindex(wj), i in eachindex(wi)][:]
end
vrt_nubar(g) = (z = getGridpoints(g)[1:g.params.kDim, end]; 5.0 .* exp.(-z ./ 1.5))

# a steady sharp field (moist layer below z = 2 left, dry right), or a smooth one
function vrt_field(g, kind)
    pts = getGridpoints(g); nb = vrt_nubar(g); kD = g.params.kDim
    f = zeros(size(pts, 1))
    L = g.params.iMax - g.params.iMin
    for q in axes(pts, 1)
        x = (pts[q, 1] - g.params.iMin) / L; z = pts[q, end]
        y = size(pts, 2) == 3 ? pts[q, 2] / 7.0 : 0.0
        f[q] = kind === :smooth ? 1.0e-3 * cos(2pi * x) * (1 + 0.1cos(2pi * y)) :
               (z < 2.0 && 0.2 < x < 0.6 && y < 0.6 ? 8.0 : 0.05) - nb[mod1(q, kD)]
    end
    return f
end

vrt_cases() = [("x-z walls", vrt_grid("RiRk")),
               ("x-z periodic", vrt_grid("RiRk"; bcl = VRT_CB.PERIODIC, bcr = VRT_CB.PERIODIC)),
               ("axisymmetric", vrt_grid("RiRk"; weight = :radial)),
               ("child, right border", vrt_grid("RiRk"; bcr = VRT_CB.R3X, weight = :radial)),
               ("child, left border", vrt_grid("RiRk"; bcl = VRT_CB.R3X, xmin = 14.0, weight = :radial)),
               ("RRR", vrt_grid("RRR"; bcl = VRT_CB.PERIODIC, bcr = VRT_CB.PERIODIC))]

# border data of a child: the trio of the free fit of `f` in every vertical block, shifted by `eps`
function vrt_pin!(g, f, eps)
    g.ibasis.data[1, 1]._ahat_bc || return nothing
    right = haskey(g.params.BCR["nu_v"], "R3X")
    free = vrt_grid("RiRk"; xmin = g.params.iMin, weight = :radial)
    B = vrt_load(free, f); n = g.params.b_iDim
    for z in 1:g.params.b_kDim
        a = VRT_CB.SAtransform(free.ibasis.data[z, 1], B[(z-1)*n+1:z*n, 1])
        h = g.ibasis.data[z, 1].ahat; h .= 0.0
        r = right ? (n-2:n) : (1:3)
        h[r] .= a[r] .* (1 + eps)
    end
    return nothing
end

const VRT_TC = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
const VRT_RLR = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "examples", "rlr.toml")
const VRT_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
const VRT_ON = ["numerics.vapor_refit=limited"]
const VRT_BOOK = ["numerics.nest_interface_bookings=conservative"]
const VRT_RELAX = ["numerics.nest_border_relax=0.9"]

@testset "limited vapor refit" begin

@testset "A. the operator: $(name)" for (name, g) in vrt_cases()
    rng = MersenneTwister(1)
    W = vrt_weights(g); nb = vrt_nubar(g)
    icols = [[1, 2, 3]]
    pinned = g.params.geometry == "RiRk" && g.ibasis.data[1, 1]._ahat_bc
    # one step of the refit: state n from the load of f0, end state f = state n + d
    function step(f0, d; trio = 0.0, limit = true)
        r = VRT.vapor_refit_build(g, 1, nb; icols = g.params.geometry == "RRR" ? Vector{Int}[] : icols)
        vrt_pin!(g, f0, 0.0)
        B0 = vrt_load(g, f0)
        VRT.vapor_refit_start!(r, B0, g)
        v0 = vrt_values(g, B0)
        f = v0 .+ d
        Bf = vrt_load(g, f)
        vrt_pin!(g, f0, trio)
        full = vrt_values(g, Bf)
        B = copy(Bf)
        VRT.vapor_refit_apply!(r, B, g; limit)
        return (; r, v0, f, Bf, B, full, lim = vrt_values(g, B))
    end
    f0 = vrt_field(g, :smooth)
    s = step(f0, 1.0e-6 .* f0; trio = 1.0e-6)
    @test maximum(abs, s.full .- s.f) > 1.0e-9
    rel = maximum(abs, s.lim .- s.full)
    if g.params.i_weight === :radial && g.params.iMin == 0.0
        # the radially weighted filter raises a maximum that stands on the axis: a new extremum, cut
        x = getGridpoints(g)[:, 1]
        @test maximum(s.full[x .< 0.5]) > maximum(s.lim[x .< 0.5])
    else
        @test rel <= 1.0e-12 * maximum(abs, f0 .+ 5.0)                       # nothing to limit
    end
    # every flux whole: the full refit, on the sharp field too, moving trio included
    let q = step(vrt_field(g, :edge), 1.0e-2 .* randn(rng, length(f0)); trio = 1.0e-3, limit = false)
        @test maximum(abs, q.lim .- q.full) <= 1.0e-12 * maximum(abs, q.full)
        @test maximum(abs, q.full .- q.f) > 1.0e-2
    end

    f0 = vrt_field(g, :edge); d = 1.0e-3 .* randn(rng, length(f0))
    s = step(f0, d; trio = 1.0e-4)
    @test maximum(abs, s.lim .- s.full) > 1.0e-4                            # limited here
    # conservation: the domain integral moves by the border face's flux only
    m(f) = dot(W, f); scale = dot(W, abs.(s.f .+ repeat(nb, length(s.f) ÷ length(nb))))
    if !pinned
        @test abs(m(s.lim) - m(s.f)) <= 1.0e-13 * scale
        @test all(iszero, s.r.gain)
    else
        # the pin error the model measures, I a - sum B, plus the open face's flux
        IaB = m(s.lim) - sum(s.B); IaBf = m(s.lim) - sum(s.Bf)
        @test abs(IaBf - (IaB + sum(s.r.gain))) <= 1.0e-13 * scale
        @test abs(sum(s.r.gain)) > 1.0e-9 * scale
    end
    # a collar's vertical share moves between blocks: no net
    g.params.geometry == "RRR" || (@test abs(sum(s.r.vshare)) <= 1.0e-13 * scale;
                                   @test maximum(abs, s.r.vshare) > 1.0e-9 * scale)
    # repeated refits of a standing field: the full refit digs, the limited one does not
    digs = map((false, true)) do lim
        r = VRT.vapor_refit_build(g, 1, nb)
        vrt_pin!(g, f0, 0.0)
        B = vrt_load(g, f0)
        a0 = minimum(vrt_values(g, B) .+ repeat(nb, length(f0) ÷ length(nb)))
        for _ in 1:200
            VRT.vapor_refit_start!(r, B, g)
            Bn = vrt_load(g, vrt_values(g, B))
            lim && VRT.vapor_refit_apply!(r, Bn, g)
            B = Bn
        end
        minimum(vrt_values(g, B) .+ repeat(nb, length(f0) ÷ length(nb))) - a0
    end
    @info name digs
    @test digs[2] >= -1.0e-9
    @test digs[1] < digs[2]
end

@testset "A. the limiter: one line, $(name)" for (name, lo_, hi_, line) in (
        ("d2 ground, natural lid", false, false, g -> VRT.VRLeg(g.kbasis.data[1], "k")),
        ("Neumann walls", false, false, g -> VRT.VRLeg(g.ibasis.data[1, 1], "i")),
        ("child, right border", false, true, _ -> VRT.VRLeg(vrt_grid("RiRk"; bcr = VRT_CB.R3X, weight = :radial).ibasis.data[1, 1], "i")),
        ("child, left border", true, false, _ -> VRT.VRLeg(vrt_grid("RiRk"; bcl = VRT_CB.R3X, xmin = 14.0, weight = :radial).ibasis.data[1, 1], "i")),
        ("periodic", true, true, _ -> VRT.VRLeg(vrt_grid("RiRk"; bcl = VRT_CB.PERIODIC, bcr = VRT_CB.PERIODIC).ibasis.data[1, 1], "i")))
    # lo_, hi_: beyond the first / last free coefficient stands a value of the field (the periodic image,
    # the pinned trio). What a boundary condition makes of the coefficient it eliminates, or a natural
    # end's extrapolation, is none and must not widen the range.
    leg = line(vrt_grid("RiRk"))
    rng = MersenneTwister(2); wk = [zeros(3 * (leg.n + 1)) for _ in 1:3]
    closed = !(leg.pinL || leg.pinR); worst = 0.0; books = 0.0
    for _ in 1:200
        s = randn(rng, 3, leg.m, 1); D = 0.5 .* randn(rng, 3, leg.m, 1)
        closed && (D .-= sum(D .* leg.W'; dims = 2) ./ sum(leg.W))       # a closed line's change
        S = zeros(3 * leg.n); VRT._vr_bc!(S, leg, vec(s), 3, 1, true)
        F = reshape(S, 3, leg.n)
        leg.pinL && (F[:, 1:3] .= randn(rng, 3, 3)); leg.pinR && (F[:, end-2:end] .= randn(rng, 3, 3))
        out = VRT.vapor_refit_limit!(vec(copy(D)), leg, S, zeros(leg.n), 3, 1, wk)
        new = reshape(vec(s) .+ out, 3, leg.m)
        for j in 1:leg.m, b in 1:3
            q = j + leg.rL
            lo, hi = extrema((F[b, q], j > 1 || lo_ ? F[b, q-1] : F[b, q], j < leg.m || hi_ ? F[b, q+1] : F[b, q]))
            worst = max(worst, lo - new[b, j], new[b, j] - hi)
        end
        closed && (books = max(books, maximum(b -> abs(dot(leg.W, reshape(out, 3, leg.m)[b, :])), 1:3)))
    end
    @test worst <= 1.0e-12
    @test books < 1.0e-12
end

# A sharp layer standing at an end of the grid, refitted 4000 times (2000 s at ts 0.5). An end whose range was
# widened by an extrapolated neighbour ran away: a new maximum at the wall under a moist layer, a new
# minimum (negative vapor) at the wall under a dry one, 4 to 16 % of the edge.
@testset "A. a standing edge at an end: $(name)" for (name, kw, kind, lid) in (
        ("natural ground, moist", (;), :moist, false), ("natural ground, dry", (;), :dry, false),
        ("natural lid, moist", (;), :moist, true), ("natural lid, dry", (;), :dry, true),
        ("d2 ground, moist", (; bcb = VRT_CB.R1T2), :moist, false), ("d2 ground, dry", (; bcb = VRT_CB.R1T2), :dry, false),
        ("Neumann ground, dry", (; bcb = VRT_CB.R1T1), :dry, false),
        ("natural outer side", (; bcr = VRT_CB.R0), :side, false))
    o = (; bcb = VRT_CB.R0, bct = VRT_CB.R0, bcr = VRT_CB.R1T1, kw...)
    g = createGrid(SpringsteelGridParameters(; geometry = "RiRk", iMin = 0.0, iMax = 40.0, num_cells = 8,
        BCL = Dict("nu_v" => VRT_CB.R1T1), BCR = Dict("nu_v" => o.bcr), kMin = 0.0, kMax = 4.0, kDim = 24,
        vars = Dict("nu_v" => 1), BCB = Dict("nu_v" => o.bcb), BCT = Dict("nu_v" => o.bct), l_q = Dict("default" => 2.0)))
    nb = vrt_nubar(g); bar = repeat(nb, g.params.iDim); st(a, x, w) = 0.5 * (1 + tanh((a - x) / w))
    f0 = map(eachrow(getGridpoints(g))) do p
        x = p[1]; z = lid ? 4.0 - p[end] : p[end]
        0.05 + 6.0 * (kind === :side ? st(14.0, 40.0 - x, 3.0) * st(3.0, z, 0.3) :
                      st(-10.0, -abs(x - 14.0), 3.0) * (kind === :moist ? st(1.0, z, 0.15) :
                                                        (1 - st(1.0, z, 0.2)) * st(2.5, z, 0.2)))
    end .- bar
    r = VRT.vapor_refit_build(g, 1, nb); B = vrt_load(g, f0)
    e = extrema(vrt_values(g, B) .+ bar); lo = hi = 0.0
    for _ in 1:4000
        VRT.vapor_refit_start!(r, B, g)
        Bn = vrt_load(g, vrt_values(g, B)); VRT.vapor_refit_apply!(r, Bn, g); B = Bn
        v = extrema(vrt_values(g, B) .+ bar)
        lo = min(lo, (v[1] - e[1]) / (e[2] - e[1])); hi = max(hi, (v[2] - e[2]) / (e[2] - e[1]))
    end
    @info "standing edge at an end, 4000 limited refits" name below = lo above = hi
    @test lo >= -0.02            # the field between coefficients inside their bounds (up to ~1 %)
    @test hi <= 0.02
end

@testset "B. configuration, refusals, records" begin
    tmp = mktempdir(); od = ["output.dir=$(tmp)"]
    @test VRT.Numerics().vapor_refit === :full
    c0 = load_config(VRT_OWB; set = od)
    @test !haskey(VRT.build_physics(c0)[1], :vapor_refit)
    @test !occursin("vapor_refit", VRT.canonical_toml(c0))
    @test VRT.canonical_toml(load_config(VRT_OWB; set = vcat(od, ["numerics.vapor_refit=full"]))) == VRT.canonical_toml(c0)
    c1 = load_config(VRT_OWB; set = vcat(od, VRT_ON))
    @test VRT.build_physics(c1)[1][:vapor_refit] === :limited
    @test occursin("vapor_refit = \"limited\"", VRT.canonical_toml(c1))
    m1 = first(build_nest(build_model(load_config(VRT_TC; set = vcat(od, VRT_ON)))))
    @test all(m -> VRT.vapor_refit_mode(m.options) === :limited, m1)
    @test_throws Exception load_config(VRT_OWB; set = vcat(od, ["numerics.vapor_refit=clip"]))
    msg(f) = try; f(); ""; catch e; sprint(showerror, e); end
    @test occursin("RLR", msg(() -> build_model(load_config(VRT_TC, VRT_RLR; set = vcat(od, VRT_ON)))))
    @test occursin("exact_si", msg(() -> build_model(load_config(VRT_OWB; set = vcat(od, VRT_ON, ["numerics.exact_si=true"])))))
    # the shipped cases: on for the RCE and the TC (its complete fine-grid example too), written
    # off in the RLR examples, which build; on for the 3-D warm bubble; the 2-D warm bubble and its
    # examples keep the code default
    sim(x...) = joinpath(pkgdir(Scythe), "simulations", x...)
    built(files...) = build_model(load_config(files...; set = od))
    for (files, mode) in (([VRT_TC], :limited), ([VRT_TC, sim("tc_axisym", "examples", "fine.toml")], :limited),
                          ([VRT_TC, sim("tc_axisym", "examples", "single_patch.toml")], :limited),
                          ([sim("tc_axisym", "examples", "fine_bookings.toml")], :limited),
                          ([VRT_TC, VRT_RLR], :full), ([sim("tc_axisym", "examples", "rlr_bookings.toml")], :full),
                          ([sim("ocean_2D_rce", "scythe_config.toml")], :limited),
                          ([sim("ocean_2D_rce", "scythe_config.toml"), sim("ocean_2D_rce", "examples", "full.toml")], :limited),
                          ([VRT_OWB], :full), ([sim("ocean_warm_bubble_3d", "scythe_config.toml")], :limited),
                          (([sim("ocean_warm_bubble", "examples", f)], :full) for f in
                           readdir(sim("ocean_warm_bubble", "examples")) if endswith(f, ".toml"))...)
        mdl = built(files...)
        ms = mdl isa Scythe.NestedModelParameters ? first(build_nest(mdl)) : [mdl]
        @test all(x -> VRT.vapor_refit_mode(x.options) === mode, ms)
        # a checkpoint written before the case files changed (full: no record) starts them, and is named
        ck = joinpath(tmp, "old.jld2"); isfile(ck) || VRT.JLD2.jldsave(ck; a = 1)
        note = VRT.vapor_refit_restart_note(ck, ms[1].options)
        @test mode === :full ? note === nothing : occursin("under vapor_refit = full", note)
    end
    # the library, whoever wrote the options
    m = build_model(c1)
    @test VRT.validate_vapor_refit(m) === nothing
    m.options[:horizontal_semiimplicit] = true
    @test occursin("horizontal_semiimplicit", msg(() -> VRT.validate_vapor_refit(m)))
    delete!(m.options, :horizontal_semiimplicit); m.options[:vapor_refit] = :clip
    @test_throws ArgumentError VRT.validate_vapor_refit(m)
    # a boundary condition that does not admit a constant has no conservative flux form
    @test occursin("constant", msg(() -> VRT.VRLeg(vrt_grid("RiRk"; bcl = VRT_CB.R1T0).ibasis.data[1, 1], "x")))
    # the record in a checkpoint and the note of a restart under the other mode
    p = joinpath(tmp, "c.jld2"); VRT.JLD2.jldsave(p; a = 1)
    on = Dict{Symbol,Any}(:vapor_refit => :limited); off = Dict{Symbol,Any}()
    @test VRT.vapor_refit_restart_note(p, off) === nothing
    @test occursin("under vapor_refit = full", VRT.vapor_refit_restart_note(p, on))
    VRT.vapor_refit_record!(p, on)
    @test VRT.vapor_refit_archive(p) === :limited
    @test VRT.vapor_refit_restart_note(p, on) === nothing
    @test occursin("under vapor_refit = limited", VRT.vapor_refit_restart_note(p, off))
end

# the tiny nests of test_nest_interface_bookings.jl, with a sharp moist layer standing across x = 40 km
vrt_xz(root, T; extra = String[], seg = 0.0) =
    load_config(VRT_OWB; set = vcat([
        "output.dir=$root", "run.integration_time=$T", "run.segment_length=$(seg)",
        "output.interval=$(T / 4)", "output.restart_interval=$(seg > 0 ? seg : T)",
        "grid.boundaries=[0.0,40.0e3,80.0e3]", "grid.num_cells=[8,4]",
        "grid.z_top=15000.0", "grid.num_cells_k=20",
        "initial_conditions.temperature_bubble.xc=30.0e3", "initial_conditions.temperature_bubble.xr=10.0e3",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "numerics.water_transport=dg_condensate", "timestep.ts=0.5"], extra))
vrt_tc(root, T; extra = String[]) =
    load_config(VRT_TC; set = vcat([
        "output.dir=$root", "run.integration_time=$T", "run.segment_length=0.0",
        "output.interval=$(T / 4)", "output.restart_interval=$T",
        "grid.boundaries=[0.0,20.0e3,60.0e3,100.0e3]", "grid.num_cells=[8,8,4]",
        "grid.z_top=15000.0", "grid.num_cells_k=20",
        "physics.radiation.scheme=none", "physics.microphysics.ice=none",
        "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
        "initial_conditions.balanced_vortex.r_m=20.0e3", "initial_conditions.balanced_vortex.r_0=70.0e3",
        "numerics.water_transport=dg_condensate", "timestep.ts=0.5",
        "numerics.vapor_refit=full"], extra))       # the case ships "limited"

added = addprocs(3; exeflags = "--project=$(Base.active_project())")
@everywhere added using Springsteel
@everywhere added using Scythe
try
    function edge!(path)
        L = readlines(path); h = split(L[1], ","); ix = 1; iz = findfirst(==("z"), h); iv = findfirst(==("nu_v"), h)
        open(path, "w") do io
            println(io, L[1])
            for l in L[2:end]
                c = split(l, ","); x = parse(Float64, c[ix]); z = parse(Float64, c[iz])
                f = 0.5 * (tanh((3.0e3 - z) / 200.0) + 1) * (0.55 + 0.45 * tanh((x - 40.0e3) / 2.0e3))
                c[iv] = string(parse(Float64, c[iv]) - 4.0e-3 * exp(-z / 2.5e3) * (1 - f))
                println(io, join(c, ","))
            end
        end
    end
    function runit(cfg; transport = :auto, edge = true)
        root = cfg.output.dir; n = length(cfg.grid.num_cells); plan = VRT.segment_plan(cfg); mkpath(root)
        seg1 = merge(plan[1], (initial_conditions = VRT.initial_ics_paths(cfg, root, n),))
        initialize_case!(cfg, build_model(cfg; segment = seg1))
        edge && foreach(edge!, split(string(seg1.initial_conditions isa AbstractVector ? join(seg1.initial_conditions, ";") :
                                    seg1.initial_conditions), ";"))
        exec = ExecutionEnv(workers_per_patch = fill(1, n), worker_threads = 1, spectral_transport = transport)
        for s in plan
            VRT._run_segment(cfg, s.index, exec; integrate = integrate_nested_model)
        end
        return [VRT.segment_patch_dirs(root, s.index, n) for s in plan]
    end
    function budgets(dirs)
        c = VRT.read_census(dirs); w(b, I) = maximum(abs.(b[2:end] ./ I[2:end]))
        return (dry = w(c.rho_d_budget, c.rho_d_int), energy = w(c.E_budget, c.E_int), water = w(c.rho_w_budget, c.rho_w_int))
    end
    show(l, b) = println("limited vapor refit, $(l), worst interval (dry, energy, water): ",
                         round.((b.dry, b.energy, b.water); sigdigits = 3))
    bits(a, b) = size(a) == size(b) && reinterpret(UInt64, vec(collect(a))) == reinterpret(UInt64, vec(collect(b)))
    final(dirs, T) = [VRT.JLD2.load(checkpoint_path(d, T))["spectral"] for d in dirs]
    T = 40.0
    @testset "C1. x-z nest: the books close as under the full refit (relaxed, reset, no trace floor, sub-cycled)" begin
        for (lab, ex) in (("relaxed", VRT_RELAX), ("reset", String[]),
                          ("relaxed, no trace floor", vcat(VRT_RELAX, ["extra.options.wt_trace_floor=false"])),
                          ("sub-cycled", vcat(VRT_RELAX, ["timestep.ts_per_patch=[0.25,0.5]"])))
            d0 = only(runit(vrt_xz(mktempdir(), T; extra = vcat(VRT_BOOK, ex))))
            d1 = only(runit(vrt_xz(mktempdir(), T; extra = vcat(VRT_BOOK, ex, VRT_ON))))
            b0 = budgets(d0); b1 = budgets(d1); show("x-z $(lab), full", b0); show("x-z $(lab), limited", b1)
            @test !all(bits.(final(d0, T), final(d1, T)))
            # (the dried columns leave a water residual of ~1e-10 in either run: no smaller bound here)
            @test b1.dry < 1e-13 && b1.energy < 1e-13 && b1.water < 1.5 * b0.water + 1e-12
            @test occursin("vapor_refit cost", read(joinpath(d1[1], "scythe_out.log"), String))
        end
        # without the imposed edge both floors are rounding, and so is the limiter's share of the books
        d = only(runit(vrt_xz(mktempdir(), T; extra = vcat(VRT_BOOK, VRT_RELAX, VRT_ON)); edge = false))
        b = budgets(d); show("x-z relaxed, limited, no edge", b)
        @test b.dry < 1e-13 && b.energy < 1e-13 && b.water < 1e-12
    end
    @testset "C2. three axisymmetric patches: the books close; the remote transport is the shared one" begin
        d0 = only(runit(vrt_tc(mktempdir(), T; extra = vcat(VRT_BOOK, VRT_RELAX))))
        d1 = only(runit(vrt_tc(mktempdir(), T; extra = vcat(VRT_BOOK, VRT_RELAX, VRT_ON))))
        dr = only(runit(vrt_tc(mktempdir(), T; extra = vcat(VRT_BOOK, VRT_RELAX, VRT_ON)); transport = :remote))
        b0 = budgets(d0); b1 = budgets(d1); show("3-patch axi, full", b0); show("3-patch axi, limited", b1)
        @test b1.dry < 1e-12 && b1.energy < 1e-12 && b1.water < 1.5 * b0.water + 1e-12
        @test all(bits.(final(d1, T), final(dr, T)))
    end
    @testset "C3. the vapor constraint (nest_water_refit) without the bookings" begin
        ex = ["numerics.nest_mass_refit=profile", "numerics.nest_water_refit=profile"]
        d0 = only(runit(vrt_xz(mktempdir(), T; extra = ex)))
        d1 = only(runit(vrt_xz(mktempdir(), T; extra = vcat(ex, VRT_ON))))
        b0 = budgets(d0); b1 = budgets(d1); show("x-z refits, full", b0); show("x-z refits, limited", b1)
        @test b1.water < max(3 * b0.water, 1e-12)
    end
finally
    rmprocs(added)
end

end
