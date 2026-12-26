# test/test_nest_ring_coupling_cap.jl -- the ring-coupling cap of nests on the Fourier-ring
# cylinders (RL, RLR): only the wavenumbers EVERY ring of the parent's collar carries are coupled.
#
# WHY (reference/session_2026-11_psd_aerosol/rl_nest_2to1_bisect/RESULTS.txt). On a ring grid
# ring ri carries k <= its own capacity (ri under the present rule, N_cap/4 - 1 under a cap), and
# at a junction the parent's collar rings (one parent cell = mubar rings) carry fewer wavenumbers
# than the child's rings at the same radii. Before the cap the collar transfer evaluated the
# child per parent ring at THAT ring's capacity, so a wavenumber between the smallest and the
# largest collar capacity reached the parent's fit on some collar rings and was zero on the
# others, and the parent's fit of it came back down as the child's pinned border trio. That
# closed loop has a gain above one at k* = the middle collar ring's capacity: a zero-frequency
# standing mode at the junction (k* = 29 at a 3|6 km junction at 60 km; growth 1.46e-3 /s in
# linear shallow water at rest; the moist RLR TC crashes in ~11 min). The cap couples only
# k <= k_c = the minimum ring capacity over the parent's collar, in BOTH directions: the collar
# evaluation is truncated at k_c and the child zeroes every trio slot above k_c when it takes the
# parent's payload (`NestInterface.couple_kmax`, `nest_ring_couple_cap!`, src/nesting.jl).
#
# What is tested:
#   1. k_c = the minimum ring capacity of the parent's collar, read from the parent's own ring
#      tables, on the present ring rule, a capped ring rule, both parent sides, 1:1 and 2:1, a
#      child with a parent on each side, RLR with max_wavenumber; no cap on the tensor-product
#      geometries (couple_kmax = -1, nothing evaluated differently).
#   2. The payload slots of every k > k_c are zero after the child takes the payload (the
#      function the driver calls), every slot k <= k_c bitwise the parent's; the slot map is
#      checked against Springsteel's actual layout (a single-wavenumber field); the collar
#      evaluation (driver and `inject_collar!`) carries nothing above k_c.
#   3. RL, Twoway_PV_mixing at rest, 2:1 at 60 km, seeded at k* = 29: an in-process replica of
#      the driver's schedule GROWS without the cap (the control: the setup is not vacuous) and
#      decays with it; the real distributed driver (integrate_nested_model) does not grow and
#      matches the capped replica.
#   4. RLR moist_compressible (the tc_axisym case, small), 2:1 at 40 km, seeded at its
#      k* = 11 through the real driver: k* decays (it grew x6.4 in 150 s and crashed at 654 s
#      without the cap).

using Test
using Scythe
using Springsteel
using Distributed
using SharedArrays
using SparseArrays
using CSV
using DataFrames

const RCC_CB = Springsteel.CubicBSpline
const RCC_TW_VARS = Dict("h" => 1, "u" => 2, "v" => 3, "ub" => 4, "vb" => 5, "wb" => 6)
const RCC_TC = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
# getGridpoints columns of the ring grids
const RCC_R = 1
const RCC_L = 2

# ── fixtures ─────────────────────────────────────────────────────────────────────────────────

"The Twoway_PV_mixing RL base of the nested study (closed far wall, notch[1], radial weight)."
function rcc_twoway_base(dir; R, ts, T, ics = "")
    v = RCC_TW_VARS
    BCL = Dict("h" => RCC_CB.R1T1, "u" => RCC_CB.R1T0, "v" => RCC_CB.R1T0,
               "ub" => RCC_CB.R1T0, "vb" => RCC_CB.R1T0, "wb" => RCC_CB.R1T1)
    BCR = Dict("h" => RCC_CB.R0, "u" => RCC_CB.R1T0, "v" => RCC_CB.R0,
               "ub" => RCC_CB.R1T0, "vb" => RCC_CB.R0, "wb" => RCC_CB.R0)
    gp = SpringsteelGridParameters(geometry = "RL", iMin = 0.0, iMax = R, num_cells = 10,
        BCL = BCL, BCR = BCR, vars = v, l_q = Dict{String,Float64}("default" => 2.0),
        fourier_filter = Dict("default" => Springsteel.SpectralFilter(notch = [1])),
        axis_regularity = Dict{String,Symbol}("h" => :scalar, "wb" => :scalar, "u" => :vector,
                                              "v" => :vector, "ub" => :vector, "vb" => :vector),
        i_weight = :radial)
    pp = Dict(:g => 9.81, :Ls_free => 500.0, :Ls_bl => 2000.0, :K_min_free => 0.0,
              :K_min_bl => 1000.0, :Cd => 2.4e-3, :Hfree => 2000.0, :Hb => 1000.0, :f => 5.0e-5,
              :S1 => 1.0e-5)
    return ModelParameters(ts = ts, integration_time = T, output_interval = T,
        restart_interval = 0.0, equation_set = "Twoway_PV_mixing", initial_conditions = ics,
        output_dir = dir, grid_params = gp, physical_params = pp,
        options = Dict{Symbol,Any}(:semiimplicit => false, :exact_reference_state => false,
                                   :output_formats => [:netcdf]))
end

rcc_twoway_nest(dir; bounds, cells, ts, T = 600.0, ics = "") = NestedModelParameters(
    boundaries = bounds, num_cells = cells, ts = ts, workers_per_patch = ones(Int, length(cells)),
    base = rcc_twoway_base(dir; R = bounds[end], ts = ts[end], T = T, ics = ics))

"The tc_axisym case shrunk to a small RLR (or RiRk) nest, physics sources off."
rcc_tc_cfg(root; geometry = "RLR", bounds, cells, extra = String[]) = load_config(RCC_TC; set = vcat([
    "output.dir=$root",
    "run.equation_set=" * (geometry == "RLR" ? "moist_compressible_RLR" : "moist_compressible_axisym"),
    "grid.geometry=$geometry", "grid.boundaries=$bounds", "grid.num_cells=$cells",
    "grid.z_top=15000.0", "grid.num_cells_k=10",
    "physics.radiation.scheme=none", "physics.microphysics.ice=none",
    "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
    "numerics.water_transport=spline", "numerics.vapor_refit=full", "timestep.ts=0.5"], extra))

rcc_tc_nest(root; kw...) = build_nest(build_model(rcc_tc_cfg(root; kw...)))

"""The parent's collar ring capacities of interface `ni`, read from the parent's own ring tables
(each ring's (r, points, capacity) from its jbasis), independently of build_nest's row walk."""
function rcc_collar_ring_caps(models, ni)
    gp = models[ni.parent].grid_params
    g = createGrid(gp)
    pts = getGridpoints(g)
    kz = gp.geometry == "RLR" ? gp.kDim : 1
    caps = Int[]
    row = 0
    for q in 1:gp.iDim
        rp = g.jbasis.data[q, 1].params
        r = pts[row + 1, RCC_R]
        inside = ni.parent_side === :right ? r > ni.interface_x + 1e-9 : r < ni.interface_x - 1e-9
        inside && push!(caps, (rp.bDim - 1) ÷ 2)
        row += rp.yDim * kz
    end
    return caps
end

"Amplitude of wavenumber `k` of `x` sampled at equispaced azimuths `lam` (one ring)."
rcc_amp(x, lam, k) = 2 * abs(sum(x .* cis.(-k .* lam))) / length(x)

"""Max over the rings of `pts` within `w` of `rj` of the amplitude of wavenumber `k` of `field`
(per point; on RLR the level nearest `z`)."""
function rcc_ring_amp(field, pts, rj, k; w = 12.0e3, z = nothing, zcol = 3)
    sel = trues(size(pts, 1))
    if z !== nothing
        zs = unique(pts[:, zcol])
        zl = zs[argmin(abs.(zs .- z))]
        sel .= pts[:, zcol] .== zl
    end
    best = 0.0
    for r0 in unique(pts[sel, RCC_R])
        abs(r0 - rj) <= w || continue
        rows = findall(q -> sel[q] && pts[q, RCC_R] == r0, 1:size(pts, 1))
        best = max(best, rcc_amp(field[rows], pts[rows, RCC_L], k))
    end
    return best
end

"The wavenumber capacity of the ring of every physical row of ring grid `g`."
function rcc_row_caps(g)
    kz = g.params.geometry == "RLR" ? g.params.kDim : 1
    out = Int[]
    for q in 1:g.params.iDim
        rp = g.jbasis.data[q, 1].params
        append!(out, fill((rp.bDim - 1) ÷ 2, rp.yDim * kz))
    end
    length(out) == size(g.physical, 1) || error("ring rows do not cover the mish")
    return out
end

"""Fill `g.physical` with an azimuthal field of the given (k => amplitude) content, every
variable, BAND-LIMITED to each ring's capacity (a mode is set only on the rings that carry it;
elsewhere it would alias into the low wavenumbers)."""
function rcc_fill_modes!(g, modes; rj, width = 15.0e3)
    pts = getGridpoints(g)
    caps = rcc_row_caps(g)
    g.physical .= 0.0
    for q in 1:size(pts, 1)
        r = pts[q, RCC_R]; l = pts[q, RCC_L]
        G = exp(-((r - rj) / width)^2)
        for v in 1:size(g.physical, 2), (k, a) in modes
            k <= caps[q] || continue
            g.physical[q, v, 1] += a * G * cos(k * l + 0.3 * v + 0.1 * k)
        end
    end
    spectralTransform!(g)
    gridTransform!(g)
    return g
end

# ── 1. k_c from the parent's collar ring tables ──────────────────────────────────────────────

@testset "nest ring-coupling cap: k_c = minimum collar ring capacity" begin
    tmp = mktempdir()
    # (label, build) -> expected k_c per interface on the present ring rule (ring ri carries
    # k <= ri, global numbering; collar = the parent's mubar = 3 rings past the junction)
    rl_cases = [
        ("RL 2:1 at 150 km, parent outer", [0.0, 1.5e5, 3.0e5], [50, 25], [3.0, 6.0], [73]),
        ("RL 2:1 at 60 km, parent outer", [0.0, 6.0e4, 1.2e5], [20, 10], [3.0, 6.0], [28]),
        ("RL 1:1 at 150 km, parent inner", [0.0, 1.5e5, 3.0e5], [50, 50], [3.0, 3.0], [151]),
        ("RL 2:1 at 150 km, parent inner", [0.0, 1.5e5, 3.0e5], [25, 50], [6.0, 3.0], [76]),
    ]
    for (label, bounds, cells, ts, expect) in rl_cases
        @testset "$label" begin
            models, topo = build_nest(rcc_twoway_nest(joinpath(tmp, "rl"); bounds, cells, ts))
            @test [ni.couple_kmax for ni in topo.interfaces] == expect
            for ni in topo.interfaces
                caps = rcc_collar_ring_caps(models, ni)
                @test length(caps) == models[ni.parent].grid_params.mubar
                @test ni.couple_kmax == minimum(caps)
                # the per-point ring capacities are kept; the evaluation is capped at k_c
                @test sort(unique(ni.collar_kmax)) == sort(unique(caps))
                ek = Scythe.nest_collar_eval_kmax(ni)
                @test length(ek) == length(ni.collar_kmax)
                @test all(==(ni.couple_kmax), ek)
            end
        end
    end
    rlr_cases = [
        # (label, bounds, cells, extra, expected k_c per interface)
        ("RLR 2:1 at 40 km", "[0.0,40.0e3,120.0e3]", "[8,8]", String[], [10]),
        ("RLR 2:1, max_wavenumber 4", "[0.0,40.0e3,120.0e3]", "[8,8]",
         ["grid.max_wavenumber=4"], [10]),
        # child fed on both sides: the inner parent's collar is rings 13-15, the outer's 22-24
        ("RLR both sides", "[0.0,80.0e3,160.0e3,240.0e3]", "[4,8,4]", String[], [13, 22]),
        # capped ring rule (16 points: k <= 3 from ring 3 out)
        ("RLR capped chain", "[0.0,12000.0,24000.0]", "[4,2]", ["grid.max_ring_points=16"], [3]),
        ("RLR capped, aligned", "[0.0,12000.0,24000.0]", "[4,2]",
         ["grid.max_ring_points=16", "grid.capped_ring_layout=aligned"], [3]),
        # a cap that binds inside the collar: the parent's collar rings 7, 8, 9 have 32, 36, 36
        # points under a 36-point cap, so they carry k <= 7, 8, 8
        ("RLR cap binding in the collar", "[0.0,18000.0,36000.0]", "[6,3]",
         ["grid.max_ring_points=36"], [7]),
    ]
    for (label, bounds, cells, extra, expect) in rlr_cases
        @testset "$label" begin
            models, topo = rcc_tc_nest(joinpath(tmp, "rlr"); bounds, cells, extra)
            @test [ni.couple_kmax for ni in topo.interfaces] == expect
            for ni in topo.interfaces
                caps = rcc_collar_ring_caps(models, ni)
                @test ni.couple_kmax == minimum(caps)
                @test all(==(ni.couple_kmax), Scythe.nest_collar_eval_kmax(ni))
                @test ni.couple_kmax <= ni.meta.kDim_s
            end
        end
    end
    @testset "tensor-product nests carry no cap" begin
        models, topo = rcc_tc_nest(joinpath(tmp, "rirk"); geometry = "RiRk",
                                   bounds = "[0.0,40.0e3,120.0e3]", cells = "[8,8]")
        ni = topo.interfaces[1]
        @test ni.couple_kmax == -1
        @test isempty(Scythe.nest_collar_eval_kmax(ni))
        g = createGrid(models[ni.parent].grid_params)
        g.physical .= 1.0; spectralTransform!(g)
        P = compute_interface_payload(ni.meta, g)
        Q = deepcopy(P)
        Scythe.nest_ring_couple_cap!(Q, ni.meta, ni.couple_kmax)
        @test Q.border == P.border
    end
end

# ── 2. the payload above k_c is zero; the collar evaluation stops at k_c ─────────────────────

@testset "nest ring-coupling cap: payload and collar evaluation" begin
    tmp = mktempdir()
    cases = [
        ("RL", () -> build_nest(rcc_twoway_nest(joinpath(tmp, "rl"); bounds = [0.0, 6.0e4, 1.2e5],
                                                cells = [20, 10], ts = [3.0, 6.0])), 6.0e4),
        ("RLR", () -> rcc_tc_nest(joinpath(tmp, "rlr"); bounds = "[0.0,40.0e3,120.0e3]",
                                  cells = "[8,8]"), 4.0e4),
    ]
    for (label, build, rj) in cases
        @testset "$label" begin
            models, topo = build()
            ni = topo.interfaces[1]
            kc = ni.couple_kmax
            meta = ni.meta
            par = createGrid(models[ni.parent].grid_params)
            chi = createGrid(models[ni.child].grid_params)
            # the slot map: disjoint, complete, and Springsteel's (a field of ONE wavenumber fills
            # exactly that wavenumber's slots)
            allslots = reduce(vcat, [Scythe.nest_payload_wavenumber_slots(meta, k) for k in 0:meta.kDim_s])
            @test sort(allslots) == collect(1:meta.n_slots)
            for k0 in (2, kc, kc + 1)
                rcc_fill_modes!(par, [k0 => 1.0]; rj = rj)
                P = compute_interface_payload(meta, par)
                big = maximum(abs, P.border)
                @test big > 1e-3
                own = Scythe.nest_payload_wavenumber_slots(meta, k0)
                others = setdiff(1:meta.n_slots, own)
                @test maximum(abs, P.border[:, own, :]) ≈ big
                @test maximum(abs, P.border[:, others, :]) <= 1e-9 * big
            end
            # a field of every wavenumber 0..kc+6: the child's take zeroes k > kc, keeps k <= kc
            rcc_fill_modes!(par, [k => 1.0 / (1 + k) for k in 0:(kc + 6)]; rj = rj)
            P = compute_interface_payload(meta, par)
            down = RemoteChannel(() -> Channel{InterfacePayload}(2), myid())
            up = RemoteChannel(() -> Channel{Array{Float64,3}}(2), myid())
            pl = Scythe.nest_parent_link(ni, down, up)
            @test pl.couple_kmax == kc
            put!(down, deepcopy(P))
            Q = Scythe.take_parent_payload!(pl)
            for k in 0:meta.kDim_s
                s = Scythe.nest_payload_wavenumber_slots(meta, k)
                if k <= kc
                    @test Q.border[:, s, :] == P.border[:, s, :]
                else
                    @test all(iszero, Q.border[:, s, :])
                end
            end
            @test maximum(abs, P.border[:, Scythe.nest_payload_wavenumber_slots(meta, kc + 1), :]) > 1e-3
            # the collar evaluation: a child field at k_c + 1 does not reach the parent (it did on
            # the collar rings that can carry it); a field at k <= k_c is the uncapped evaluation
            # to rounding (the cap drops the rounding-level k_c < k content the per-ring
            # truncation kept)
            rcc_fill_modes!(chi, [kc + 1 => 1.0]; rj = rj)
            raw = isempty(ni.collar_z) ? evaluate_grid_points(chi, ni.collar_pts; kmax = ni.collar_kmax) :
                  evaluate_grid_points(chi, ni.collar_pts, ni.collar_z; kmax = ni.collar_kmax)
            @test maximum(abs, raw) > 1e-2
            capped = Scythe._collar_evaluation(chi, pl)
            @test maximum(abs, capped) <= 1e-10
            injected = zeros(size(par.physical))
            Scythe.inject_collar!(injected, chi, ni)
            @test maximum(abs, injected) <= 1e-10
            rcc_fill_modes!(chi, [kc => 1.0, 2 => 0.5]; rj = rj)
            raw = isempty(ni.collar_z) ? evaluate_grid_points(chi, ni.collar_pts; kmax = ni.collar_kmax) :
                  evaluate_grid_points(chi, ni.collar_pts, ni.collar_z; kmax = ni.collar_kmax)
            capped = Scythe._collar_evaluation(chi, pl)
            for s in axes(raw, 3)              # per derivative slice (their scales differ)
                sc = maximum(abs, view(raw, :, :, s))
                @test maximum(abs, view(capped, :, :, s) .- view(raw, :, :, s)) <= 1e-12 * max(sc, 1.0)
            end
            @test maximum(abs, raw) > 1e-2
        end
    end
end

# ── 3/4. the instability: replica control, the real driver on RL and RLR ────────────────────

"""Seed `k` in u and v (amplitude `A`, Gaussian of width 10 km about `rj`) on every patch of the
Twoway nest, at rest otherwise; returns the per-patch physical slice-1 matrices."""
function rcc_twoway_seed(models, k; rj, A = 0.1)
    out = Matrix{Float64}[]
    for m in models
        g = createGrid(m.grid_params)
        pts = getGridpoints(g)
        x = zeros(size(pts, 1), length(RCC_TW_VARS))
        for q in 1:size(pts, 1)
            G = A * exp(-((pts[q, RCC_R] - rj) / 10.0e3)^2)
            x[q, RCC_TW_VARS["u"]] = G * sin(k * pts[q, RCC_L] + 0.4)
            x[q, RCC_TW_VARS["v"]] = G * cos(k * pts[q, RCC_L] + 0.4)
        end
        push!(out, x)
    end
    return out
end

"""In-process replica of `run_nested_patch`'s 2-patch schedule (the same calls in the same order,
one tile per patch), with (`cap = true`, the Scythe functions the driver calls) or without
(`cap = false`: the ring capacities as collar kmax, the payload as sent) the ring-coupling cap.
Returns the final physical arrays per patch."""
function rcc_replica(models, topo, ics; nparent::Int, cap::Bool)
    ni = topo.interfaces[1]
    PI, CI = ni.parent, ni.child
    P = [createGrid(m.grid_params) for m in models]
    for i in eachindex(P)
        P[i].physical[:, :, 1] .= ics[i]
        spectralTransform!(P[i]); gridTransform!(P[i])
    end
    sh = [SharedArray{Float64}(size(p.spectral)) for p in P]
    mt = Vector{Any}(undef, 2)
    for i in 1:2
        sh[i] .= P[i].spectral
        tiles = calcTileSizes(P[i], 1)
        firstMap = sparse([1], [1], [1.0], size(P[i].spectral, 1), size(P[i].spectral, 2))
        mt[i] = createModelTile(P[i], tiles[1], models[i], firstMap)
    end
    meta = ni.meta
    take(p) = cap ? Scythe.nest_ring_couple_cap!(p, meta, ni.couple_kmax) : p
    ekmax = cap ? Scythe.nest_collar_eval_kmax(ni) : ni.collar_kmax
    collar_eval(p) = evaluate_grid_points(p, ni.collar_pts; kmax = ekmax)
    function step!(i, t, inj)
        m = mt[i]
        sh[i] .= 0.0
        Scythe._advance_nested_columns!(m, sh[i], t, inj, nothing, 0)
        Scythe.calcTendency(m)
        halo = Scythe.extract_halo_values(m.tile)
        Scythe.write_tile_to_shared!(sh[i], m.tile, m.patch_b_iDim)
        Scythe.accumulate_at_map!(sh[i], m.haloSendMap, halo)
    end
    # initial exchange
    p0 = take(compute_interface_payload(meta, P[PI]))
    Springsteel.apply_interface_payload!(meta, P[CI], p0)
    gridTransform!(P[CI])
    collar = collar_eval(P[CI])
    for i in 1:2
        sh[i] .= P[i].spectral
        splineTransform!(sh[i], P[i], mt[i].tile)
        P[i].spectral .= sh[i]
        gridTransform!(P[i])
    end
    nsub = topo.n_sub[CI]
    pj = Springsteel._allocate_payload(meta)
    for T in 1:nparent
        step!(PI, T, [(copy(ni.collar_rows), collar)])
        splineTransform!(sh[PI], P[PI], mt[PI].tile)
        P[PI].spectral .= sh[PI]
        gridTransform!(P[PI])
        p1 = take(compute_interface_payload(meta, P[PI]))
        for j in 1:nsub
            step!(CI, (T - 1) * nsub + j, Tuple{Vector{Int},Array{Float64,3}}[])
            lerp_payload!(pj, p0, p1, j / nsub)
            Springsteel.apply_interface_payload!(meta, P[CI], pj)
            splineTransform!(sh[CI], P[CI], mt[CI].tile)
        end
        P[CI].spectral .= sh[CI]
        collar = collar_eval(P[CI])
        p0 = p1
    end
    for p in P
        gridTransform!(p)
    end
    return [copy(p.physical) for p in P], P
end

const RCC_RL_BOUNDS = [0.0, 6.0e4, 1.2e5]
const RCC_RL_CELLS = [20, 10]
const RCC_RL_TS = [3.0, 6.0]
const RCC_RL_KSTAR = 29           # the middle collar ring's capacity (rings 28, 29, 30)
const RCC_RL_T = 1200.0           # 200 parent steps: x4.4 in amplitude without the cap
const RCC_RLR_KSTAR = 11          # parent collar rings 10, 11, 12 at the 40 km junction
const RCC_RLR_T = 100.0           # 200 steps of 0.5 s: x~4 without the cap

"Max over both patches (rings within 12 km of `rj`) of the amplitude of u at wavenumber k."
function rcc_u_amp(phys, grids, vars, k; rj, z = nothing)
    a = 0.0
    for (x, g) in zip(phys, grids)
        pts = getGridpoints(g)
        a = max(a, rcc_ring_amp(view(x, :, vars["u"], 1), pts, rj, k; z = z))
    end
    return a
end

@testset "nest ring-coupling cap: the 2:1 junction mode" begin
    tmp = mktempdir()
    nest = rcc_twoway_nest(joinpath(tmp, "replica"); bounds = RCC_RL_BOUNDS, cells = RCC_RL_CELLS,
                           ts = RCC_RL_TS, T = RCC_RL_T)
    models, topo = build_nest(nest)
    rj = RCC_RL_BOUNDS[2]
    ics = rcc_twoway_seed(models, RCC_RL_KSTAR; rj = rj)
    grids = [createGrid(m.grid_params) for m in models]
    a0 = rcc_u_amp([reshape(x, size(x)..., 1) for x in ics], grids, RCC_TW_VARS, RCC_RL_KSTAR; rj = rj)
    npar = round(Int, RCC_RL_T / topo.ts_actual[topo.interfaces[1].parent])
    @testset "in-process replica: grows without the cap, decays with it" begin
        f_off, _ = rcc_replica(models, topo, ics; nparent = npar, cap = false)
        f_on, _ = rcc_replica(models, topo, ics; nparent = npar, cap = true)
        g_off = rcc_u_amp(f_off, grids, RCC_TW_VARS, RCC_RL_KSTAR; rj = rj) / a0
        g_on = rcc_u_amp(f_on, grids, RCC_TW_VARS, RCC_RL_KSTAR; rj = rj) / a0
        println("ring-coupling cap, RL replica k=$(RCC_RL_KSTAR) after $(RCC_RL_T) s: " *
                "x$(round(g_off; sigdigits = 3)) without, x$(round(g_on; sigdigits = 3)) with the cap")
        @test g_off > 3.0
        @test g_on < 1.0
        @test all(x -> all(isfinite, x), f_on)
        global RCC_REPLICA_ON = f_on
    end

    added = addprocs(2; exeflags = "--project=$(Base.active_project())")
    @everywhere added using Springsteel
    @everywhere added using Scythe
    try
        @testset "real driver, RL Twoway_PV_mixing: no growth, = the capped replica" begin
            dir = joinpath(tmp, "driver")
            mkpath(dir)
            nest = rcc_twoway_nest(joinpath(dir, "out"); bounds = RCC_RL_BOUNDS, cells = RCC_RL_CELLS,
                                   ts = RCC_RL_TS, T = RCC_RL_T, ics = joinpath(dir, "ics.csv"))
            models, topo = build_nest(nest)
            for (i, m) in enumerate(models)
                g = createGrid(m.grid_params)
                g.physical[:, :, 1] .= ics[i]
                Scythe.write_ics_csv(m.initial_conditions, g, getGridpoints(g))
            end
            _, _, groups = integrate_nested_model(nest)
            finals = [Scythe.get_val_from(groups[i][1], :(patch.physical)) for i in 1:2]
            @test all(x -> all(isfinite, x), finals)
            g = rcc_u_amp(finals, grids, RCC_TW_VARS, RCC_RL_KSTAR; rj = rj) / a0
            println("ring-coupling cap, RL real driver k=$(RCC_RL_KSTAR) after $(RCC_RL_T) s: " *
                    "x$(round(g; sigdigits = 3))")
            @test g < 1.0
            # the driver is the capped replica (same calls, same order)
            for i in 1:2
                d = maximum(abs, finals[i][:, :, 1] .- RCC_REPLICA_ON[i][:, :, 1])
                s = maximum(abs, RCC_REPLICA_ON[i][:, :, 1])
                println("ring-coupling cap, RL real driver vs capped replica, patch $i: $(d / s) (relative)")
                @test d <= 1e-9 * s
            end
        end

        @testset "real driver, RLR moist_compressible seeded at k* = $(RCC_RLR_KSTAR)" begin
            root = joinpath(tmp, "rlr")
            cfg = rcc_tc_cfg(root; bounds = "[0.0,40.0e3,120.0e3]", cells = "[8,8]",
                             extra = ["run.integration_time=$(RCC_RLR_T)", "run.segment_length=0.0",
                                      "output.interval=$(RCC_RLR_T)",
                                      "output.restart_interval=$(RCC_RLR_T)"])
            models, topo = build_nest(build_model(cfg))
            @test topo.interfaces[1].couple_kmax == RCC_RLR_KSTAR - 1
            exec = ExecutionEnv(workers_per_patch = [1, 1], worker_threads = 1)
            plan = Scythe.segment_plan(cfg)
            mkpath(root)
            seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, 2),))
            initialize_case!(cfg, build_model(cfg; segment = seg1))
            # the seed: u' = A G cos(k λ), v' = A G sin(k λ), G = exp(-((r - 40 km)/10 km)^2) (1 - z/10 km)+
            A = 0.5; rj = 4.0e4
            a0 = 0.0
            for path in seg1.initial_conditions
                df = CSV.read(path, DataFrame)
                G = A .* exp.(-((df.r .- rj) ./ 1.0e4) .^ 2) .* max.(0.0, 1.0 .- df.z ./ 1.0e4)
                df.u .+= G .* cos.(RCC_RLR_KSTAR .* df.l .+ 0.7)
                df.v .+= G .* sin.(RCC_RLR_KSTAR .* df.l .+ 0.7)
                CSV.write(path, df)
                pts = Matrix(df[:, [:r, :l, :z]])
                a0 = max(a0, rcc_ring_amp(df.u, pts, rj, RCC_RLR_KSTAR; z = 2000.0))
            end
            for s in plan
                Scythe._run_segment(cfg, s.index, exec; integrate = integrate_nested_model)
            end
            dirs = Scythe.segment_patch_dirs(root, 1, 2)
            ck = [Scythe.JLD2.load(checkpoint_path(d, RCC_RLR_T)) for d in dirs]
            phys = [c["physical"] for c in ck]
            gr = [createGrid(c["params"]) for c in ck]
            @test all(x -> all(isfinite, x), phys)
            a = rcc_u_amp(phys, gr, gr[1].params.vars, RCC_RLR_KSTAR; rj = rj, z = 2000.0)
            println("ring-coupling cap, RLR moist real driver k=$(RCC_RLR_KSTAR) after " *
                    "$(RCC_RLR_T) s: x$(round(a / a0; sigdigits = 3)) (u at z ~ 2 km, from $(a0) m/s)")
            @test a / a0 < 1.0
        end
    finally
        rmprocs(added)
    end
end
