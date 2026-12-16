# test/test_rlr_capped_rings.jl -- the RLR cylinder on a CAPPED ring rule (Springsteel
# `max_ring_points`, `capped_ring_layout`; config `grid.max_ring_points`,
# `grid.capped_ring_layout`, `grid.max_wavenumber`).
#
# Present rule: ring i (global index from the axis) has N = 4 + 4i points and carries k ≤ i.
# A cap N_cap gives ring i N = min(4 + 4i, N_cap) points and k ≤ N/4 - 1, so beyond the cap
# radius every ring has N_cap points and carries k ≤ N_cap/4 - 1. The spectral array keeps its
# shape (the wavenumbers above every ring's capacity hold zeros).
#
# Unset, every grid is the one built before the keys (the suite's pinned values are that proof;
# here the config text and the grid parameters). Capped: the config surface and its refusals,
# the nest plumbing (every patch caps its own global ring index; the collar rows follow the
# parent's own rings), the ring_zeros preflight under a cap, the weak-form horizontal mixing on
# capped rings (conservation, angular momentum, agreement with the uncapped grid in the low
# wavenumbers, one tile = two tiles), the refit's conservation of a short dry and a short moist
# run (the uncapped tolerances of test_rlr_mass_conservation.jl), and the wavenumbers above the
# rings' capacity staying exactly zero through the steps. The restart round trip and the NetCDF
# provenance on a capped grid are in test_bitwise_restart.jl ("rlr_cap").
#
# Every model-side reader takes the ring's points and wavenumbers from the grid
# (`jbasis.data[q, 1].params.yDim` / `.kmax`); the weights below do the same.

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Printf

include("fvw_model_fixtures.jl")

const CR_OWB = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
const CR_RLR = ["run.equation_set=moist_compressible_RLR", "grid.geometry=RLR",
                "grid.boundaries=[0.0,24000.0]", "grid.num_cells=[6]",
                "grid.z_top=10000.0", "grid.num_cells_k=10",
                "physics.microphysics.ice=none", "physics.radiation.scheme=none",
                "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false"]

cr_errmsg(f) = try
    f(); ""
catch e
    sprint(showerror, e)
end

cr_cfg(root, extra...) = load_config(CR_OWB; set = vcat(["output.dir=$root"], CR_RLR, collect(extra)))

"The capped fixture grid keywords (`cap = 0`: none, the present rule)."
cr_kw(cap; layout = :cell_stagger) = cap == 0 ? (;) :
    (; max_ring_points = cap, capped_ring_layout = layout)

"Points and wavenumber capacity of every ring of `patch`, from the grid itself."
cr_rings(patch) = ([patch.jbasis.data[q, 1].params.yDim for q in 1:patch.params.iDim],
                   [patch.jbasis.data[q, 1].params.kmax for q in 1:patch.params.iDim])

"The cylinder's quadrature weight of every RLR mish point, W_r r (2π/N_q) W_z, N_q the ring's own."
function cr_weights(patch)
    gp = patch.params
    pts = Scythe.getGridpoints(patch)
    isb = patch.ibasis.data[1, 1]; ksb = patch.kbasis.data[1]
    _, qwi = Springsteel.CubicBSpline._quadrature_rule(isb.params.mubar, isb.params.quadrature)
    _, qwk = Springsteel.CubicBSpline._quadrature_rule(ksb.params.mubar, ksb.params.quadrature)
    rm = isb.mishPoints
    N, _ = cr_rings(patch)
    W = zeros(size(pts, 1))
    for g in eachindex(W)
        i = findfirst(==(pts[g, 1]), rm)
        k = mod1(g, gp.kDim)
        W[g] = qwi[mod1(i, isb.params.mubar)] * isb.params.DX * pts[g, 1] * (2π / N[i]) *
               qwk[mod1(k, ksb.params.mubar)] * ksb.params.DX
    end
    return W
end

"The spectral rows of the wavenumbers ABOVE `kc` (both parts), every vertical mode."
function cr_rows_above(gp, kc)
    nwn = gp.iDim + gp.patchOffsetL
    nblk = 1 + 2 * nwn
    rows = Int[]
    for z in 1:gp.b_kDim, part in (2 * kc + 1):(2 * nwn)
        r1 = (z - 1) * nblk * gp.b_iDim + part * gp.b_iDim
        append!(rows, (r1 + 1):(r1 + gp.b_iDim))
    end
    return rows
end

"The spectral rows of the wavenumbers 0..kc (both parts), every vertical mode."
function cr_rows_upto(gp, kc)
    nwn = gp.iDim + gp.patchOffsetL
    nblk = 1 + 2 * nwn
    rows = Int[]
    for z in 1:gp.b_kDim, part in 0:(2 * kc)
        r1 = (z - 1) * nblk * gp.b_iDim + part * gp.b_iDim
        append!(rows, (r1 + 1):(r1 + gp.b_iDim))
    end
    return rows
end

"""
Largest |DFT coefficient| above each ring's k_max, over every ring, level and the slots
`slots`, relative to the largest coefficient of the slot: the ring physical values hold
nothing the ring does not carry.
"""
function cr_ring_leak(patch, phys, slots)
    gp = patch.params; kD = gp.kDim
    N, km = cr_rings(patch)
    worst = 0.0
    for s in slots
        smax = 0.0; leak = 0.0
        row = 0
        for q in 1:gp.iDim
            n = N[q]
            for z in 1:kD
                f = [phys[row + (l - 1) * kD + z, s, 1] for l in 1:n]
                for k in 0:(n ÷ 2)
                    c = abs(sum(f[l] * cis(-k * 2π * (l - 1) / n) for l in 1:n)) / n
                    smax = max(smax, c)
                    k > km[q] && (leak = max(leak, c))
                end
            end
            row += n * kD
        end
        worst = max(worst, leak / max(smax, floatmin()))
    end
    return worst
end

# One tile, the model loop (test_rlr_mass_conservation.jl `rmc_run`), with the ring's own
# weights: per step the change of each conserved slot across the dynamics and across the refit,
# and the largest spectral entry above `kc` after every refit.
function cr_run(model, patch, nsteps, names; kc = typemax(Int))
    V = model.grid_params.vars
    W = cr_weights(patch)
    tiles = calcTileSizes(patch, 1)
    shared = SharedArray{Float64}(size(patch.spectral)); shared .= patch.spectral
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mt = createModelTile(patch, tiles[1], model, firstMap)
    splineTransform!(shared, patch, mt.tile)
    dyn = Dict(n => zeros(nsteps) for n in names); fit = Dict(n => zeros(nsteps) for n in names)
    pre = Dict{String,Vector{Float64}}()
    above = kc < typemax(Int) ? cr_rows_above(patch.params, kc) : Int[]
    amax = 0.0
    for t in 1:(nsteps + 1)
        shared .= 0.0
        tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
        for n in names
            t > 1 && (fit[n][t-1] = sum(W .* (view(mt.tile.physical, :, V[n], 1) .- pre[n])))
        end
        isempty(above) || (amax = max(amax, maximum(abs, view(mt.tile.spectral, above, :))))
        t == nsteps + 1 && break
        for c in 1:Springsteel.num_columns(mt.tile)
            Scythe.advance_column(mt, c, t)
        end
        for n in names
            pre[n] = copy(view(mt.var_np1, :, V[n]))
            dyn[n][t] = sum(W .* (pre[n] .- view(mt.tile.physical, :, V[n], 1)))
        end
        Scythe.calcTendency(mt)
        halo = Scythe.extract_halo_values(mt.tile)
        Scythe.write_tile_to_shared!(shared, mt.tile, mt.patch_b_iDim)
        Scythe.accumulate_at_map!(shared, mt.haloSendMap, halo)
        splineTransform!(shared, patch, mt.tile)
    end
    rdbar = collect(view(Scythe.ref_rho_d(mt.ref_state), :, 1))
    kDim = model.grid_params.kDim
    Md = sum(W .* [rdbar[mod1(g, kDim)] for g in eachindex(W)])
    return (; dyn, fit, Md, mt, W, amax)
end

# ── the weak-form horizontal mixing instrument (test_horizontal_mixing_weak_rlr.jl's) ──────

function cr_tiles(model, patch, ntiles)
    tiles = calcTileSizes(patch, ntiles)
    shared = SharedArray{Float64}(size(patch.spectral))
    shared .= patch.spectral
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mts = Scythe.ModelTile[]
    push!(mts, createModelTile(patch, tiles[1], model, firstMap))
    for i in 2:ntiles
        push!(mts, createModelTile(patch, tiles[i], model, mts[i-1].haloSendMap))
    end
    for mt in mts
        splineTransform!(shared, patch, mt.tile)
    end
    return mts, shared
end

function cr_merge(model, mts, specs)
    shared = SharedArray{Float64}(size(createGrid(model.grid_params).spectral))
    shared .= 0.0
    saved = [copy(mt.tile.spectral) for mt in mts]
    for (mt, s) in zip(mts, specs)
        mt.tile.spectral .= s
    end
    halos = [Scythe.extract_halo_values(mt.tile) for mt in mts]
    for mt in mts
        Scythe.write_tile_to_shared!(shared, mt.tile, mt.patch_b_iDim)
    end
    for i in 2:length(mts)
        Scythe.accumulate_at_map!(shared, mts[i].haloReceiveMap, halos[i-1])
    end
    Scythe.accumulate_at_map!(shared, mts[end].haloSendMap, halos[end])
    for (mt, s) in zip(mts, saved)
        mt.tile.spectral .= s
    end
    out = createGrid(model.grid_params)
    out.spectral .= shared
    gridTransform!(out)
    return out
end

"One step on `ntiles` tiles: the weak increment alone (solved patch), its raw B-vector, the tiles."
function cr_hstep(model, patch, ntiles)
    mts, shared = cr_tiles(model, patch, ntiles)
    shared .= 0.0
    for mt in mts
        tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
        Scythe.hmix_weak_prepass!(mt)
        for c in 1:Springsteel.num_columns(mt.tile)
            Scythe.advance_column(mt, c, 1)
        end
    end
    incs = Matrix{Float64}[]
    for mt in mts
        z = zeros(size(mt.tile.spectral))
        if mt.hmix.active
            Scythe.hmix_weak_apply!(mt.hmix, z, model.ts)
            mt.hmix.ready = true
        end
        push!(incs, z)
    end
    inc = cr_merge(model, mts, incs)
    return inc, mts, incs
end

const CR_K = 300.0
const CR_SMAG = Dict{Symbol,Float64}(:C_s => 0.2, :K_min => 5.0, :Khdiff_water => -1.0,
                                     :Khdiff_heat => -1.0)
const CR_CONST = Dict{Symbol,Float64}(:Khdiff_water => CR_K, :Khdiff_heat => CR_K)
const CR_MSMAG = Dict{Symbol,Float64}(:C_s => 0.2, :K_min => 5.0)
const CR_MCONST = Dict{Symbol,Float64}(:Khdiff => CR_K, :Khdiff_heat => 0.0)
# every vertical rule natural except w's, and v natural at the outer wall (ψ in v's space)
cr_nat(l, r, y, tb) = (for k in keys(tb); k == "w" || (tb[k] = NaturalBC()); end; r["v"] = NaturalBC())

"The fixture's RLR seed with azimuthal modulation `azm`, a vapor plume, a pressure bump and a vortex."
function cr_seed!(patch, pts, model, col; azm = λ -> 1.0 + 0.3 * cos(λ) + 0.2 * sin(2λ) + 0.1 * cos(3λ - 0.4),
                  vortex = false)
    fvm_seed!(patch, pts, model, col; rlr = true, azm = azm)
    V = model.grid_params.vars
    rv = Scythe.mc_slot(V, "rho_v")
    for g in 1:size(patch.physical, 1)
        r = pts[g, 1]; lam = pts[g, 2]; z = pts[g, end]
        a = azm(lam)
        patch.physical[g, rv, 1] = 1.0e-3 * a * exp(-((r - 0.4 * FVM_SPAN) / 4000.0)^2 -
                                                    ((z - 2500.0) / 1200.0)^2)
        b = a * exp(-((r - 0.6 * FVM_SPAN) / 5000.0)^2 - ((z - 3000.0) / 2000.0)^2)
        patch.physical[g, V["p"], 1] += 80.0 * b
        patch.physical[g, V["rho_d"], 1] -= 4.0e-3 * b
        vortex && (patch.physical[g, V["v"], 1] += (6.0 * (r / 8000.0) * exp(0.5 * (1 - (r / 8000.0)^2)) *
                                                    a + 1.5 * (r / FVM_SPAN)^3) * cos(pi * z / FVM_ZTOP))
    end
    spectralTransform!(patch)
    gridTransform!(patch)
    return nothing
end

cr_rel(w, D) = sum(w .* D) / sum(w .* abs.(D))

@testset "RLR capped ring rule" begin
    tmp = mktempdir()

    @testset "config surface: defaults = the present rule, written only when set, typed" begin
        g = Scythe.GridSection()
        @test g.max_ring_points == 0 && g.capped_ring_layout === :cell_stagger && g.max_wavenumber == -1
        @test Scythe.CAPPED_RING_LAYOUTS == (:cell_stagger, :aligned, :ring_stagger)
        off = cr_cfg(tmp)
        txt = Scythe.canonical_toml(off)
        @test !occursin("max_ring_points", txt) && !occursin("capped_ring_layout", txt) &&
              !occursin("max_wavenumber", txt)
        # an explicitly written default is the same config (and the same hash)
        @test Scythe.config_hash(cr_cfg(tmp, "grid.max_ring_points=0", "grid.max_wavenumber=-1")) ==
              Scythe.config_hash(off)
        on = cr_cfg(tmp, "grid.max_ring_points=32", "grid.capped_ring_layout=aligned",
                    "grid.max_wavenumber=5")
        @test on.grid.max_ring_points == 32 && on.grid.capped_ring_layout === :aligned &&
              on.grid.max_wavenumber == 5
        txt = Scythe.canonical_toml(on)
        @test occursin("max_ring_points = 32", txt) && occursin("capped_ring_layout = \"aligned\"", txt) &&
              occursin("max_wavenumber = 5", txt)
        @test Scythe.config_hash(on) != Scythe.config_hash(off)
        # the default layout is written with a cap (the record states the layout that ran)
        @test occursin("capped_ring_layout = \"cell_stagger\"",
                       Scythe.canonical_toml(cr_cfg(tmp, "grid.max_ring_points=32")))
        p = write_config(on, joinpath(tmp, "on.toml"))
        @test load_config(p) == on
        @test occursin("cell_stagger", cr_errmsg(() -> cr_cfg(tmp, "grid.capped_ring_layout=staggered")))
    end

    @testset "refusals" begin
        bm(extra...) = cr_errmsg(() -> build_model(cr_cfg(tmp, extra...)))
        # not the Fourier cylinder: the XZ slice, the axisymmetric set, the 3-D box
        for set in (["output.dir=$tmp"],
                    ["output.dir=$tmp", "run.equation_set=moist_compressible_axisym"])
            for key in ("grid.max_ring_points=32", "grid.max_wavenumber=4")
                msg = cr_errmsg(() -> build_model(load_config(CR_OWB; set = vcat(set, [key]))))
                @test occursin(split(key, "=")[1], msg) && occursin("RLR", msg)
            end
        end
        for bad in ("grid.max_ring_points=30", "grid.max_ring_points=4", "grid.max_ring_points=-8")
            msg = bm(bad)
            @test occursin("grid.max_ring_points", msg) && occursin("multiple of 4", msg)
        end
        @test occursin("needs grid.max_ring_points", bm("grid.capped_ring_layout=aligned"))
        @test occursin("grid.max_wavenumber", bm("grid.max_wavenumber=-2"))
        @test occursin("exact_si", bm("grid.max_ring_points=32", "numerics.exact_si=true",
                                      "numerics.state_dependent_si=false"))
    end

    @testset "config -> grid parameters: unset = the parameters built before the keys" begin
        m0 = build_model(cr_cfg(tmp))
        gp0 = m0.grid_params
        @test Scythe.ring_cap(gp0) == 0
        @test all(==(-1), values(gp0.max_wavenumber))
        g0 = createGrid(gp0)
        N0, k0 = cr_rings(g0)
        @test N0 == [4 + 4 * i for i in 1:gp0.iDim] && k0 == collect(1:gp0.iDim)
        for (cap, lay) in ((16, :cell_stagger), (32, :cell_stagger), (32, :aligned), (32, :ring_stagger))
            m = build_model(cr_cfg(tmp, "grid.max_ring_points=$cap", "grid.capped_ring_layout=$lay"))
            gp = m.grid_params
            @test gp.max_ring_points == cap && gp.capped_ring_layout === lay
            g = createGrid(gp)
            N, km = cr_rings(g)
            @test N == [min(4 + 4 * i, cap) for i in 1:gp.iDim]
            @test km == [min(i, cap ÷ 4 - 1) for i in 1:gp.iDim]
            # the spectral array keeps its shape; the tiles carry the cap
            @test size(g.spectral) == size(g0.spectral)
            @test all(t.params.max_ring_points == cap for t in calcTileSizes(g, 2))
        end
        # a global truncation below the capacity
        m = build_model(cr_cfg(tmp, "grid.max_ring_points=32", "grid.max_wavenumber=4"))
        @test all(==(4), values(m.grid_params.max_wavenumber))
        @test cr_rings(createGrid(m.grid_params))[2] == [min(i, 4) for i in 1:m.grid_params.iDim]
    end

    @testset "nests: every patch caps its own global ring index; collar rows from the parent's rings" begin
        nest2 = ["grid.boundaries=[0.0,12000.0,24000.0]", "grid.num_cells=[4,2]",
                 "timestep.ts_per_patch=[0.5,0.5]"]
        nest = build_model(cr_cfg(tmp, nest2..., "grid.max_ring_points=16"))
        models, topo = build_nest(nest)
        for mi in models
            gp = mi.grid_params
            @test gp.max_ring_points == 16 && gp.capped_ring_layout === :cell_stagger
            N, km = cr_rings(createGrid(gp))
            @test N == [min(4 + 4 * (r + gp.patchOffsetL), 16) for r in 1:gp.iDim]
            @test km == [min(r + gp.patchOffsetL, 3) for r in 1:gp.iDim]
        end
        # the collar: the parent's rows of one cell of rings, each ring's own count and capacity
        iface = topo.interfaces[1]
        p = iface.parent
        gpp = models[p].grid_params
        gpar = createGrid(gpp)
        Np, kmp = cr_rings(gpar)
        ppts = Scythe.getGridpoints(gpar)
        rad = Float64[]; row = 0
        for q in 1:gpp.iDim
            push!(rad, ppts[row + 1, 1]); row += Np[q] * gpp.kDim
        end
        xint = 12000.0
        sel = iface.parent_side === :left ? findall(<(xint - 1e-9), rad) : findall(>(xint + 1e-9), rad)
        @test !isempty(sel) && all(Np[sel] .< 4 .+ 4 .* (sel .+ gpp.patchOffsetL))   # the cap binds there
        @test length(iface.collar_rows) == sum(Np[sel]) * gpp.kDim
        @test iface.collar_kmax == vcat([fill(kmp[q], Np[q]) for q in sel]...)
        @test size(iface.collar_pts, 1) == sum(Np[sel])
        # uncapped, the same nest keeps the present-rule collar (4 + 4 ri points, k ≤ ri)
        mu, tu = build_nest(build_model(cr_cfg(tmp, nest2...)))
        gpu = mu[p].grid_params
        @test tu.interfaces[1].collar_kmax ==
              vcat([fill(q + gpu.patchOffsetL, 4 + 4 * (q + gpu.patchOffsetL)) for q in sel]...)
    end

    @testset "ring_zeros preflight: a cap bounds the highest constrained wavenumber" begin
        # a fine axis patch (child, R3X right edge): refused under the ragged truncation, runs
        # under a cap whose capacity keeps the constrained rings out of the interface cells
        nest2 = ["grid.boundaries=[0.0,12000.0,24000.0]", "grid.num_cells=[4,2]",
                 "timestep.ts_per_patch=[0.5,0.5]", "numerics.wavenumber_cut=ring_zeros"]
        @test occursin("nest interface", cr_errmsg(() -> build_model(cr_cfg(tmp, nest2...))))
        nest = build_model(cr_cfg(tmp, nest2..., "grid.max_ring_points=8"))
        models, _ = build_nest(nest)
        @test createGrid(models[1].grid_params) isa Springsteel.SpringsteelGrid
        @test Scythe.ring_cap_capacity(models[1].grid_params) == 1
        @test Scythe.ring_cap_capacity((; geometry = "RLR")) == typemax(Int)   # no field: no cap
    end

    @testset "weak-form horizontal mixing on capped rings: $kl" for (kl, pp) in
            (("Smagorinsky water + heat", CR_SMAG), ("constant K water + heat", CR_CONST))
        mktempdir() do tdir
            for cap in (16, 32)
                model, patch, pts, col = fvm_model(tdir, "hc$cap"; fv = false, rlr = true, ppx = pp,
                                                   nwave = -1, precipitation = true, gpkw = cr_kw(cap))
                cr_seed!(patch, pts, model, col)
                inc, mts, specs = cr_hstep(model, patch, 1)
                hm = mts[1].hmix
                @test hm.rnpts == cr_rings(patch)[1] && hm.rkmax == cr_rings(patch)[2]
                w = cr_weights(patch)
                V = model.grid_params.vars
                for nm in ("rho_v", "rho_c", "rho_r", "E_t")
                    D = inc.physical[:, Scythe.mc_slot(V, nm), 1]
                    @test sum(w .* abs.(D)) > 0.0
                    r = cr_rel(w, D)
                    @printf("  capped %2d %-26s %-6s ∫Δ/∫|Δ| = %+.2e\n", cap, kl, nm, r)
                    @test abs(r) <= 1.0e-13
                end
                @test all(inc.physical[:, V["rho_d"], 1] .== 0.0)
                @test maximum(abs.(hm.Fy)) > 0.0
                # nothing written above the rings' capacity
                kc = cap ÷ 4 - 1
                @test all(specs[1][cr_rows_above(patch.params, kc), :] .== 0.0)
                # one tile = two tiles
                model2, patch2, pts2, col2 = fvm_model(tdir, "hd$cap"; fv = false, rlr = true, ppx = pp,
                                                       nwave = -1, precipitation = true, gpkw = cr_kw(cap))
                cr_seed!(patch2, pts2, model2, col2)
                inc2, _, _ = cr_hstep(model2, patch2, 2)
                for nm in ("rho_v", "E_t", "p", "Q_ss")
                    s = Scythe.mc_slot(V, nm)
                    a = inc.physical[:, s, 1]; b = inc2.physical[:, s, 1]
                    @test maximum(abs.(a)) > 0.0
                    @test maximum(abs.(a .- b)) <= 1.0e-12 * maximum(abs.(a))
                end
            end
        end
    end

    @testset "weak-form mixing: capped = uncapped in the wavenumbers a smooth low-k state holds" begin
        # Constant K (a linear operator) on a state with wavenumbers ≤ 2 in every slot: the
        # increment's B-vector in k ≤ 2 is the uncapped grid's: the ring sums of the capped
        # rings integrate the k ≤ 2 content exactly as the uncapped ones do. Measured to
        # rounding for every leg (the water legs too, whose flux is of a quotient).
        mktempdir() do tdir
            azm = λ -> 1.0 + 0.3 * cos(λ) + 0.2 * sin(2λ)
            res = Dict{Int,Any}()
            for cap in (0, 32, 16)
                model, patch, pts, col = fvm_model(tdir, "lk$cap"; fv = false, rlr = true, ppx = CR_CONST,
                                                   nwave = -1, precipitation = true, gpkw = cr_kw(cap))
                cr_seed!(patch, pts, model, col; azm = azm)
                inc, mts, specs = cr_hstep(model, patch, 1)
                res[cap] = (; model, spec = specs[1], st = copy(mts[1].tile.spectral))
            end
            V = res[0].model.grid_params.vars
            rows = cr_rows_upto(res[0].model.grid_params, 2)
            for cap in (32, 16), nm in ("E_t", "rho_v", "rho_c")
                s = Scythe.mc_slot(V, nm)
                a = res[cap].spec[rows, s]; b = res[0].spec[rows, s]
                d = maximum(abs.(a .- b)) / maximum(abs.(b))
                ds = maximum(abs.(res[cap].st[rows, s] .- res[0].st[rows, s])) / maximum(abs.(res[0].st[rows, s]))
                @printf("  low-k agreement cap %2d %-6s: increment k ≤ 2 |Δb|/|b| = %.2e (state %.2e)\n",
                        cap, nm, d, ds)
                # measured 5e-16 .. 6e-15 (caps 16 and 32)
                @test ds <= 1.0e-13
                @test d <= 1.0e-13
            end
        end
    end

    @testset "momentum leg on capped rings: angular momentum as on the uncapped grid, filter off ($kl)" for (kl, ppm) in
            (("Smagorinsky", CR_MSMAG), ("constant K", CR_MCONST))
        # Σ W ψ v̇ vanishes up to the RLR ring-truncation residual (wavenumber k's radial spline
        # is nonzero at the inner rings that do not carry k; test_horizontal_mixing_weak_rlr.jl):
        # on this seed (wavenumbers 1-3 in the vortex, the ragged truncation) it is ~1e-9 on the
        # uncapped grid for both K. A cap adds no residual of its own: the capped value is the
        # uncapped one to 1e-11 (measured 9.36e-10 / 9.66e-10 at caps 0, 16, 32).
        mktempdir() do tdir
            rel0 = NaN
            for cap in (0, 16, 32)
                model, patch, pts, col = fvm_model(tdir, "am$cap"; fv = false, rlr = true, ppx = ppm,
                                                   nwave = -1, bcmod = cr_nat,
                                                   gpkw = (; l_q = Dict("default" => 0.0), cr_kw(cap)...))
                cr_seed!(patch, pts, model, col; vortex = true)
                ph = copy(patch.physical)
                inc, mts, specs = cr_hstep(model, patch, 1)
                mt = mts[1]; hm = mt.hmix; kD = model.grid_params.kDim
                @test hm.mom
                w = cr_weights(patch)
                rho = [Scythe._hm_rho(hm, ph, g, mod1(g, kD), ph[g, hm.ird, 1] + mt.ebudget.rho_dbar[mod1(g, kD)],
                                      Scythe._HM_V) for g in 1:size(ph, 1)]
                psi = zeros(size(ph, 1))
                for g in eachindex(psi)
                    rp = ph[g, hm.ird, 1] + sum(hm.ralpha[j] * ph[g, hm.rslots[j], 1] for j in eachindex(hm.rslots); init = 0.0)
                    psi[g] = hm.PSI[g, Scythe._HM_PSI_V] + pts[g, 1] * (rho[g] - rp)
                end
                V = model.grid_params.vars
                d = inc.physical[:, V["v"], 1]
                rel = sum(w .* psi .* d) / sum(w .* abs.(psi .* d))
                @printf("  capped %2d momentum %-11s v: ∫wψv̇/∫|wψv̇| = %+.2e\n", cap, kl, rel)
                @test maximum(abs.(d)) > 0.0
                cap == 0 && (rel0 = rel)
                @test abs(rel) <= 1.0e-8
                @test abs(rel - rel0) <= 0.05 * abs(rel0) + 1.0e-13
                cap > 0 && @test all(specs[1][cr_rows_above(patch.params, cap ÷ 4 - 1), :] .== 0.0)
            end
        end
    end

    @testset "refit conservation, short $(moist ? "moist" : "dry") run (cap $cap, $lay)" for moist in (false, true),
            (cap, lay) in ((0, :cell_stagger), (16, :cell_stagger), (32, :cell_stagger), (32, :aligned))
        mktempdir() do tdir
            model, patch, pts, col = fvm_model(tdir, "rc"; fv = false, condensation = moist,
                                               precipitation = moist, rlr = true, nwave = -1,
                                               gpkw = cr_kw(cap; layout = lay))
            fvm_seed!(patch, pts, model, col; rlr = true)
            names = ["rho_d", "E_t", "rho_v"]
            kc = cap == 0 ? typemax(Int) : cap ÷ 4 - 1
            r = cr_run(model, patch, 10, names; kc = kc)
            V = model.grid_params.vars
            fit_d = maximum(abs, r.fit["rho_d"]) / r.Md
            Wabs(n) = sum(r.W .* abs.(view(r.mt.tile.physical, :, V[n], 1)))
            fit_e = maximum(abs, r.fit["E_t"]) / Wabs("E_t")
            fit_v = maximum(abs, r.fit["rho_v"]) / Wabs("rho_v")
            step_d = maximum(abs, r.fit["rho_d"] .+ r.dyn["rho_d"]) / r.Md
            @printf("  %-5s cap %2d %-12s: refit rho_d %.1e, E_t %.1e, rho_v %.1e; whole step rho_d %.1e; above-cap max %.1e\n",
                    moist ? "moist" : "dry", cap, lay, fit_d, fit_e, fit_v, step_d, r.amax)
            @test all(isfinite, r.mt.tile.physical)
            # the uncapped tolerances of test_rlr_mass_conservation.jl
            @test fit_d < 1e-17
            @test fit_e < 1e-14
            @test fit_v < 1e-11
            if cap > 0
                # the wavenumbers above every ring's capacity stay EXACTLY zero through the steps
                @test r.amax == 0.0
                # and the ring values hold nothing above their own ring's k_max
                leak = cr_ring_leak(patch, r.mt.tile.physical,
                                    [V["u"], V["v"], V["w"], V["E_t"], Scythe.mc_slot(V, "rho_v")])
                @printf("  %-5s cap %2d %-12s: largest ring DFT coefficient above the ring k_max / max = %.1e\n",
                        moist ? "moist" : "dry", cap, lay, leak)
                @test leak <= 1.0e-13
            end
        end
    end
end
