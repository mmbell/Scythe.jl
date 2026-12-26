# test/fvw_model_fixtures.jl -- fixtures of test/test_water_transport_model.jl (the FV water
# transport coupled to the model). Included, not a test file of its own.

using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Springsteel: NeumannBC, DirichletBC, NaturalBC, PeriodicBC
import Springsteel.Thermodynamics: rho_v_sat, L_v, Rd, Rv, Cpv, gravity

include("vapor_transform_fixtures.jl")
const VTF = VaporTransformFixtures

const FVM_SPAN = 24.0e3
const FVM_NCELL = 8
const FVM_ZTOP = 10.0e3
const FVM_NCELL_K = 20
const FVM_SPAN_J = 9.0e3
const FVM_NCELL_J = 3
const FVM_CHEB_K = 25

function fvm_model(tmpdir, tag; fv = true, mode = :fv, ice = false, ts = 0.5,
                   condensation = true, precipitation = true, rh = z -> 0.7,
                   periodic = false, mynn = false, axisym = false, rlr = false, nwave = 3,
                   rrr = false, ncell_j = FVM_NCELL_J, pery = periodic, sfc = false, cheb = false,
                   extra = Dict{Symbol,Any}(), gpkw = (;), ppx = Dict{Symbol,Float64}(),
                   bcmod = nothing)
    # `rrr = true`: the 3-D Cartesian box (moist_compressible_RRR on the RRR grid), y over
    # [0, FVM_SPAN_J] in `ncell_j` cells; the slice's x-face rules, and on the y faces v
    # Dirichlet with everything else Neumann (`pery`: periodic in y).
    # `cheb = true`: the slice or the axisymmetric cylinder on the RZ grid (a CHEBYSHEV vertical,
    # FVM_CHEB_K Gauss-Lobatto points) instead of the B-spline one.
    # `rlr = true`: the 3-D cylinder (moist_compressible_RLR on the RLR grid, azimuthal
    # wavenumbers up to `nwave`) on the same radius-height mish, with the axisymmetric set's
    # lateral rules (every wavenumber shares them). `gpkw`: extra GridParameters keywords
    # (the cylinder axis keys, test_axis_keys.jl); `nwave = -1` is the ragged truncation.
    rlr && (axisym = true)
    opts = Dict{Symbol,Any}(:semiimplicit => true, :exact_reference_state => true,
                            :consistent_qss_reference => true, :hydrostatic_reference => true,
                            :precipitation => precipitation, :vertical_mixing => false,
                            :condensate_transform => :none, :rain_transform => :none,
                            :condensation => condensation)
    if ice
        opts[:rain_moments] = 2
        opts[:rain_number_transform] = :none
        opts[:ice_microphysics] = :ishmael
        opts[:ice_transform] = :none
    end
    fv && (opts[:water_transport] = mode)
    if mynn
        # the MYNN boundary layer, its TKE seeded by `fvm_seed!` (no cold start), no surface
        # fluxes (the eddy diffusion alone)
        opts[:mynn] = true
        opts[:mynn_init] = :zero
        opts[:mynn_interval] = 2 * ts
        opts[:mynn_trace] = false
        opts[:surface_fluxes] = sfc      # `sfc = true`: the surface layer's fluxes as well
    end
    merge!(opts, extra)
    # `axisym = true`: the axisymmetric set on the same RiRk slice read as radius-height, with
    # the TC case's lateral rules (axis: u, v Dirichlet, everything else Neumann; outer wall: u
    # Dirichlet, everything else Neumann)
    varnames = Scythe.mc_var_names(opts; cyl = axisym || rrr)
    vars = Dict(v => i for (i, v) in enumerate(varnames))
    scalar = Dict{String,Any}(v => NeumannBC() for v in varnames)
    side_bc = periodic ? Dict{String,Any}(v => PeriodicBC() for v in varnames) :
              axisym ? merge(scalar, Dict{String,Any}("u" => DirichletBC())) :
              merge(scalar, Dict{String,Any}("u" => DirichletBC(), "w" => DirichletBC()))
    axis_bc = merge(scalar, Dict{String,Any}("u" => DirichletBC(), "v" => DirichletBC()))
    y_bc = pery ? Dict{String,Any}(v => PeriodicBC() for v in varnames) :
           merge(scalar, Dict{String,Any}("v" => DirichletBC()))
    tb = merge(scalar, Dict{String,Any}("w" => DirichletBC()))
    for v in varnames
        (v == "rho_r" || v == "n_r" || startswith(v, "rho_i") || startswith(v, "n_i") ||
         startswith(v, "a_i") || startswith(v, "c_i")) && (tb[v] = NaturalBC())
    end
    # `bcmod(left, right, y, tb)`: edit the boundary-condition Dicts (the lateral left face —
    # the axis on the cylinder —, the right face, the y faces and the vertical) before the grid
    left_bc = axisym ? axis_bc : side_bc
    right_bc = bcmod === nothing ? side_bc : copy(side_bc)
    if bcmod !== nothing
        left_bc = copy(left_bc); y_bc = copy(y_bc)
        bcmod(left_bc, right_bc, y_bc, tb)
    end
    gp = GridParameters(; geometry = rlr ? "RLR" : rrr ? "RRR" : cheb ? "RZ" : "RiRk",
        iMin = 0.0, iMax = FVM_SPAN, num_cells_i = FVM_NCELL,
        (rrr ? (; jMin = 0.0, jMax = FVM_SPAN_J, num_cells_j = ncell_j, BCD = y_bc, BCU = y_bc) : (;))...,
        kMin = 0.0, kMax = FVM_ZTOP,
        (cheb ? (; kDim = FVM_CHEB_K) : (; num_cells_k = FVM_NCELL_K))...,
        (rlr ? (; max_wavenumber = Dict(v => nwave for v in varnames)) : (;))...,
        BCL = left_bc, BCR = right_bc, BCB = tb, BCT = tb, vars = vars,
        gpkw...)
    ref_file = joinpath(tmpdir, "fvm_$(tag).ref")
    pp = Dict{Symbol,Float64}(:Khdiff => 0.0, :Kvdiff => 0.0, :Kvdiff_heat => 0.0,
                              :Kvdiff_water => 0.0, :Kv_mudiff => 0.0, :tau_qss => 10.0,
                              :alpha => 0.0, :z_damp => 20.0e3, :f => 0.0, :N_r => 1.0e-3)
    mynn && merge!(pp, Dict{Symbol,Float64}(:Cd => -1.0, :Ls => 0.0, :Ck => 1.0e-3, :U_min => 1.0,
                                            :l_inf => 80.0, :SST => 300.0, :mynn_K_max => Inf))
    merge!(pp, ppx)            # `ppx`: extra physical parameters (horizontal mixing, ...)
    model = ModelParameters(ts = ts, integration_time = 10.0, output_interval = 10.0,
        equation_set = rlr ? "moist_compressible_RLR" : rrr ? "moist_compressible_RRR" :
                       axisym ? "moist_compressible_axisym" : "moist_compressible_XZ",
        ref_state_file = ref_file,
        grid_params = gp, physical_params = pp, options = opts,
        output_dir = tmpdir, initial_conditions = "ics.csv")
    gp = model.grid_params
    patch = createGrid(gp)
    pts = Scythe.getGridpoints(patch)
    z = pts[1:gp.kDim, end]
    col = VTF.vt_column(z, rh)
    Scythe.write_exact_ref_mc(ref_file, z, col.p_Pa, col.rho_d, col.rho_v, col.rho_c)
    return model, patch, pts, col
end

# Physical-space seed: a cloud sheet, a rain blob (with number under two moments), ice aloft,
# a divergent overturning (u, w), each condensate raised in E_t at fixed T.
# `periodic = true`: a seam-crossing flow (a uniform `ubg` plus a periodic overturning) and the
# rain blob centred at `xr` (near the right edge by default, so it advects across the seam).
# `axisym = true`: x is the radius; w = wamp cos(π r/L) sin(π z/H) (zero radial gradient at the
# axis and the outer wall: up the axis, down at the wall), u as walled (zero at both).
# `rlr = true` (the RLR grid, column 2 the azimuth λ): the axisymmetric seed times the azimuthal
# modulation `azm(λ)` (wavenumbers 1-3), plus a tangential wind v of the u pattern, so every
# wavenumber the grid carries is loaded.
function fvm_seed!(patch, pts, model, col; amp = 1.0e-3, ramp = 1.0e-3, iamp = 3.0e-4,
                   wamp = 2.0, uamp = 3.0, qconst = nothing, periodic = false,
                   ubg = 8.0, xr = periodic ? FVM_SPAN - 2000.0 : 9000.0, axisym = false,
                   rlr = false, vamp = 2.0, rrr = false,
                   ymod = y -> 1.0 + 0.3 * cos(2pi * y / FVM_SPAN_J + 0.4),
                   azm = λ -> 1.0 + 0.3 * cos(λ) + 0.2 * sin(2λ) + 0.1 * cos(3λ - 0.4))
    rlr && (axisym = true)
    V = model.grid_params.vars
    kDim = model.grid_params.kDim
    ice = haskey(V, "rho_i1")
    patch.physical .= 0.0
    rc_i = Scythe.mc_slot(V, "rho_c"); rr_i = Scythe.mc_slot(V, "rho_r")
    for g in 1:size(patch.physical, 1)
        x = pts[g, 1]; z = pts[g, end]; k = mod1(g, kDim)
        a = rlr ? azm(pts[g, 2]) : rrr ? ymod(pts[g, 2]) : 1.0
        T = col.Tk[k]
        if qconst === nothing
            rc = VTF.vt_kink(z; amp)
            dx = periodic ? mod(x - xr + FVM_SPAN / 2, FVM_SPAN) - FVM_SPAN / 2 : x - xr
            rr = ramp * exp(-((z - 3000.0) / 700.0)^2 - (dx / 3000.0)^2)
        else
            rc = qconst * col.rho_d[k]; rr = 0.0
        end
        rc *= a; rr *= a
        patch.physical[g, rc_i, 1] = rc
        patch.physical[g, rr_i, 1] = rr
        e = rc * ((Cpv * T) - L_v(T) + (gravity * z)) + rr * ((Cpv * T) - L_v(T) + (gravity * z))
        if haskey(V, "n_r")
            patch.physical[g, V["n_r"], 1] = rr / 1.0e-7
        end
        if ice
            qi = iamp * exp(-((z - 7000.0) / 800.0)^2)
            patch.physical[g, V["rho_i1"], 1] = qi
            patch.physical[g, V["n_i1"], 1] = qi / 1.0e-10
            patch.physical[g, V["a_i1"], 1] = qi / 900.0 * 0.5
            patch.physical[g, V["c_i1"], 1] = qi / 900.0 * 0.5
            e += qi * ((Cpv * T) - Scythe.L_s(T) + (gravity * z))
        end
        # the MYNN TKE density (J/m^3): a boundary layer of ~1 m^2/s^2 below ~2 km
        haskey(V, "rho_e") && (patch.physical[g, V["rho_e"], 1] = col.rho_d[k] * exp(-z / 1500.0))
        patch.physical[g, V["E_t"], 1] = e
        patch.physical[g, V["u"], 1] = periodic ?
            ubg + uamp * cos(2pi * x / FVM_SPAN) * cos(pi * z / FVM_ZTOP) :
            uamp * sin(pi * x / FVM_SPAN) * cos(pi * z / FVM_ZTOP)
        patch.physical[g, V["w"], 1] = axisym ? wamp * cos(pi * x / FVM_SPAN) * sin(pi * z / FVM_ZTOP) :
                                       wamp * sin(2pi * x / FVM_SPAN) * sin(pi * z / FVM_ZTOP)
        if rrr
            # a y-modulated overturning plus a v of its own (zero on walled y faces)
            y = pts[g, 2]
            patch.physical[g, V["u"], 1] *= a
            patch.physical[g, V["w"], 1] *= a
            patch.physical[g, V["v"], 1] = vamp * sin(pi * y / FVM_SPAN_J) * cos(pi * z / FVM_ZTOP) *
                                           (1.0 + 0.4 * sin(2pi * x / FVM_SPAN + 0.7))
        end
        if rlr
            patch.physical[g, V["u"], 1] *= a
            patch.physical[g, V["w"], 1] *= a
            patch.physical[g, V["v"], 1] = vamp * sin(pi * x / FVM_SPAN) * cos(pi * z / FVM_ZTOP) *
                                           (1.0 + 0.4 * sin(pts[g, 2] + 0.7))
        end
    end
    # the seed's E_t is the total energy; the slot's convention (options[:condensate_energy_carry])
    Scythe.cec_slot!(patch.physical, model)
    raw = copy(patch.physical)          # the unfitted seed: the FV state starts from it
    spectralTransform!(patch)
    gridTransform!(patch)
    return raw
end

"""
Run `nsteps` with `ntiles` tiles in one process, replicating `model_loop`: tileTransform! (+
FV load), every column, phase A publish, the patch FV transport, phase B store, calcTendency,
the shared B-sum with halos, splineTransform!. Returns the patch (materialized, FV values
written in), the FV patch problem, and the per-step totals.
"""
function fvm_run(model, patch, ntiles, nsteps; record = nothing, raw = nothing, setup = nothing,
                 pre = nothing)
    tiles = calcTileSizes(patch, ntiles)
    shared = SharedArray{Float64}(size(patch.spectral))
    shared .= patch.spectral
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mtiles = Scythe.ModelTile[]
    push!(mtiles, createModelTile(patch, tiles[1], model, firstMap))
    for i in 2:ntiles
        push!(mtiles, createModelTile(patch, tiles[i], model, mtiles[i-1].haloSendMap))
    end
    masterHaloMap = mtiles[end].haloSendMap
    fv = mtiles[1].fvw.active
    fp = fv ? Scythe.fvw_patch(patch, model, mtiles[1].fvw) : nothing
    fv && Scythe.fvw_init_state!(fp, raw === nothing ? patch.physical : raw)
    (fv && setup !== nothing) && setup(fp)
    # each tile's first patch row (kDim per x point on the slice, jDim*kDim on the box, kDim·N_i
    # per ring on the RLR cylinder)
    rows = [Scythe.fvw_tile_rowstart(patch, model, mt.tilepoints[1, 1]) for mt in mtiles]
    for mt in mtiles
        splineTransform!(shared, patch, mt.tile)
    end
    for t in 1:nsteps
        shared .= 0.0
        for (j, mt) in enumerate(mtiles)
            tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
            fv && Scythe.fvw_load!(mt, fp.sh, rows[j])
            # `pre(t, j, mt)`: the state n the columns read (where the run's census reads it)
            pre === nothing || pre(t, j, mt)
            for c in 1:Springsteel.num_columns(mt.tile)
                Scythe.advance_column(mt, c, t)
            end
            fv && Scythe.fvw_publish!(mt, fp.sh, rows[j])
        end
        fv && Scythe.fvw_transport!(fp, model.ts)
        for (j, mt) in enumerate(mtiles)
            fv && Scythe.fvw_store!(mt, fp.sh, rows[j])
            Scythe.calcTendency(mt)
        end
        halos = [Scythe.extract_halo_values(mt.tile) for mt in mtiles]
        for mt in mtiles
            Scythe.write_tile_to_shared!(shared, mt.tile, mt.patch_b_iDim)
        end
        for i in 2:length(mtiles)
            Scythe.accumulate_at_map!(shared, mtiles[i].haloReceiveMap, halos[i-1])
        end
        Scythe.accumulate_at_map!(shared, masterHaloMap, halos[end])
        for mt in mtiles
            splineTransform!(shared, patch, mt.tile)
        end
        record === nothing || record(t, shared, fp)
    end
    out = createGrid(model.grid_params)
    out.spectral .= shared
    gridTransform!(out)
    fv && Scythe.fvw_patch_physical!(out.physical, fp)
    return out, fp, mtiles
end

# quadrature weights of the mish (i outer, k inner); on the axisymmetric set the radial weight
# carries the radius of the mish point (the model's ∫ r dr quadrature)
function fvm_weights(model, patch)
    isb = first(patch.ibasis.data); ksb = first(patch.kbasis.data)
    if model.equation_set == "moist_compressible_RRR"
        jsb = first(patch.jbasis.data)
        w1(b) = [Scythe.WT_GAUSS_W[mod1(i, 3)] * b.params.DX for i in 1:length(b.mishPoints)]
        wi = w1(isb); wj = w1(jsb); wk = w1(ksb)
        return vec([wk[k] * wj[j] * wi[i] for k in eachindex(wk), j in eachindex(wj), i in eachindex(wi)])
    end
    if model.equation_set == "moist_compressible_RLR"
        # the census quadrature of the cylinder: the radial weight ω_q Δ r_i times the ring's
        # Parseval weight 2π/N_i, in the RLR mish order (k fastest, the ring's points, then r)
        wk = [Scythe.WT_GAUSS_W[mod1(k, 3)] * ksb.params.DX for k in 1:length(ksb.mishPoints)]
        w = Float64[]
        for i in 1:length(isb.mishPoints)
            N = patch.jbasis.data[i, 1].params.yDim
            wr = Scythe.WT_GAUSS_W[mod1(i, 3)] * isb.params.DX * isb.mishPoints[i] * 2π / N
            for m in 1:N, k in eachindex(wk)
                push!(w, wr * wk[k])
            end
        end
        return w
    end
    cyl = model.equation_set == "moist_compressible_axisym"
    wi = [Scythe.WT_GAUSS_W[mod1(i, 3)] * isb.params.DX * (cyl ? isb.mishPoints[i] : 1.0)
          for i in 1:length(isb.mishPoints)]
    wk = if ksb isa Springsteel.CubicBSpline.Spline1D
        [Scythe.WT_GAUSS_W[mod1(k, 3)] * ksb.params.DX for k in 1:length(ksb.mishPoints)]
    else
        # a Chebyshev vertical (RZ): the trapezoid weights of its Gauss-Lobatto points (the
        # weak mixing conserves every LEVEL's radial integral, so any vertical weight measures it)
        zk = ksb.mishPoints; n = length(zk)
        [0.5 * ((k < n ? zk[k+1] - zk[k] : 0.0) + (k > 1 ? zk[k] - zk[k-1] : 0.0)) for k in 1:n]
    end
    return vec([wk[k] * wi[i] for k in eachindex(wk), i in eachindex(wi)])
end


# the FV moments that are water MASS (the vapor, cloud, rain and the three ice masses)
fvm_mass_moments(fp) = [m for m in 1:fp.nmom
                        if fp.names[m] in ("rho_v", "rho_c", "rho_r") || endswith(fp.names[m], "_q")]

# total FV water mass on the mish quadrature
fvm_total_water(fp, w) = sum(sum(w .* view(fp.sh.state, :, m)) for m in fvm_mass_moments(fp))
