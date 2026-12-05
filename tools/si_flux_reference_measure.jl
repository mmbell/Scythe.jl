# tools/si_flux_reference_measure.jl -- the quadrature defect of the REFERENCE-coefficient
# vertical SI's slaved fluxes, per step, on the reference states the shipped cases and the O01
# benchmark actually build.
#
# The reference path slaves q = rho_d, E_t (and under si_water_slots the referenced water slots)
# to phi = rho_tbar w by dq' = -dtau d/dz(c_q phi), c_q a z-only reference coefficient
# (rho_dbar/rho_tbar, (E_tbar + pbar)/rho_tbar, s_k (1 - c_d)). Its column integral is the
# boundary value [c_q phi] = 0; the mish quadrature sum_k W_k d/dz(c_q phi) is not, unless
# d/dz(c_q phi) is a cell-wise polynomial of degree <= 5. This builds the run's ModelTile (its
# reference, the derived rho_tbar^w, its scratch w column), fits phi = rho_tbar w for a test w,
# and reports per leg
#
#     defect_q = 1.25 ts |sum_k W_k (c_q phi_z + c_q,z phi)| / sum_k W_k qbar_k
#
# (the relative change of the column total in one AI2* step, per m/s of w), for the pointwise
# coefficients (what the code applied before the flux-form fix) and for the coefficients the
# solve now applies (`si_ref_coef`, when the tile has them).
#
#   julia --project=. tools/si_flux_reference_measure.jl
using Scythe, Springsteel, SparseArrays, Printf
const ROOT = normpath(joinpath(@__DIR__, ".."))

# A ModelTile of `model` with its reference written by the config's own builder.
function ref_tile(cfg, model)
    m = model isa Scythe.NestedModelParameters ? first(first(Scythe.build_nest(model))) : model
    patch = createGrid(m.grid_params)
    Scythe.build_reference_state(cfg, patch, m.grid_params; path = m.ref_state_file)
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    return Scythe.createModelTile(patch, calcTileSizes(patch, 1)[1], m, firstMap), m
end

# Pointwise reference coefficients (value, z) of every slaved leg: the expressions of
# semiimplicit_adjustment_p / _siw_coef on the reference path.
function pointwise_legs(mt)
    rs = mt.ref_state
    rdb = Scythe.ref_rho_d(rs); rtb = Scythe.mc_rho_tbar_ref(mt)
    etb = Scythe.ref_total_energy(rs); pb = Scythe.ref_pressure(rs)
    kDim = size(rdb, 1)
    legs = Dict{String,Tuple{Vector{Float64},Vector{Float64},Vector{Float64}}}()
    cd = zeros(kDim); cdz = zeros(kDim); ce = zeros(kDim); cez = zeros(kDim)
    for i in 1:kDim
        cd[i], cdz[i] = Scythe._siw_quot(rdb[i, 1], rdb[i, 2], rtb[i, 1], rtb[i, 2])
        ce[i], cez[i] = Scythe._siw_quot(etb[i, 1] + pb[i, 1], etb[i, 2] + pb[i, 2],
                                         rtb[i, 1], rtb[i, 2])
    end
    legs["rho_d"] = (cd, cdz, rdb[:, 1])
    legs["E_t"] = (ce, cez, etb[:, 1])
    ws = Scythe.si_water_set(mt.model.options, mt.model.physical_params, mt.mc_slots)
    if ws.on
        nvb = Scythe.mc_nu_vbar(mt); nvbz = Scythe.mc_nu_vbar_z(mt)
        rc = Springsteel.ref_rho_c(rs); rcb = view(rc, :, 1); rcbz = view(rc, :, 2)
        for j in 1:16
            Scythe._siw_active(ws, j, false) || continue
            c = zeros(kDim); cz = zeros(kDim); qb = zeros(kDim)
            for i in 1:kDim
                Wb, Wbz = Scythe._siw_Wbar(i, ws, nvb, nvbz, rcb, rcbz)
                c[i], cz[i] = Scythe._siw_coef(false, nothing, 0, 0, i, j, ws, 0.0, 0.0,
                                               cd[i], cdz[i], Wb, Wbz, nvb, nvbz, rcb, rcbz)
                qb[i] = first(Scythe._siw_nubar(ws.ref[j], i, ws.ctrans, ws.cmu, nvb, nvbz,
                                                 rcb, rcbz))
            end
            legs["water member $j"] = (c, cz, qb)
        end
    end
    return legs
end

# The coefficients the solve applies now (`Scythe.si_ref_coef_legs`, if the build has it).
fitted_legs(mt) = isdefined(Scythe, :si_ref_coef_legs) ? Scythe.si_ref_coef_legs(mt) : nothing

function column_defects(mt, m, wfun)
    V = m.grid_params.vars
    ksb = mt.tile.kbasis.data[1]
    z = ksb.mishPoints
    Wk = [Scythe.WT_GAUSS_W[mod1(k, 3)] * ksb.params.DX for k in eachindex(z)]
    rtb = Scythe.mc_rho_tbar_ref(mt)
    col = Scythe.scratch_column(mt, V["w"])
    col.uMish .= rtb[:, 1] .* wfun.(z)
    Scythe.Btransform!(col); Scythe.Atransform!(col)
    phi = copy(Scythe.Itransform!(col)); phi_z = zeros(length(z)); Scythe.Ixtransform(col, phi_z)
    dtau = 1.25 * m.ts
    out = Dict{String,Tuple{Float64,Float64}}()
    pw = pointwise_legs(mt); ft = fitted_legs(mt)
    for (name, (c, cz, qb)) in pw
        tot = sum(Wk .* qb)
        tot == 0.0 && continue
        d0 = dtau * abs(sum(Wk .* ((c .* phi_z) .+ (cz .* phi)))) / abs(tot)
        d1 = NaN
        if ft !== nothing && haskey(ft, name)
            cf, cfz = ft[name]
            d1 = dtau * abs(sum(Wk .* ((cf .* phi_z) .+ (cfz .* phi)))) / abs(tot)
        end
        out[name] = (d0, d1)
    end
    rc = Springsteel.ref_rho_c(mt.ref_state)
    return out, maximum(abs, view(rc, :, 1))
end

function case_cfg(path, outdir, set)
    return Scythe.load_config(path; set = vcat(["output.dir=$(outdir)"], set))
end

if abspath(PROGRAM_FILE) == @__FILE__
    tmp = mktempdir()
    H = 25.0e3
    wtests = (("w = sin(pi z/H)", z -> sin(pi * z / H)),
              ("w = gauss(3 km, 1 km)", z -> exp(-((z - 3000.0) / 1000.0)^2)))
    # O01 quick: XZ, 250 m vertical cells to 25 km, reference path (library default
    # state_dependent_si = false), si_water_slots :none, hydrostatic/consistent_qss off (the
    # benchmark reads them from SCYTHE_REFSTATE, unset), vapor bhyp (its default).
    o01set = ["grid.num_cells_k=100", "reference_state.hydrostatic=false",
              "reference_state.consistent_qss=false", "numerics.state_dependent_si=false",
              "numerics.si_water_slots=none"]
    cases = (
        ("ocean_2D_rce (shipped)", "ocean_2D_rce", String[]),
        ("ocean_warm_bubble (shipped)", "ocean_warm_bubble", String[]),
        ("tc_axisym (shipped, nest 1)", "tc_axisym", String[]),
        ("O01 quick reference (RCE cfg, O01 vertical/ref flags)", "ocean_2D_rce", o01set),
        ("RCE reference, forced onto the reference path, :mass", "ocean_2D_rce",
         ["numerics.state_dependent_si=false"]),
    )
    for (label, dir, set) in cases
        cfgpath = joinpath(ROOT, "simulations", dir, "scythe_config.toml")
        tag = replace(label, r"[^A-Za-z0-9]" => "")
        cfg = case_cfg(cfgpath, joinpath(tmp, tag), set)
        model = Scythe.build_model(cfg)
        mt, m = ref_tile(cfg, model)
        o = m.options
        println("\n== $label")
        @printf("   SI path: state_dependent_si=%s exact_si=%s horizontal_semiimplicit=%s si_water_slots=%s; kDim=%d ts=%.3f; max rho_cbar=%.3e\n",
                get(o, :state_dependent_si, false), get(o, :exact_si, false),
                get(o, :horizontal_semiimplicit, false), get(o, :si_water_slots, :none),
                m.grid_params.kDim, m.ts,
                maximum(abs, view(Springsteel.ref_rho_c(mt.ref_state), :, 1)))
        for (wl, wf) in wtests
            d, _ = column_defects(mt, m, wf)
            for name in sort(collect(keys(d)))
                @printf("   %-24s %-16s pointwise %9.2e   fitted %9.2e  (per step, per m/s)\n",
                        wl, name, d[name][1], d[name][2])
            end
        end
    end
end
