# tools/si_flux_conservation_measure.jl -- the per-step quadrature budget of dry mass, total
# energy and total water across the dynamics step and across the refit.
#
# On the FV-model fixture's RiRk slice (test/fvw_model_fixtures.jl, spline water), with a cloud
# sheet (condensation on, precipitation off, so nothing leaves through the ground), measures per
# step the change of the quadrature integral sum_g W_g f_g (axisymmetric: sum_g W_g r_g f_g) of
#   rho_d = rho_dbar + rho_d',  E_t = E_tbar + E_t',  and the water total sum_k nu_k (density slots)
# across (a) the dynamics step (post-refit state n -> pre-refit var_np1) and (b) the refit.
# Each reported number is the largest |relative change| over the run (relative to the total).
#
#   julia --project=. tools/si_flux_conservation_measure.jl [nsteps]
using Scythe, Springsteel, SparseArrays, SharedArrays, Printf
const ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ROOT, "test", "fvw_model_fixtures.jl"))

function sfc_run(model, patch, nsteps)
    V = model.grid_params.vars
    W = fvm_weights(model, patch)
    kDim = model.grid_params.kDim
    tiles = calcTileSizes(patch, 1)
    shared = SharedArray{Float64}(size(patch.spectral)); shared .= patch.spectral
    firstMap = sparse([1], [1], [1.0], size(patch.spectral, 1), size(patch.spectral, 2))
    mt = createModelTile(patch, tiles[1], model, firstMap)
    splineTransform!(shared, patch, mt.tile)
    lev(g) = mod1(g, kDim)
    rdb = Scythe.ref_rho_d(mt.ref_state); etb = Scythe.ref_total_energy(mt.ref_state)
    Md = sum(W[g] * rdb[lev(g), 1] for g in eachindex(W))
    Me = sum(W[g] * etb[lev(g), 1] for g in eachindex(W))
    wslots = [V[n] for n in ("rho_v", "rho_c", "rho_r") if haskey(V, n)]
    nvb = Scythe.mc_nu_vbar(mt); rcb = Springsteel.ref_rho_c(mt.ref_state)
    wbar(g) = (haskey(V, "rho_v") ? nvb[lev(g)] : 0.0) + rcb[lev(g), 1]
    Mw = sum(W[g] * wbar(g) for g in eachindex(W))
    mass(f) = sum(W .* f)
    dyn = zeros(nsteps, 3); fit = zeros(nsteps, 3)
    pre = zeros(3)
    for t in 1:nsteps
        shared .= 0.0
        tileTransform!(shared, mt.tile, mt.tile.physical, mt.tile.spectral)
        ph = mt.tile.physical
        post = [mass(view(ph, :, V["rho_d"], 1)), mass(view(ph, :, V["E_t"], 1)),
                sum(mass(view(ph, :, s, 1)) for s in wslots)]
        t > 1 && (fit[t-1, :] .= (post .- pre) ./ (Md, Me, Mw))
        for c in 1:Springsteel.num_columns(mt.tile)
            Scythe.advance_column(mt, c, t)
        end
        vn = mt.var_np1
        pre .= [mass(view(vn, :, V["rho_d"])), mass(view(vn, :, V["E_t"])),
                sum(mass(view(vn, :, s)) for s in wslots)]
        dyn[t, :] .= (pre .- post) ./ (Md, Me, Mw)
        Scythe.calcTendency(mt)
        halo = Scythe.extract_halo_values(mt.tile)
        Scythe.write_tile_to_shared!(shared, mt.tile, mt.patch_b_iDim)
        Scythe.accumulate_at_map!(shared, mt.haloSendMap, halo)
        splineTransform!(shared, patch, mt.tile)
    end
    return dyn, fit
end

# the fixture's model with every vertical scalar BC natural (the production family; the water
# slaving refuses a mixed family) and w Dirichlet at the ground and lid
function sfc_model(tmp, tag; axisym, periodic, ts, extra)
    model, patch, pts, col = fvm_model(tmp, tag; fv = false, axisym, periodic, ts,
                                       condensation = true, precipitation = false, extra)
    gp0 = model.grid_params
    tb = Dict{String,Any}(v => Springsteel.NaturalBC() for v in keys(gp0.vars))
    tb["w"] = Springsteel.DirichletBC()
    gp = GridParameters(geometry = "RiRk", iMin = gp0.iMin, iMax = gp0.iMax,
        num_cells_i = gp0.num_cells_i, kMin = gp0.kMin, kMax = gp0.kMax,
        num_cells_k = gp0.num_cells_k, BCL = gp0.BCL, BCR = gp0.BCR, BCB = tb, BCT = tb,
        vars = gp0.vars)
    model = ModelParameters(ts = ts, integration_time = 10.0, output_interval = 10.0,
        equation_set = model.equation_set, ref_state_file = model.ref_state_file,
        grid_params = gp, physical_params = model.physical_params, options = model.options,
        output_dir = tmp, initial_conditions = "ics.csv")
    patch = createGrid(model.grid_params)
    return model, patch, Scythe.getGridpoints(patch), col
end

function sfc_case(tmp, tag; axisym = false, periodic = false, sd = true, slots = :none,
                  cloud_amp = 1.0e-3, nsteps = 20, ts = 0.5)
    extra = Dict{Symbol,Any}(:state_dependent_si => sd, :si_water_slots => slots)
    model, patch, pts, col = sfc_model(tmp, tag; axisym, periodic, ts, extra)
    fvm_seed!(patch, pts, model, col; axisym, periodic, amp = cloud_amp, ramp = 0.0)
    return sfc_run(model, patch, nsteps)
end

if abspath(PROGRAM_FILE) == @__FILE__
    nsteps = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 20
    tmp = mktempdir()
    @printf("%-58s %-9s %-9s | %-9s %-9s %-9s | %-9s\n", "case (max over steps of |dM/M| per step)",
            "rho_d dyn", "rho_d fit", "E_t dyn", "E_t fit", "water dyn", "")
    for (label, axisym, periodic, sd, slots, amp) in (
            ("XZ walls, reference SI, cloud", false, false, false, :none, 1.0e-3),
            ("XZ walls, sd SI, no cloud", false, false, true, :none, 0.0),
            ("XZ walls, sd SI, cloud 1e-4", false, false, true, :none, 1.0e-4),
            ("XZ walls, sd SI, cloud 1e-3", false, false, true, :none, 1.0e-3),
            ("XZ walls, sd SI, cloud 1e-3, water slots :mass", false, false, true, :mass, 1.0e-3),
            ("XZ periodic, sd SI, cloud 1e-3", false, true, true, :none, 1.0e-3),
            ("XZ periodic, sd SI, cloud 1e-3, water slots :mass", false, true, true, :mass, 1.0e-3),
            ("axisym (r-weighted), sd SI, cloud 1e-3, :mass", true, false, true, :mass, 1.0e-3))
        tag = replace(label, r"[^A-Za-z0-9]" => "")
        dyn, fit = sfc_case(tmp, tag; axisym, periodic, sd, slots, cloud_amp = amp, nsteps)
        m(x) = maximum(abs, x)
        @printf("%-58s %9.2e %9.2e | %9.2e %9.2e %9.2e | \n", label, m(dyn[:, 1]), m(fit[:, 1]),
                m(dyn[:, 2]), m(fit[:, 2]), m(dyn[:, end]))
    end
end
