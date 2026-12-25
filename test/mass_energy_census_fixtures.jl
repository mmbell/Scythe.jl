# test/mass_energy_census_fixtures.jl -- fixtures of test/test_mass_energy_census.jl (the
# dry-mass and total-energy census). Included, not a test file of its own. `mec_run(...;
# census = false)` touches no census function, so it runs on the code before the census (the
# bitwise goldens are recorded that way).

include("fvw_model_fixtures.jl")

# The fixture's seed plus a rain layer resting on the ground (as test_water_source_census.jl),
# so precipitation leaves through the ground from the first step.
function mec_seed!(patch, pts, model, col; geo, lowrain = 0.0)
    raw = fvm_seed!(patch, pts, model, col; rrr = geo === :rrr, rlr = geo === :rlr,
                    axisym = geo === :axisym)
    lowrain == 0.0 && return raw
    V = model.grid_params.vars
    kDim = model.grid_params.kDim
    patch.physical .= raw
    rr_i = Scythe.mc_slot(V, "rho_r")
    for g in 1:size(patch.physical, 1)
        z = pts[g, end]; k = mod1(g, kDim)
        T = col.Tk[k]
        rr = lowrain * exp(-(z / 600.0)^2)
        patch.physical[g, rr_i, 1] += rr
        patch.physical[g, V["E_t"], 1] += rr * (((Cpv * T) - L_v(T) + (gravity * z)) -
                                                first(Scythe.cec_constants(model.options)))
    end
    raw = copy(patch.physical)
    spectralTransform!(patch)
    gridTransform!(patch)
    return raw
end

const MEC_LOUIS_PP = Dict{Symbol,Float64}(:Cd => -1.0, :Ls => 0.0, :Ck => 1.0e-3, :U_min => 1.0,
                                          :l_inf => 80.0, :SST => 300.0)

# The arms: fixture keywords, the seed's rain at the ground, and the source row(s) the arm
# switches on, by name (`ECEN_SRC_NAMES`; the census row must be non-zero there and zero in the `off` arm).
function mec_arm(arm::Symbol)
    off = (; precipitation = false)
    arm === :off && return (; kw = off, lowrain = 0.0, rows = String[])
    arm === :sponge && return (; kw = (; off..., ppx = Dict{Symbol,Float64}(:alpha => 0.05,
                                                                      :z_damp => 6000.0)),
                               lowrain = 0.0, rows = ["sponge"])
    arm === :mynn_sfc && return (; kw = (; off..., mynn = true, sfc = true), lowrain = 0.0,
                                 rows = ["sfc_sensible", "sfc_moisture_energy"])
    arm === :louis_sfc && return (; kw = (; off..., extra = Dict{Symbol,Any}(:louis_bl => true,
                                                                     :surface_fluxes => true),
                                         ppx = copy(MEC_LOUIS_PP)), lowrain = 0.0,
                                  rows = ["sfc_sensible", "sfc_moisture_energy", "sfc_drag_work",
                                          "bl_other"])
    arm === :rain && return (; kw = (; precipitation = true), lowrain = 5.0e-4,
                             rows = ["precip_spline"])
    arm === :rain_fv && return (; kw = (; precipitation = true, fv = true,
                                        mode = :fv_condensate), lowrain = 5.0e-4,
                                rows = ["precip_fv"])
    arm === :vdiff && return (; kw = (; off..., ppx = Dict{Symbol,Float64}(:Kvdiff => 20.0,
                                                                     :Kvdiff_heat => 20.0)),
                              lowrain = 0.0, rows = ["vertical_diffusion"])
    error("unknown arm $(arm)")
end

mec_geokw(geo) = geo === :xz ? (;) : geo === :axisym ? (; axisym = true) :
                 geo === :rrr ? (; rrr = true) : geo === :rlr ? (; rlr = true) :
                 error("geo $(geo)")

# One run: the census every step. Returns the per-step reports (step n = the interval from
# state n to state n+1) and the final patch, its FV problem and the tiles.
# `extra`: options merged over the arm's.
function mec_run(tmp, tag, geo, arm; nsteps = 12, census = true, ntiles = 1, oldwater = false,
                 extra = Dict{Symbol,Any}())
    a = mec_arm(arm)
    kw = (; fv = false, mec_geokw(geo)..., a.kw...)
    isempty(extra) || (kw = (; kw..., extra = merge(get(kw, :extra, Dict{Symbol,Any}()), extra)))
    model, patch, pts, col = fvm_model(tmp, tag; kw...)
    raw = mec_seed!(patch, pts, model, col; geo, lowrain = a.lowrain)
    # `oldwater`: the per-tile water rows as `energy_census_trace` forms them (the tile mean
    # with `wxn` and `MC_W_SRC`), every step, beside the domain records (one tile only)
    OW = Tuple{Float64,Float64}[]
    pre = function (t, j, mt)
        census || return nothing
        if t == 1
            Scythe._ecen_baseline!(mt)
        else
            Scythe.census_record!(mt, (t - 1) * model.ts, 1)
        end
        if oldwater
            eb = mt.ebudget; st = mt.mc_water_stats; kD = eb.kDim
            wi = 0.0
            for c in eachindex(eb.wxn)
                wi += eb.wxn[c] * Scythe._eb_water_column(eb, mt.tile.physical, (c - 1) * kD, 1)[1]
            end
            push!(OW, (wi, sum(view(st, Scythe.MC_W_SRC, :))))
            fill!(view(st, Scythe.MC_W_SRC, :), 0.0)
        end
    end
    out, fp, mtiles = fvm_run(model, patch, ntiles, nsteps; raw = kw.fv ? raw : nothing, pre)
    R = Any[]
    if census
        recs = [Scythe.census_take!(mt) for mt in mtiles]
        st = Scythe.CensusDomain()
        for k in 1:size(recs[1], 2)
            r = Scythe.census_domain_step!(st, Scythe.census_combine([Vector(q[:, k]) for q in recs]);
                                           ntiles)
            k > 1 && push!(R, r)          # the first record is the baseline
        end
    end
    return (; R, out, fp, mtiles, model, rows = a.rows, OW)
end


# the (spectral, physical) checksums of the run's final patch
mec_checksums(o) = (VTF.vt_checksum(o.out.spectral), VTF.vt_checksum(o.out.physical))

const MEC_GEOS = (:xz, :rrr, :axisym, :rlr)
const MEC_ARMS = (:off, :sponge, :mynn_sfc, :louis_sfc, :rain, :rain_fv, :vdiff)
