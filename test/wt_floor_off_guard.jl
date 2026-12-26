# test/wt_floor_off_guard.jl -- the model-level bitwise guard of the FV/DG water transport with
# the trace floor OFF (`options[:wt_trace_floor] = false`). Included by test/test_wt_trace_floor.jl.
# `wt_floor_off_guard(tmp; extra)` steps five small coupled configurations (x-z and axisymmetric,
# FV and DG-P2, warm and ice, condensate-only and all-water) through `fvm_run` and returns an
# FNV-1a checksum of the bits of the carried FV state, the materialized patch and the census
# scalars. The expected value was recorded at development f86a5ef, before the floor existed, so
# with the floor off any change of the arithmetic, by one ulp anywhere, fails the guard.
# Needs fvw_model_fixtures.jl.

function _wfg_fnv(h::UInt64, A)
    for x in A
        b = reinterpret(UInt64, Float64(x))
        for s in 0:8:56
            h = (h ⊻ ((b >> s) & 0xff)) * 0x00000100000001b3
        end
    end
    return h
end

const WFG_CASES = (
    (tag = "xz_fvc_ice", mode = :fv_condensate, ice = true,  axisym = false, ts = 0.25),
    (tag = "xz_dgc_ice", mode = :dg_condensate, ice = true,  axisym = false, ts = 0.25),
    (tag = "rz_fvc_ice", mode = :fv_condensate, ice = true,  axisym = true,  ts = 0.25),
    (tag = "rz_dgc_wrm", mode = :dg_condensate, ice = false, axisym = true,  ts = 0.5),
    (tag = "xz_fv_wrm",  mode = :fv,            ice = false, axisym = false, ts = 0.5),
)

function wt_floor_off_guard(tmp; extra = Dict{Symbol,Any}(), nsteps = 12)
    h = UInt64(0xcbf29ce484222325)
    for c in WFG_CASES
        model, patch, pts, col = fvm_model(tmp, "wfg_" * c.tag; mode = c.mode, ice = c.ice,
                                           ts = c.ts, axisym = c.axisym,
                                           # the guard's E_t slot is the total energy, and p and Q_ss are without
                                           # the heat of the fallout (both off are the arithmetic before them,
                                           # bit for bit)
                                           extra = merge(Dict{Symbol,Any}(:condensate_energy_carry => false,
                                                                          :fallout_heating => false), extra))
        raw = fvm_seed!(patch, pts, model, col; axisym = c.axisym,
                        xr = c.axisym ? 2000.0 : 9000.0)
        out, fp, _ = fvm_run(model, patch, 1, nsteps; raw = raw)
        h = _wfg_fnv(h, fp.sh.state)
        h = _wfg_fnv(h, out.physical)
        h = _wfg_fnv(h, (fp.sfc_mass, fp.water, fp.eps_max, fp.courant_max))
    end
    return h
end
