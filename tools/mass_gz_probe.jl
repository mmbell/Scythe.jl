# tools/mass_gz_probe.jl -- what is the FV closure's "Gz vs rho_d w" mismatch?
#
# The census line's "closure Gz vs rho_d w (rel L2, max)" compares the closure's vertical dry-air
# mass flux (diagnosed from the dry density's increment between successive PRE-refit states, so
# it includes the refit's pointwise change of rho_d) with the dynamics' own rho_d w (time mean of
# n and n+1, at the faces). Here, on the axisymmetric FV fixture, for overturning amplitudes from
# TC-spin-up-weak (|w| ~ 0.015 m/s) to strong, the mismatch is measured every step
#   (a) as the model runs it (the refit included in the increment), and
#   (b) with the closure fed the dynamics' increment alone (from the post-refit state n),
# for the radially weighted fit and, by redefining `radial_fit_weight`, the old unweighted one.
#
#   julia --project=. tools/mass_gz_probe.jl
using Scythe, Springsteel, SparseArrays, SharedArrays, Printf
const ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ROOT, "test", "fvw_model_fixtures.jl"))

function probe(tmp, tag; wamp, refit_in_closure, nsteps = 40, uamp = 1.5 * wamp)
    model, patch, pts, col = fvm_model(tmp, tag; mode = :fv_condensate, axisym = true,
                                       condensation = false, precipitation = false)
    raw = fvm_seed!(patch, pts, model, col; axisym = true, wamp, uamp, xr = 2000.0)
    gz = Float64[]
    rec = function (t, shared, fp)
        push!(gz, fp.gz_rel_max); fp.gz_rel_max = 0.0
        fp.steps = 0                                  # sample the mismatch every step
        refit_in_closure || (fp.started = false)      # next closure from the post-refit state
    end
    out, fp, _ = fvm_run(model, patch, 1, nsteps; raw = raw, record = rec)
    return (; gz_max = maximum(gz), gz_med = sort(gz)[cld(length(gz), 2)], eps = fp.eps_max,
            w = model.grid_params.i_weight, gz_first = gz[1:3], gz_late = maximum(gz[4:end]))
end

tmp = mktempdir()
if get(ARGS, 1, "") == "uw"
    # the TC at 1 h: |u| ~ 1 m/s, |w| ~ 0.015 m/s; the u/w ratio swept at fixed w
    for uamp in (0.0225, 0.3, 1.0, 3.0), ric in (true, false)
        r = probe(tmp, "gzuw_$(uamp)_$(ric)"; wamp = 0.015, uamp, refit_in_closure = ric)
        @printf("w 0.015 m/s, u %5.3f m/s (u/w %5.1f)  closure increment %-22s  Gz vs rho_d w: max %.3e median %.3e (steps 1-3 %s, max after %.3e)  max|eps| %.2e /s\n",
                uamp, uamp / 0.015, ric ? "pre->pre (as run)" : "post->pre (dynamics)", r.gz_max, r.gz_med,
                string(round.(r.gz_first, sigdigits = 3)), r.gz_late, r.eps)
    end
    exit()
end
for weighted in (true, false)
    if !weighted
        @eval Scythe radial_fit_weight(es::AbstractString) = :none
    end
    for wamp in (0.015, 0.1, 2.0), ric in (true, false)
        r = probe(tmp, "gz_$(weighted)_$(wamp)_$(ric)"; wamp, refit_in_closure = ric)
        @printf("fit %-7s  w amplitude %6.3f m/s  closure increment %-22s  Gz vs rho_d w: max %.3e median %.3e   max|eps| %.2e /s\n",
                string(r.w), wamp, ric ? "pre->pre (as run)" : "post->pre (dynamics)", r.gz_max, r.gz_med, r.eps)
    end
end
