# Write a zero-buoyancy entraining-plume sounding as a `.ref` file (the format
# `reference_state.sounding` and `SCYTHE_O01_SOUNDING` read), so a case can pin it.
#
#   julia --project=. tools/write_plume_sounding.jl OUT.ref [field=value ...] [--z-top=40000]
#
# `field` is any `[reference_state.entraining_plume]` key (src/config.jl,
# `EntrainingPlumeSounding`), e.g.
#
#   julia --project=. tools/write_plume_sounding.jl plume_e0p1.ref entrainment_rate=0.1e-3
#
# Prints the surface state, LCL, tropopause and the undilute CAPE/CIN of the written profile.
using Scythe

function main(args)
    isempty(args) && error("usage: write_plume_sounding.jl OUT.ref [field=value ...] [--z-top=M]")
    out = args[1]
    kw = Dict{Symbol,Any}()
    ztop = 40.0e3
    for a in args[2:end]
        if startswith(a, "--z-top=")
            ztop = parse(Float64, split(a, "=")[2])
            continue
        end
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        s in fieldnames(Scythe.EntrainingPlumeSounding) ||
            error("unknown field $k; valid: $(join(fieldnames(Scythe.EntrainingPlumeSounding), ", "))")
        T = fieldtype(Scythe.EntrainingPlumeSounding, s)
        kw[s] = T === Symbol ? Symbol(v) : parse(T, v)
    end
    prm = Scythe.EntrainingPlumeSounding(; kw...)
    Scythe.write_plume_sounding(out, prm; z_top = ztop)
    s = Scythe.plume_sounding(prm; z_top = ztop)
    c = Scythe.parcel_cape(s.z, s.p, s.T, s.q_v)
    c5 = Scythe.parcel_cape(s.z, s.p, s.T, s.q_v; mixed_layer_depth = 500.0)
    println("wrote ", abspath(out))
    println("  ", prm)
    println("  surface p = ", round(s.p[1] / 100, digits = 2), " hPa, T = ", s.T[1],
            " K, q_v = ", round(1e3 * s.q_v[1], digits = 2), " g/kg; LCL = ",
            round(s.z_lcl, digits = 0), " m; tropopause = ", s.z_tropopause, " m")
    println("  CAPE/CIN surface parcel = ", round(c.cape), "/", round(c.cin, digits = 1),
            " J/kg; 500 m mixed-layer parcel = ", round(c5.cape), "/", round(c5.cin, digits = 1), " J/kg")
end

main(ARGS)
