# OFFLINE PROBE ONLY (not src): the REJECTED pointwise w-leg AI2* history of the vertical SI, restored so its
# Courant ceiling can be re-measured with and without the constrained-Galerkin solve. The production
# history stores the applied increment (w^{n+1} - w*)/dtau; this variant stages the reference-linear
# operator on the state at time n, -dz p'^n / rho_t_bar, pointwise from the carried p' spline
# (project_si_operator_consistent: "ceiling stays ~2-3" with the row-replacement solve).
# semiimplicit_adjustment_p is re-evaluated from its source with the history store replaced.
const WP_ZDERIV = 4            # the physical array's d/dz slot on RiRk
let srcf = joinpath(pkgdir(Scythe), "src", "moist_compressible.jl")
    txt = read(srcf, String)
    old = "    view(mtile.impdot_n,colstart:colend,w_index) .=\n        (view(mtile.var_np1,colstart:colend,w_index) .- w_nstar) ./ ts_term\n"
    new = "    view(mtile.impdot_n,colstart:colend,w_index) .=\n        .-view(mtile.tile.physical,colstart:colend,p_index,Main.WP_ZDERIV) ./ rho_tbar\n"
    occursin(old, txt) || error("wpoint_history: store block not found")
    txt = replace(txt, old => new)
    n = 0
    for ex in Meta.parseall(txt).args
        ex isa Expr || continue
        e = ex.head === :macrocall ? ex.args[end] : ex
        e isa Expr && e.head === :function || continue
        occursin("semiimplicit_adjustment_p(", string(e.args[1])) || continue
        Core.eval(Scythe, e); n += 1
    end
    println("# wpoint: re-evaluated semiimplicit_adjustment_p ($n method(s)) with the pointwise w history")
end
