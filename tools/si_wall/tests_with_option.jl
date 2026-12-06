# Run existing test files with options[:si_constrained_galerkin] forced ON for every B-spline
# vertical (a script-level override of `Scythe._si_constrained`; src untouched). Counts how often
# the switch was consulted so a file that never reaches the vertical SI is visible.
#   julia --project=. tools/si_wall/tests_with_option.jl test/test_a.jl test/test_b.jl ...
using Test, Scythe
const SICG_HITS = Ref(0)
@eval Scythe function _si_constrained(model::ModelParameters)
    g = model.grid_params.geometry
    on = !(g in ("RZ", "RLZ", "Z"))          # Chebyshev verticals cannot take it
    on && (Main.SICG_HITS[] += 1)
    return on
end
for f in ARGS
    SICG_HITS[] = 0
    @testset "$(basename(f)) [si_constrained_galerkin forced on]" begin
        include(abspath(f))
    end
    println("# $(basename(f)): constrained switch consulted $(SICG_HITS[]) times")
end
