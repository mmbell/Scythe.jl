# test/tile_halo_poison.jl -- included in Main of a worker by test_spectral_transport.jl: the halo of
# the tile-local water, what is not sent is not read.
#
# `xtf_inputs!`, `xtf_halo!` and `xtf_substep_end!` wrapped so that after each pull
# every halo value farther out than its width (`fvw_tile.hw`), or never sent, is overwritten with a
# wrong FINITE value (NaN is no test: a comparison swallows it). `Main.ST_POISON[]`: `:off` (the
# functions as they are), `:unsent`, or `:control` (every halo value of the moments wrong by
# up to 1 % of the largest: it must be seen). The wrapped functions call the shipped methods, by world age.
using Scythe

const ST_POISON = Ref(:off)
st_poison_count = 0
# (bindings the shipped methods read must exist in the world they are called in)
for v in (:fvw_tile, :fvw_shared)
    isdefined(Main, v) || Core.eval(Main, :($v = nothing))
end
let w0 = Base.get_world_counter()
    # local halo columns farther than `width` from the tile's own range
    far(m, width) = [(i - 1) * m.ny + j for i in eachindex(m.gidx)
                     if (first(m.own) - i > width || i - last(m.own) > width) for j in 1:m.ny]
    function wrong!(A, cols)
        s = maximum(abs, A); s == 0.0 && (s = 1.0e-4)
        for c in cols, k in axes(A, 1)
            r = s * mod(0.618 * (k + 7c), 1.0)
            A[k, c] = ST_POISON[] === :control ? A[k, c] + 0.01 * r : 3.0 * A[k, c] + 0.3 * r
        end
        Main.st_poison_count += length(cols)
    end
    width(v) = ST_POISON[] === :control ? 0 : v
    @eval Scythe function xtf_inputs!()
        Base.invoke_in_world($w0, xtf_inputs!)
        Main.ST_POISON[] === :off && return nothing
        tr = _xtf(); fp = tr.fp
        for (A, w) in ((fp.sh.post, tr.hw.post), (fp.sh.aux, tr.hw.aux), (fp.sh.cap, tr.hw.cap)), c in axes(A, 2)
            $wrong!(reshape(view(A, :, c), fp.kDim, :), $far(tr.m, A === fp.sh.post ? $width(w[c]) : w[c]))
        end
        return nothing
    end
    @eval Scythe function xtf_halo!(which::Symbol)
        Base.invoke_in_world($w0, xtf_halo!, which)
        Main.ST_POISON[] === :off && return nothing
        tr = _xtf()
        for (A, w) in zip(which === :U ? tr.fp.U : tr.fp.work.u1, tr.hw.stage)
            $wrong!(A, $far(tr.m, $width(w)))
        end
        return nothing
    end
    # after the last stage nothing is pulled: the whole halo of the new moments wrong
    @eval Scythe function xtf_substep_end!(j::Int, nsub::Int)
        Base.invoke_in_world($w0, xtf_substep_end!, j, nsub)
        (Main.ST_POISON[] === :off || j < nsub) && return nothing
        tr = _xtf()
        foreach(A -> $wrong!(A, $far(tr.m, 0)), tr.fp.U)
        return nothing
    end
end
