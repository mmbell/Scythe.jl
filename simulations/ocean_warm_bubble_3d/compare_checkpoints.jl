#!/usr/bin/env julia
# Bitwise comparison of the checkpoints of two run trees of the same short config, e.g. the
# 2-node (remote transport) against the 1-node (shared transport) check in scythe_owb3d.sbatch.
#
#   julia --project=<env> compare_checkpoints.jl <run root A> <run root B>
#
# Every seg_*/<t>.jld2 of the two trees is compared, with its FV water file (<t>_fvw.jld2) and
# its restart state (<t>_state.jld2 and the per-tile <t>_state_tile<n>.jld2). Entries are
# compared bit for bit; grid parameters and format versions are not. The DG census counters in
# the restart state (`CENSUS` below; they only feed a log line) are printed when they differ but
# not counted: after a restart the shared transport carries them on and the remote transport,
# whose tiles hold them, counts from the restart. Exit status 0: all equal;
# 1: something differs or is missing. It reads whole checkpoints into memory, so it is for the
# reduced boxes, not for the full 300 km box.

using Scythe
const J = Scythe.JLD2

flatten!(out, key, v) = out[key] = v
flatten!(out, key, v::AbstractDict) = foreach(p -> flatten!(out, "$key/$(first(p))", last(p)), collect(v))
function flatten!(out, key, v::AbstractVector{<:AbstractDict})
    for (i, x) in enumerate(v)
        flatten!(out, "$key[$i]", x)
    end
end

# Cumulative diagnostic counters of the restart state: reported, not part of the verdict.
const CENSUS = ("/master/fvw.work.dg_cells", "/master/fvw.work.dg_fallback")

samebits(a::AbstractArray{Float64}, b::AbstractArray{Float64}) =
    size(a) == size(b) && reinterpret(UInt64, vec(Array(a))) == reinterpret(UInt64, vec(Array(b)))
samebits(a, b) = isequal(a, b)

"Checkpoint labels of a run tree: every `seg_*/<t>.jld2`, relative to the root."
function checkpoints(root)
    out = String[]
    for seg in sort(filter(d -> startswith(d, "seg_") && isdir(joinpath(root, d)), readdir(root)))
        for f in sort(readdir(joinpath(root, seg)))
            occursin(r"^[0-9.]+\.jld2$", f) && push!(out, joinpath(seg, f))
        end
    end
    return out
end

"Compare one kind of file of one checkpoint; returns the number of differences."
function compare(name, load, path_a, path_b)
    a = Dict{String,Any}()
    b = Dict{String,Any}()
    flatten!(a, "", load(path_a))
    flatten!(b, "", load(path_b))
    for d in (a, b), k in ("/params", "/version")
        delete!(d, k)
    end
    common = intersect(keys(a), keys(b))
    unequal = sort([k for k in common if !samebits(a[k], b[k])])
    census = filter(in(CENSUS), unequal)
    differ = filter(!in(CENSUS), unequal)
    only_a = sort(collect(setdiff(keys(a), common)))
    only_b = sort(collect(setdiff(keys(b), common)))
    println("  $name: $(length(common) - length(unequal))/$(length(common)) common entries bitwise; ",
            "only A $(length(only_a)), only B $(length(only_b))")
    ntiles = count(k -> startswith(k, "/tiles["), common)
    ntiles > 0 && println("     of them from the per-tile files: $ntiles")
    for k in census
        println("     differs (census counter, not counted): $k")
    end
    for k in first(differ, 15)
        println("     differs: $k")
    end
    for (tag, list) in (("only A", only_a), ("only B", only_b)), k in first(list, 5)
        println("     $tag: $k")
    end
    return length(differ) + length(only_a) + length(only_b)
end

function main(root_a, root_b)
    cps_a, cps_b = checkpoints(root_a), checkpoints(root_b)
    isempty(cps_a) && (println("no checkpoint under $root_a"); return 1)
    bad = 0
    for cp in sort(collect(union(cps_a, cps_b)))
        println(cp)
        if !(cp in cps_a && cp in cps_b)
            println("  MISSING in $(cp in cps_a ? root_b : root_a)")
            bad += 1
            continue
        end
        for (name, file, load) in (("grid", identity, J.load),
                                   ("fvw", Scythe.fvw_sidecar_path, J.load),
                                   ("state", Scythe.restart_state_path, Scythe.restart_state_load))
            pa, pb = file(joinpath(root_a, cp)), file(joinpath(root_b, cp))
            if isfile(pa) && isfile(pb)
                bad += compare(name, load, pa, pb)
            elseif isfile(pa) || isfile(pb)
                println("  $name: MISSING in $(isfile(pa) ? root_b : root_a)")
                bad += 1
            else
                println("  $name: in neither tree")
                name == "state" && (bad += 1)
            end
        end
    end
    println(bad == 0 ? "BITWISE: $(length(cps_a)) checkpoint(s) equal" : "DIFFERENT: $bad difference(s)")
    return bad == 0 ? 0 : 1
end

length(ARGS) == 2 || error("usage: julia --project=<env> compare_checkpoints.jl <run root A> <run root B>")
exit(main(ARGS...))
