# test_nest_water_mixing_rlr.jl -- horizontal water mixing of the FV/DG condensate across the junctions of
# a nested RLR run (src/water_transport_rlr_nest_mix.jl and _mix_model.jl, through src/nesting.jl). The
# kernel is test_water_transport_rlr_nest_mix.jl's, the slice and the axisymmetric cylinder
# test_nest_water_mixing.jl's.
#
# (1) the configuration: `auto` keeps DG on nested RLR with water mixing;
# (2) the model side without workers: a uniform state stays uniform while K varies, water and the energy
#     it carries close with what is in transit, no negative; pairs, chains, capped rings, sub-cycled;
# (3) the nested driver: every content (water, energy) a side booked out was delivered to the other but for
#     the child's last window, each patch's transport budget closes, no transport-made negative, tiled patches,
#     remote == shared, restart, three patches, capped rings;
# (4) mixing off: nothing of the exchange exists.

using Test
using Scythe
using Springsteel
using Distributed

isdefined(@__MODULE__, :nps_run) || include("nest_post_solve_helpers.jl")
isdefined(@__MODULE__, :rcn_run) || include("rlr_nest_driver_helpers.jl")

const NWR_CONST = ["physics.horizontal_mixing.scheme=constant", "physics.horizontal_mixing.K=2000.0",
                   "physics.horizontal_mixing.water=true"]
const NWR_SMAG = ["physics.horizontal_mixing.scheme=smagorinsky", "physics.horizontal_mixing.water=true"]
const NWR_RLR = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "examples", "rlr.toml")

@testset "RLR nest water mixing (1): configuration" begin
    tmp = mktempdir()
    for hm in (NWR_CONST, NWR_SMAG), c in (rcn_cfg(tmp, "chain"; wt = "auto", extra = hm),
                                          load_config(NPS_TC, NWR_RLR; set = vcat(["output.dir=$(tmp)"], hm)))
        r = Scythe.resolve_water_transport(c)
        @test r.water_transport === :dg_condensate && !r.fallback
        @test build_model(c) isa Scythe.NestedModelParameters
    end
    for K in (-1.0, 500.0)
        @test isempty(Scythe.nest_fvw_refusals("moist_compressible_RLR", "RLR", RCN_OPTS, Dict(:Khdiff_water => K)))
        @test !isempty(Scythe.nest_fvw_refusals("moist_compressible_RRR", "RRR", RCN_OPTS, Dict(:Khdiff_water => K)))
    end
end

# K and specific energies varying from point to point on every patch
function nwr_captures!(fps, grids; K = 3.0e4)
    for (fp, g) in zip(fps, grids)
        pts = getGridpoints(g)
        for r in axes(pts, 1)
            x, l = pts[r, NPS_R], pts[r, NPS_L]; k = mod1(r, fp.kDim)
            fp.sh.cap[r, fp.khcol] = K * (1 + 0.9 * sin(x / 6.0e3 + 3l + k))
            for ce in unique(fp.dcol)
                ce == 0 || (fp.sh.cap[r, ce] = -2.5e6 * (1 + 0.3 * sin(x / 4.0e3 + 2l + 2k)))
            end
        end
    end
end

@testset "RLR nest water mixing (2): model side, $(layout)" for layout in ("pair 2:1", "chain", "chain capped", "both sides")
    @testset "a uniform state stays uniform, n_sub $(nsub)" for nsub in (1, 2)
        fps, topo, grids = rcn_patches(layout; extra = NWR_CONST)
        rcn_fields!(fps, grids, (r, l, z) -> 1.0e-3); nwr_captures!(fps, grids)
        rcn_schedule!(fps, topo, 1, 4.0, nsub)
        rcn_fields!(fps, grids, (r, l, z) -> 1.0e-3)
        q0 = [1.0e-3 * (x ? 1.0 : 1.0e7) for x in first(fps).nest.ismass]
        foreach(fp -> (fp.nest.res_max = 0.0), fps)
        w = rcn_schedule!(fps, topo, 4, 4.0, nsub; q0)
        d = maximum(maximum(abs, view(fp.sh.state, :, m) ./ view(fp.sh.aux, :, Scythe.FVW_RD0) ./ q0[m] .- 1)
                    for fp in fps for m in 1:fp.nmom)
        println("  RLR mixing model side $(layout), n_sub $(nsub): max |q/q0 - 1| $(d), water with transit $(w)")
        @test d < 1e-11 && w < 1e-12
        @test all(fp -> fp.trans_new_neg == 0 && fp.nest.res_max < 1e-13, fps)
    end
    @testset "a cloud across the junctions: water and energy with the transit, positivity" begin
        fps, topo, grids = rcn_patches(layout; extra = NWR_CONST)
        rcn_fields!(fps, grids, (r, l, z) -> 1.0e-3 * max(cos(l + r / 3.0e4), 0.0)^2 * max(1 - z / 9.0e3, 0.0))
        nwr_captures!(fps, grids)
        E = Ref(0.0); G = Ref(0.0)
        out(fp, f) = Scythe._fvw_nest_total(fp, f.(view(fp.sh.out, :, 1)))
        w = rcn_schedule!(fps, topo, 10, 4.0, 2; each = (fp, h) -> (E[] += out(fp, identity); G[] += out(fp, abs)))
        # what the last windows left in transit: each child's booked energy
        tr = sum(Scythe._fvw_nest_econtent(fp, l.mix.x.eout) for fp in fps for l in fp.nest.links if l.role === :child)
        println("  RLR mixing model side $(layout): water with transit $(w), energy sum/gross $((E[] + tr) / G[]) (in transit " *
                "$(tr / G[])), max |res| $(maximum(fp.nest.res_max for fp in fps)), applications $(maximum(fp.hd.nsub[] for fp in fps))")
        @test w < 1e-12
        @test G[] > 0.0 && tr != 0.0 && abs(E[] + tr) < 1e-12 * G[]
        @test all(fp -> fp.trans_new_neg == 0 && minimum(fp.sh.state) >= 0.0 && fp.nest.res_max < 1e-13, fps)
        @test all(l -> l.mix.sent > 0.0, l for fp in fps for l in fp.nest.links)
    end
end

# the mixing books of a patch's last FV census line, one entry per junction
function nwr_books(dir)
    line = ""
    for l in eachline(joinpath(dir, "scythe_out.log"))
        occursin("Scythe: FV water:", l) && (line = l)
    end
    f(m, k) = parse(Float64, m[k])
    return [(role = Symbol(m[:r]), side = Symbol(m[:s]), sent = f(m, :a), delivered = f(m, :b), latest = f(m, :c),
             esent = f(m, :ea), edelivered = f(m, :eb), elatest = f(m, :ec))
            for m in eachmatch(r"mixing (?<r>parent|child) side (?<s>left|right): water sent (?<a>\S+), delivered (?<b>\S+), latest (?<c>\S+) \S+, energy sent (?<ea>\S+), delivered (?<eb>\S+), latest (?<ec>\S+) \S+", line)]
end
nwr_link(dir, role) = only(filter(l -> l.role === role, nwr_books(dir)))

# every junction of a chain (patch i the child of i+1); the register's own books and budgets too
function nwr_check_books(dirs)
    rcn_check_books(dirs)
    for i in 1:(length(dirs)-1)
        c = nwr_link(dirs[i], :child); p = nwr_link(dirs[i+1], :parent)
        println("  mixing junction $(i): P->C $(p.sent) = $(c.delivered); C->P $(c.sent) = $(p.delivered) + $(c.latest); " *
                "energy P->C $(p.esent) = $(c.edelivered); C->P $(c.esent) = $(p.edelivered) + $(c.elatest)")
        sc = max(c.sent, p.sent); se = max(abs(c.esent), abs(p.esent))
        @test c.sent > 0.0 && p.sent > 0.0 && c.esent != 0.0 && p.esent != 0.0
        @test abs(p.sent - c.delivered) <= 1e-12 * sc
        @test abs(c.sent - (p.delivered + c.latest)) <= 1e-12 * sc
        @test abs(p.esent - c.edelivered) <= 1e-12 * se
        @test abs(c.esent - (p.edelivered + c.elatest)) <= 1e-12 * se
    end
end

@testset "RLR nest water mixing (3): the nested driver" begin
    added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        tmp = mktempdir(); water = ("rho_c", "rho_r")
        nonneg(r) = all(minimum(view(x, :, r.vars[v], 1)) >= 0.0 for x in r.physical, v in water)
        one = rcn_run(joinpath(tmp, "w11"), "pair 2:1"; wpp = [1, 1], extra = NWR_CONST)
        @testset "one worker per patch" begin
            nwr_check_books(one.dirs(1))
            @test all(x -> all(isfinite, x), one.physical) && nonneg(one)
            r = Scythe.read_census(one.dirs(1))
            @test all(isfinite, r.rho_w_budget) && all(isfinite, r.E_budget)
        end
        @testset "tiled $(wpp)" for wpp in ([2, 1], [1, 2])
            sh = rcn_run(joinpath(tmp, "sh$(wpp[1])$(wpp[2])"), "pair 2:1"; wpp, extra = NWR_CONST)
            rm_ = rcn_run(joinpath(tmp, "rm$(wpp[1])$(wpp[2])"), "pair 2:1"; wpp, transport = :remote, extra = NWR_CONST)
            nwr_check_books(sh.dirs(1))
            @test all(rm_.spectral[i] == sh.spectral[i] && rm_.physical[i] == sh.physical[i] for i in 1:2)
            for v in sort(collect(keys(one.vars)))
                s = one.vars[v]
                sc = max(maximum(maximum(abs, view(x, :, s, 1)) for x in one.physical), 1e-30)
                @test maximum(maximum(abs, view(sh.physical[i], :, s, 1) .- view(one.physical[i], :, s, 1)) for i in 1:2) <= 1e-9 * sc
            end
        end
        @testset "Smagorinsky K, the child sub-cycled" begin
            r = rcn_run(joinpath(tmp, "smag"), "pair 2:1"; wpp = [1, 1], extra = vcat(NWR_SMAG, ["timestep.ts_per_patch=[0.25,0.5]"]))
            nwr_check_books(r.dirs(1))
            @test nonneg(r)
        end
        @testset "restart carries the delivery in transit" begin
            a = rcn_run(joinpath(tmp, "seg"), "pair 2:1"; wpp = [1, 1], T = 10.0, seg = 5.0, extra = NWR_CONST)
            d1 = a.dirs(1); d2 = a.dirs(2)
            s = Scythe.JLD2.load(Scythe.fvw_sidecar_path(checkpoint_path(d1[1], 5.0)))
            @test size(only(s["nest_mix_mout"])) == size(only(s["nest_mout"]))
            @test sum(only(s["nest_mix_mout"])) > 0.0 && any(!=(0.0), only(s["nest_mix_eout"]))
            @test all(==(2000.0), only(s["nest_mix_K"])) && maximum(only(s["nest_mix_ow"])) > 0.0
            c1 = nwr_link(d1[1], :child); c2 = nwr_link(d2[1], :child); p2 = nwr_link(d2[2], :parent)
            @test abs((c1.latest + c2.sent) - (p2.delivered + c2.latest)) <= 1e-12 * (c1.sent + c2.sent)
            @test abs((c1.elatest + c2.esent) - (p2.edelivered + c2.elatest)) <= 1e-12 * (abs(c1.esent) + abs(c2.esent))
            @test all(x -> rcn_books(x).tneg == 0, vcat(d1, d2))
        end
        @testset "three patches: $(layout)" for layout in ("chain", "chain capped")
            r = rcn_run(joinpath(tmp, replace(layout, " " => "_")), layout; wpp = [1, 1, 1], T = 6.0, extra = NWR_CONST)
            nwr_check_books(r.dirs(1))
            @test all(x -> all(isfinite, x), r.physical) && nonneg(r)
        end
        @testset "(4) mixing off: nothing of the exchange exists" begin
            r = rcn_run(joinpath(tmp, "off"), "pair 2:1"; wpp = [1, 1], T = 2.0, extra = ["physics.horizontal_mixing.water=false"])
            @test isempty(nwr_books(r.dirs(1)[1]))
            @test !haskey(Scythe.JLD2.load(Scythe.fvw_sidecar_path(checkpoint_path(r.dirs(1)[1], 2.0))), "nest_mix_mout")
        end
    finally
        rmprocs(added)
    end
end
