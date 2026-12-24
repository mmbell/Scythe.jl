# test_nest_bookings_water_mixing.jl -- the conservative interface bookings (src/nest_interface_bookings.jl,
# _rlr.jl) and the horizontal water mixing across the nest interfaces (src/water_transport_nest_mix.jl,
# water_transport_rlr_nest_mix.jl) in ONE run, on every nested grid: RLR, axisymmetric, x-z.
#
# Two sets of books meet there. The bookings carry rho_d, E_t and the vapor, whose own horizontal mixing is
# the weak form inside each patch; the register and the mixing carry the condensate, and the mixing puts the
# energy of the water it moves into E_t. Each has its own content in transit in the census.
#
# (1) the configuration takes the combination, constant K and Smagorinsky, water_transport = "auto";
# (2) the domain census (dry air, water, energy) closes as it does without the mixing; the mixing's own
#     books reconcile; no transport-made negative; without the bookings the census does not close; without
#     what the mixing has in transit the water row does not either;
# (3) RLR: tiled patches, remote == shared, sub-cycled child, chains, capped rings;
# (4) a restart carries both contents in transit, and repeats bit for bit.

using Test
using Scythe
using Springsteel
using Distributed

isdefined(@__MODULE__, :nps_run) || include("nest_post_solve_helpers.jl")
isdefined(@__MODULE__, :rcn_run) || include("rlr_nest_driver_helpers.jl")
isdefined(@__MODULE__, :nwm_run!) || include("nest_water_mixing_helpers.jl")

const NBM_ON = ["numerics.nest_interface_bookings=conservative"]
# the bounds of the bookings' own tests (test_nest_interface_bookings_rlr.jl, test_nest_interface_bookings.jl)
const NBM_TOL = Dict(:rlr => (dry = 1.5e-10, water = 1.5e-10, energy = 3.0e-10),
                     :axi => (dry = 1e-12, water = 1e-11, energy = 1e-12),
                     :xz => (dry = 1e-13, water = 1e-12, energy = 1e-13))

# the worst interval budget of each census row, relative to the row's integral
function nbm_rows(dirs, lab)
    c = Scythe.read_census(dirs)
    w(b, I) = maximum(abs.(b[2:end] ./ I[2:end]))
    r = (dry = w(c.rho_d_budget, c.rho_d_int), water = w(c.rho_w_budget, c.rho_w_int), energy = w(c.E_budget, c.E_int))
    println("  bookings + mixing, $(lab): worst interval dry $(r.dry), water $(r.water), energy $(r.energy)")
    return r
end
function nbm_closes(r, geom)
    @test r.dry < NBM_TOL[geom].dry
    @test r.water < NBM_TOL[geom].water
    @test r.energy < NBM_TOL[geom].energy
end

@testset "bookings + water mixing (1): configuration" begin
    tmp = mktempdir()
    for hm in (NWM_CONST, NWM_SMAG), c in (nwm_cfg(:xz, tmp, 8.0; wt = "auto", extra = vcat(hm, NBM_ON)),
                                          nwm_cfg(:axi, tmp, 8.0; wt = "auto", extra = vcat(hm, NBM_ON)),
                                          rcn_cfg(tmp, "chain"; wt = "auto", extra = vcat(hm, NBM_ON)))
        Scythe.validate(c)
        r = Scythe.resolve_water_transport(c)
        @test r.water_transport === :dg_condensate && !r.fallback
        models = first(build_nest(build_model(c)))
        @test all(m -> Scythe.nest_interface_bookings_mode(m.options) === :conservative &&
                       m.physical_params[:Khdiff_water] != 0.0, models)
    end
end

@testset "bookings + water mixing: the nested driver" begin
    added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        tmp = mktempdir()
        nonneg(r) = all(minimum(view(x, :, r.vars[v], 1)) >= 0.0 for x in r.physical, v in ("rho_c", "rho_r"))
        # condensation off: the bounds of the bookings' own tests (which have no cloud) hold with the cloud
        # and the mixing. Condensation on: phase change moves the transformed vapor (2 nu_v, not rho_v, is
        # what a slot holds), which leaves the water row open in proportion to vapor_mu, and on the cylinder
        # the motion it drives adds to the dry and energy rows; both on ONE patch as well. There the run is
        # held to the same run without the mixing.
        @testset "(2) $(case), $(vn)" for case in (:xz, :axi), (vn, vx) in (("reset border", String[]),
                ("relaxed border", ["numerics.nest_border_relax=0.9"]), ("sub-cycled child", ["timestep.ts_per_patch=[0.25,0.5]"]))
            run(x...) = Scythe.segment_patch_dirs(nwm_run!(nwm_cfg(case, mktempdir(), 40.0; out = 10.0, extra = vcat(vx, x...)); cloud = true), 1, 2)
            ref = nbm_rows(run(["physics.horizontal_mixing.water=false"], NBM_ON), "$(case), $(vn), no mixing")
            for (nm, hm) in (("constant", NWM_CONST), ("Smagorinsky", NWM_SMAG))
                d = run(hm, NBM_ON, ["physics.microphysics.condensation=false"])
                r = nbm_rows(d, "$(case) $(nm), $(vn), condensation off")
                nbm_closes(r, case)
                w = nbm_rows(run(hm, NBM_ON), "$(case) $(nm), $(vn)")
                @test all(w[k] < max(1.2 * ref[k], NBM_TOL[case][k]) for k in keys(w))
                c, p = nwm_books_close(dirname(dirname(first(d))))
                @test c.sent > 0.0 && p.sent > 0.0
                off = nbm_rows(run(hm), "$(case) $(nm), $(vn), bookings off")
                @test off.dry > 30 * w.dry && off.energy > 30 * w.energy && off.water > 30 * w.water
            end
        end
        one = rcn_run(joinpath(tmp, "one"), "pair 2:1"; wpp = [1, 1], extra = vcat(NWR_CONST, NBM_ON))
        @testset "(2) RLR, constant" begin
            r = nbm_rows(one.dirs(1), "RLR constant")
            nbm_closes(r, :rlr)
            nwr_check_books(one.dirs(1))
            @test all(x -> all(isfinite, x), one.physical) && nonneg(one)
            off = nbm_rows(rcn_run(joinpath(tmp, "off"), "pair 2:1"; wpp = [1, 1], extra = NWR_CONST).dirs(1), "RLR constant, bookings off")
            @test off.dry > 30 * r.dry && off.energy > 30 * r.energy && off.water > 30 * r.water
            # the water in transit through the mixing is far above what the row leaves open
            c = Scythe.read_census(one.dirs(1))
            @test nwr_link(one.dirs(1)[1], :child).latest > 10 * maximum(abs, c.rho_w_budget)
        end
        @testset "(3) RLR tiled $(wpp)" for wpp in ([2, 1], [1, 2])
            sh = rcn_run(joinpath(tmp, "sh$(wpp[1])"), "pair 2:1"; wpp, extra = vcat(NWR_CONST, NBM_ON))
            rm_ = rcn_run(joinpath(tmp, "rm$(wpp[1])"), "pair 2:1"; wpp, transport = :remote, extra = vcat(NWR_CONST, NBM_ON))
            @test all(rm_.spectral[i] == sh.spectral[i] && rm_.physical[i] == sh.physical[i] for i in 1:2)
            nbm_closes(nbm_rows(sh.dirs(1), "RLR tiled $(wpp)"), :rlr)
            nwr_check_books(sh.dirs(1))
            for v in sort(collect(keys(one.vars)))
                s = one.vars[v]
                sc = max(maximum(maximum(abs, view(x, :, s, 1)) for x in one.physical), 1e-30)
                @test maximum(maximum(abs, view(sh.physical[i], :, s, 1) .- view(one.physical[i], :, s, 1)) for i in 1:2) <= 1e-9 * sc
            end
        end
        @testset "(3) RLR $(lab)" for (lab, layout, ex) in (("Smagorinsky", "pair 2:1", NWR_SMAG),
                ("Smagorinsky, sub-cycled", "pair 2:1", vcat(NWR_SMAG, ["timestep.ts_per_patch=[0.25,0.5]"])),
                ("chain", "chain", NWR_CONST), ("chain capped", "chain capped", NWR_CONST))
            n = layout == "pair 2:1" ? 2 : 3
            r = rcn_run(joinpath(tmp, replace(lab, r"\W+" => "_")), layout; wpp = fill(1, n), extra = vcat(ex, NBM_ON))
            nbm_closes(nbm_rows(r.dirs(1), "RLR $(lab)"), :rlr)
            nwr_check_books(r.dirs(1))
            @test all(x -> all(isfinite, x), r.physical) && nonneg(r)
        end
        @testset "(4) RLR restart with both contents in transit" begin
            ex = vcat(NWR_CONST, NBM_ON)
            a = rcn_run(joinpath(tmp, "seg"), "pair 2:1"; wpp = [1, 1], T = 10.0, seg = 5.0, extra = ex)
            d1 = a.dirs(1); d2 = a.dirs(2)
            @test any(l -> occursin("bookings in transit", l) && occursin("restored", l), eachline(joinpath(d2[2], "scythe_out.log")))
            foreach(s -> nbm_closes(nbm_rows(a.dirs(s), "RLR restart, segment $(s)"), :rlr), 1:2)
            # the domain integrals, both transits included, carry over the segment boundary
            c1 = Scythe.read_census(d1); c2 = Scythe.read_census(d2)
            jump(f) = abs(first(getproperty(c2, f)) / last(getproperty(c1, f)) - 1)
            println("  across the restart: dry $(jump(:rho_d_int)), water $(jump(:rho_w_int)), energy $(jump(:E_int))")
            @test jump(:rho_d_int) < NBM_TOL[:rlr].dry && jump(:rho_w_int) < NBM_TOL[:rlr].water && jump(:E_int) < NBM_TOL[:rlr].energy
            k1 = nwr_link(d1[1], :child); k2 = nwr_link(d2[1], :child); p2 = nwr_link(d2[2], :parent)
            @test k1.latest > 0.0
            @test abs((k1.latest + k2.sent) - (p2.delivered + k2.latest)) <= 1e-12 * (k1.sent + k2.sent)
            @test abs((k1.elatest + k2.esent) - (p2.edelivered + k2.elatest)) <= 1e-12 * (abs(k1.esent) + abs(k2.esent))
            # the same checkpoint continues to the same bits (a nested restart is warm, so not to the
            # uninterrupted run's)
            cfg = rcn_cfg(joinpath(tmp, "seg"), "pair 2:1"; T = 10.0, seg = 5.0, extra = ex)
            Scythe._run_segment(cfg, 2, ExecutionEnv(workers_per_patch = [1, 1], worker_threads = 1); integrate = integrate_nested_model)
            again = [Scythe.get_val_from(workers()[i], :(patch.spectral)) for i in 1:2]
            @test all(again[i] == a.spectral[i] for i in 1:2)
        end
    finally
        rmprocs(added)
    end
end
