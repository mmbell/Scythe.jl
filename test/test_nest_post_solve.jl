# test/test_nest_post_solve.jl -- the group master's post-solve nest work, restricted to what the
# exchange consumes (src/nest_post_solve.jl), is bitwise the full work it replaced.
#
# WHY (reference/session_2026-11_psd_aerosol/rlr_nest_parallel/RESULTS.txt, P1). After every
# solve `run_nested_patch` ran a full-patch `gridTransform!` on a patch with a child, for the
# child's trio payload, and the RL/RLR collar evaluation solved every azimuthal slot of the
# child. The payload reads only the mode splines' radial A (R, RiRk) or the spectral itself
# (RL, RLR: Springsteel re-solves each slot with its registry ahat), the child keeps only the
# payload's slots k <= the ring-coupling cap, and the collar evaluation reads only k <= the cap.
#
# A child also takes its parents' messages only where it reads them (`NEST_TAKE_PARENTS_FIRST`): its
# columns run while the parents finish. The driver runs compare both with the pre-change order.
#
# What is tested:
#   1. unit, every nest geometry (R, RiRk, RL, RLR), registry ahat installed down a 3-patch
#      chain (the middle patch is a parent AND an R3X child): `nest_payload_prepare!` leaves
#      every mode spline's A bitwise as `gridTransform!` does, and the payload built after it is
#      bitwise the payload built after `gridTransform!`; `nest_interface_payload` is bitwise the
#      capped Springsteel payload; `nest_collar_evaluation` is bitwise `evaluate_grid_points`.
#   2. the real driver (integrate_nested_model, 1 worker per patch): the final patch.spectral of
#      every patch is bitwise the same with the restricted work and with the full work
#      (`NEST_POST_FULL_TRANSFORM[] = true`), with an output step inside the run, on an x-z
#      nest and an axisymmetric nest (FV/DG condensate through the nest register), a 2-patch
#      RLR nest seeded with azimuthal wavenumbers below and above its cap, and a 3-patch RLR
#      chain.

using Test
using Scythe
using Springsteel
using Distributed
using CSV
using DataFrames

isdefined(@__MODULE__, :nps_run) || include("nest_post_solve_helpers.jl")

# ── 1. unit ──────────────────────────────────────────────────────────────────────────────────

@testset "nest post-solve: restricted == full ($(geom))" for geom in ("R", "RiRk", "RL", "RLR")
    models, topo, patches = nps_chain(geom)
    if geom != "R"                                    # a chain: the middle patch is both
        @test topo.parent_ifaces == [[1], [2], Int[]] && topo.child_ifaces == [Int[], [1], [2]]
    end
    for i in eachindex(patches), k in topo.child_ifaces[i]       # every parent end
        p = patches[i]
        ni = topo.interfaces[k]
        # the payload after the full transform (the pre-P1 path) ...
        gridTransform!(p)
        A_full = nps_modeA(p)
        pay_full = compute_interface_payload(ni.meta, p)
        # ... and after the restricted preparation (scramble the spline scratch first)
        for s in p.ibasis.data
            s.a .= NaN
        end
        Scythe.nest_payload_prepare!(p)
        pay_prep = compute_interface_payload(ni.meta, p)
        @test pay_prep.border == pay_full.border
        if geom == "RiRk"      # the bookings partner's columns: their values, and nothing else written
            full = copy(p.physical); p.physical .= NaN
            cols = [2, 3, p.params.iDim]; slots = [1, 4, size(p.physical, 2)]; kD = p.params.kDim
            Scythe._nest_column_values!(p, slots, cols)
            rows = reduce(vcat, [((c - 1) * kD + 1):(c * kD) for c in cols])
            @test p.physical[rows, slots, 1] == full[rows, slots, 1]
            @test count(!isnan, p.physical) == length(rows) * length(slots)
            p.physical .= full
        end
        if ni.meta.scheme === :per_mode
            @test nps_modeA(p) == A_full
            @test ni.couple_kmax == -1
            @test Scythe.nest_interface_payload(ni.meta, p, ni.couple_kmax).border == pay_full.border
        else
            @test ni.couple_kmax >= 1
            capped = Scythe.nest_ring_couple_cap!(deepcopy(pay_full), ni.meta, ni.couple_kmax)
            rest = Scythe.nest_interface_payload(ni.meta, p, ni.couple_kmax)
            @test rest.border == capped.border
            @test rest.scheme === pay_full.scheme && rest.n_slots == pay_full.n_slots
            # not vacuous: the full payload carries slots above the cap, the restricted one not
            hi = Scythe.nest_payload_wavenumber_slots(ni.meta, ni.couple_kmax + 1)
            @test maximum(abs, pay_full.border[:, hi, :]) > 0.0
            @test all(iszero, rest.border[:, hi, :])
        end
    end
    for i in eachindex(patches), k in topo.parent_ifaces[i]      # every child end: the collar
        p = patches[i]
        ni = topo.interfaces[k]
        if isempty(ni.collar_pts)                     # R, RiRk: whole columns at the collar's x
            full = evaluate_grid_ipoints(p, ni.collar_x)
            foreach(s -> s.a .= NaN, p.ibasis.data)
            @test maximum(abs, full) > 0.0 && Scythe.nest_collar_evaluation(p, ni.collar_x) == full
            continue
        end
        km = Scythe.nest_collar_eval_kmax(ni)
        full = isempty(ni.collar_z) ? evaluate_grid_points(p, ni.collar_pts; kmax = km) :
                                      evaluate_grid_points(p, ni.collar_pts, ni.collar_z; kmax = km)
        rest = isempty(ni.collar_z) ? Scythe.nest_collar_evaluation(p, ni.collar_pts, km) :
                                      Scythe.nest_collar_evaluation(p, ni.collar_pts, ni.collar_z, km)
        @test rest == full
        @test maximum(abs, full) > 0.0
        # and through the driver's entry point, with either setting of the switch
        pl = Scythe.nest_parent_link(ni, RemoteChannel(() -> Channel{Any}(1)), RemoteChannel(() -> Channel{Any}(1)))
        @test Scythe._collar_evaluation(p, pl) == full
        Scythe.NEST_POST_FULL_TRANSFORM[] = true
        try
            @test Scythe._collar_evaluation(p, pl) == full
        finally
            Scythe.NEST_POST_FULL_TRANSFORM[] = false
        end
    end
end

# ── 2. the real driver ───────────────────────────────────────────────────────────────────────

# "axisymbook": the conservative bookings, whose partner reads the parent's physical state
const NPS_CASES = (("XZ", [1, 1], Int[]), ("axisym", [1, 1], Int[]), ("axisymbook", [1, 1], Int[]),
                   ("RLR", [1, 1], [3, 12]), ("RLR3", [1, 1, 1], [2, 7]))

@testset "nest post-solve: the driver, restricted == full" begin
    added = addprocs(3; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        for (case, wpp, ks) in NPS_CASES
            @testset "$case" begin
                tmp = mktempdir()
                @everywhere added (Scythe.NEST_POST_FULL_TRANSFORM[] = true; Scythe.NEST_TAKE_PARENTS_FIRST[] = true)
                full = nps_run(joinpath(tmp, "full"), case; wpp = wpp, ks = ks)
                @everywhere added (Scythe.NEST_POST_FULL_TRANSFORM[] = false; Scythe.NEST_TAKE_PARENTS_FIRST[] = false)
                rest = nps_run(joinpath(tmp, "rest"), case; wpp = wpp, ks = ks)
                if case == "RLR"
                    # the seed brackets the cap: k = 3 is coupled, k = 12 is not (k_c = 10)
                    @test only(rest.topo.interfaces).couple_kmax == 10
                end
                for i in eachindex(full.spectral)
                    # both runs integrated every step (20 of 0.5 s; the first is left out of the
                    # timing line)
                    @test occursin("nest step timing over 19 steps", full.logs[i])
                    @test occursin("nest step timing over 19 steps", rest.logs[i])
                    @test all(isfinite, full.spectral[i])
                    @test rest.spectral[i] == full.spectral[i]
                    @test rest.physical[i] == full.physical[i]
                end
            end
        end
    finally
        @everywhere added (Scythe.NEST_POST_FULL_TRANSFORM[] = false; Scythe.NEST_TAKE_PARENTS_FIRST[] = false)
        rmprocs(added)
    end
end
