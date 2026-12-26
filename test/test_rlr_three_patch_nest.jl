# test_rlr_three_patch_nest.jl -- the balanced-vortex initialization on a 3-PATCH RLR nest (the
# 3-D cylinder: spline r, Fourier λ, spline z) is the axisymmetric (RiRk) nest's, patch by patch.
#
# WHY. No other test exercises a 3+ patch RLR nest numerically, or an RLR patch that is a child
# on BOTH sides. Two Springsteel defects lived in exactly that gap (Springsteel 985ee43 /
# capped-rings 6b5f0b8; both fixed by 55be8a2 "Restore registry ahat in reused-spline interface
# payloads", on integration-capped-reloc-payload):
#   - compute_interface_payload! on the Fourier-azimuth grids solved every slot on the shared
#     radial splines without restoring that slot's coupled-border `ahat`, so the MIDDLE patch of
#     a 3-patch chain (itself a child) sent its child a border trio solved with the last slot's
#     ahat: the innermost patch came out wrong;
#   - apply_interface_payload! copied the shared spline's whole ahat into each slot, so a child
#     fed on both sides (the fine middle of coarse | fine | coarse) kept the first side's trio
#     only in the last slot: that middle patch came out wrong.
# A single-sided 2-patch nest hits neither, so test_balanced_vortex_rlr.jl (one patch) and
# every 2-patch test passed through them.
#
# THE CONTRACT, per patch and per slot (p, rho_d, E_t), on the same radial/vertical grid, the
# same reference and the same BCs: the RLR nest's ring values are the RiRk nest's column values
# and every ring is axisymmetric, to rounding (the two sets' wavenumber-0 fits are the same
# operator, see test_balanced_vortex_rlr.jl; only the Fourier summation order differs). Three
# layouts:
#   chain       [0, 80, 240, 560] km, 4|4|4 cells (20|40|80 km): patch 2 is parent AND child;
#   both sides  [0, 80, 160, 240] km, 4|8|4 cells (20|10|20 km): patch 2 is the child of
#               patches 1 and 3 (two R3X sides);
#   capped      the chain on a capped ring rule, grid.max_ring_points = 16 (binds from ring 3).
#
# MEASURED (2026-12-13, this resolution, z_top 15 km, 10 k-cells; relative to the RiRk slot max):
#   fixed Springsteel (5cfd231): worst 1.5e-12 over every patch, slot and layout (E_t / rho_d);
#                                ring spread of the same order.
#   stock (capped-rings 6b5f0b8): chain, innermost patch: p 0.44, rho_d 0.038, E_t 0.020
#                                (capped chain identical); both sides, middle patch: p 0.24,
#                                rho_d 0.39, E_t 0.49. Every other patch and every ring spread
#                                stays at rounding (the wrong border is axisymmetric): 9 of the
#                                87 tests fail, exactly those.
# Tolerance 1e-10: ~65x over the fixed worst (rounding drift across BLAS/platforms), eight
# orders below the stock failure; a real layout error is O(1e-2..1).
#
# OPT-IN (SCYTHE_RLR_NEST_STEPS=1; not run by the suite): 10 steps of 0.5 s of the chain and
# the both-sides nest through the real nested driver (integrate_nested_model, one worker per
# patch) on both geometries. Off by default on cost alone: the two segments of the first layout
# take 220 s (RLR) + 110 s (RiRk) of wall clock, almost all of it compiling the equation sets
# on the three workers (the second layout then runs in 10 s + 0.4 s). Measured 2026-12-13 on
# the fixed Springsteel, relative to the RiRk slot max over the patch:
#   RLR - RiRk     p, rho_d, E_t <= 5.7e-13; w <= 3.9e-12; v <= 2.4e-9; u <= 3.5e-9 (u is
#                  ~1e-4..6e-2 m/s here, so that is <= 2e-11 m/s absolute)
#   ring spread    every slot <= 1.7e-13 (the k >= 1 content stays at rounding)
# Tolerances: 1e-10 on p, rho_d, E_t, w and on every ring spread; 1e-7 on u and v (~30x).

using Test
using Scythe
using Springsteel
using Distributed

const R3N_SRC = joinpath(pkgdir(Scythe), "simulations", "tc_axisym", "scythe_config.toml")
const R3N_TOL = 1.0e-10
const R3N_SLOTS = ("p", "rho_d", "E_t")

"The tc_axisym case shrunk to a small 3-patch nest of `geometry` (physics sources off)."
r3n_cfg(root, geometry; bounds, cells, extra = String[]) = load_config(R3N_SRC; set = vcat([
    "output.dir=$root",
    "run.equation_set=" * (geometry == "RLR" ? "moist_compressible_RLR" : "moist_compressible_axisym"),
    "grid.geometry=$geometry", "grid.boundaries=$bounds", "grid.num_cells=$cells",
    "grid.z_top=15000.0", "grid.num_cells_k=10",
    "physics.radiation.scheme=none", "physics.microphysics.ice=none",
    "physics.boundary_layer.scheme=none", "physics.surface.fluxes=false",
    "numerics.water_transport=spline", "numerics.vapor_refit=full", "timestep.ts=0.5"], extra))

"`balanced_vortex_native!` on the nest of `cfg`: (mish per patch, patches, topology)."
function r3n_init(cfg)
    model = build_model(cfg)
    models, topo = build_nest(model)
    patches = [createGrid(m.grid_params) for m in models]
    ref = Scythe.build_reference_state(cfg, patches[1], models[1].grid_params;
                                       path = joinpath(cfg.output.dir, "ref.ref"))
    es = Scythe.EQUATION_SETS[cfg.run.equation_set]
    vx = cfg.initial_conditions.balanced_vortex
    mish = Scythe.balanced_vortex_native!(patches, topo, ref; zcol = es.zcol,
        fcor = model.base.physical_params[:f], vortex_profile = vx.profile, v_m = vx.v_m,
        r_m = vx.r_m, r_0 = vx.r_0, v_top = vx.v_top, z_bt = vx.z_barotropic,
        RH_core = vx.rh_core, r_moist = vx.r_moist, z_moist = vx.z_moist, RH_max = vx.rh_max,
        RH_bl = vx.rh_bl, z_bl = vx.z_bl, moist_profile = vx.moist_profile, verbose = false)
    return mish, patches, topo
end

"""Per patch and slot: (max |RLR - RiRk|, max ring spread of RLR), both relative to the RiRk
slot's maximum over the patch."""
function r3n_compare(ma, pa, mr, pr)
    out = [Dict{String,Tuple{Float64,Float64}}() for _ in eachindex(pa)]
    for ip in eachindex(pa)
        kD = pa[ip].params.kDim
        @test pr[ip].params.kDim == kD
        ra = getGridpoints(pa[ip])[1:kD:end, 1]
        rr = getGridpoints(pr[ip])[1:kD:end, 1]
        ring = [findfirst(==(r), ra) for r in rr]           # RiRk column at each RLR radius
        @test all(!isnothing, ring)
        first_col = [findfirst(==(ring[c]), ring) for c in eachindex(ring)]
        for name in R3N_SLOTS
            sa = pa[ip].params.vars[name]; sr = pr[ip].params.vars[name]
            scale = max(maximum(abs, view(ma[ip], :, sa)), floatmin())
            ag = 0.0; sp = 0.0
            for c in eachindex(ring), k in 1:kD
                x = mr[ip][(c - 1) * kD + k, sr]
                ag = max(ag, abs(x - ma[ip][(ring[c] - 1) * kD + k, sa]))
                sp = max(sp, abs(x - mr[ip][(first_col[c] - 1) * kD + k, sr]))
            end
            out[ip][name] = (ag / scale, sp / scale)
        end
    end
    return out
end

@testset "3-patch RLR nest: balanced vortex == axisymmetric nest" begin
    layouts = [
        ("chain", "[0.0,80.0e3,240.0e3,560.0e3]", "[4,4,4]", String[]),
        ("both sides", "[0.0,80.0e3,160.0e3,240.0e3]", "[4,8,4]", String[]),
        ("capped chain", "[0.0,80.0e3,240.0e3,560.0e3]", "[4,4,4]", ["grid.max_ring_points=16"]),
    ]
    for (label, bounds, cells, extra) in layouts
        @testset "$label" begin
            ma, pa, ta = r3n_init(r3n_cfg(mktempdir(), "RiRk"; bounds, cells))
            mr, pr, tr = r3n_init(r3n_cfg(mktempdir(), "RLR"; bounds, cells, extra))
            @test length(pr) == 3
            # the layout is the one named: who is a child of whom
            nparents = length.(tr.parent_ifaces); nchildren = length.(tr.child_ifaces)
            if label == "both sides"
                @test nparents == [0, 2, 0] && nchildren == [1, 0, 1]
            else
                @test nparents == [1, 1, 0] && nchildren == [0, 1, 1]
            end
            if !isempty(extra)                               # the cap binds on every patch
                for p in pr
                    npts = [p.jbasis.data[q, 1].params.yDim for q in 1:p.params.iDim]
                    @test maximum(npts) == 16
                end
            end
            @test all(m -> all(isfinite, m), mr)
            @test maximum(abs, view(mr[1], :, pr[1].params.vars["v"])) > 10.0   # a real vortex
            res = r3n_compare(ma, pa, mr, pr)
            for ip in eachindex(res), name in R3N_SLOTS
                ag, sp = res[ip][name]
                println("3-patch RLR nest, $label, patch $ip $name: |RLR - RiRk| = $ag, " *
                        "ring spread = $sp (relative)")
                @test ag <= R3N_TOL
                @test sp <= R3N_TOL
            end
        end
    end
end

# ── Opt-in: a few steps of the nested driver (see the header) ─────────────────────────────────

"The checkpoint of every patch at time T of a 1-segment nested run of `cfg` (1 worker/patch)."
function r3n_run(cfg, n)
    root = cfg.output.dir
    exec = ExecutionEnv(workers_per_patch = fill(1, n), worker_threads = 1)
    plan = Scythe.segment_plan(cfg)
    mkpath(root)
    seg1 = merge(plan[1], (initial_conditions = Scythe.initial_ics_paths(cfg, root, n),))
    initialize_case!(cfg, build_model(cfg; segment = seg1))
    for s in plan
        Scythe._run_segment(cfg, s.index, exec; integrate = integrate_nested_model)
    end
    T = cfg.run.integration_time
    return [Scythe.JLD2.load(checkpoint_path(d, T)) for d in Scythe.segment_patch_dirs(root, 1, n)]
end

if get(ENV, "SCYTHE_RLR_NEST_STEPS", "") == "1"
    @testset "3-patch RLR nest: 10 nested steps stay axisymmetric and track the RiRk nest" begin
        T = 5.0
        steps = ["run.integration_time=$T", "run.segment_length=0.0", "output.interval=$T",
                 "output.restart_interval=$T"]
        added = addprocs(3; exeflags = "--project=$(Base.active_project())")
        @everywhere added using Springsteel
        @everywhere added using Scythe
        try
            for (label, bounds, cells) in (("chain", "[0.0,80.0e3,240.0e3,560.0e3]", "[4,4,4]"),
                                           ("both sides", "[0.0,80.0e3,160.0e3,240.0e3]", "[4,8,4]"))
                @testset "$label" begin
                    fr = r3n_run(r3n_cfg(mktempdir(), "RLR"; bounds, cells, extra = steps), 3)
                    fa = r3n_run(r3n_cfg(mktempdir(), "RiRk"; bounds, cells, extra = steps), 3)
                    for ip in 1:3
                        pa = createGrid(fa[ip]["params"]); pr = createGrid(fr[ip]["params"])
                        ma = fa[ip]["physical"]; mr = fr[ip]["physical"]
                        @test all(isfinite, mr)
                        kD = pa.params.kDim
                        ra = getGridpoints(pa)[1:kD:end, 1]
                        rr = getGridpoints(pr)[1:kD:end, 1]
                        ring = [findfirst(==(r), ra) for r in rr]
                        fc = [findfirst(==(ring[c]), ring) for c in eachindex(ring)]
                        for name in ("p", "rho_d", "E_t", "u", "v", "w")
                            sa = pa.params.vars[name]; sr = pr.params.vars[name]
                            scale = max(maximum(abs, view(ma, :, sa, 1)), floatmin())
                            ag = 0.0; sp = 0.0
                            for c in eachindex(ring), k in 1:kD
                                x = mr[(c - 1) * kD + k, sr, 1]
                                ag = max(ag, abs(x - ma[(ring[c] - 1) * kD + k, sa, 1]))
                                sp = max(sp, abs(x - mr[(fc[c] - 1) * kD + k, sr, 1]))
                            end
                            println("3-patch RLR nest steps, $label, patch $ip $name: " *
                                    "|RLR - RiRk| = $(ag / scale), ring spread = $(sp / scale)")
                            @test ag / scale <= (name in ("u", "v") ? 1.0e-7 : R3N_TOL)
                            @test sp / scale <= R3N_TOL
                        end
                    end
                end
            end
        finally
            rmprocs(added)
        end
    end
end
