# test/test_groups.jl -- the suite's file table, in canonical order, tagged by group.
#
# `julia --project=. test/runtests.jl` with no GROUP runs every file below in this order
# (the historical serial suite, ~35 min). `GROUP=<name>[,<name>...]` runs only those groups,
# so the suite can be split across shells locally or across a CI job matrix. The groups are
# cut by COST, not by count: `allocations` is one file that compiles every equation-set body,
# `moist` is one large file, and the parity files are thousands of fast comparisons against the
# Fortran references. The nesting files (they spawn worker processes) are the slowest set and
# are three groups of about equal time, each about an hour (2026-12, machine under load):
#   nesting_rlr       RLR nest coupling: register, water mixing, bookings, border relaxation
#   nesting_coupling  nest coupling on x-z and axisymmetric grids, the post-solve, and
#                     bookings with water mixing (x-z, axisymmetric and RLR)
#   nesting_driver    drivers, workers and tiling: distributed, restarts, spectral transport,
#                     3-D runs, tiled RLR nests, the ring cap, and the small nesting tests
# `GROUP=nesting` still selects all three (TEST_GROUP_ALIASES).
#
# Every test file is self-contained (its own `using`), so any subset runs on its own.

const TEST_FILES = [
    ("test_thermodynamics.jl",              :core),
    ("test_microphysics.jl",                :core),
    ("test_ishmael_tables.jl",              :parity),
    ("test_ishmael.jl",                     :parity),
    ("test_mynn_closure.jl",                :parity),
    ("test_mynn_edmf.jl",                   :parity),
    ("test_bf02_restoration.jl",            :core),
    ("test_partial_density.jl",             :core),
    ("test_sigma_entropy.jl",               :core),
    ("test_etd_relaxation.jl",              :core),
    ("test_ice_population_reconcile.jl",    :core),
    ("test_ice_axis_consistency.jl",        :physics),
    ("test_ice_aggregate_reshape.jl",       :physics),
    ("test_ice_nucleation_volume.jl",       :physics),
    ("test_moist_compressible.jl",          :moist),
    ("test_eos_temperature.jl",             :moist),
    ("test_si_constrained_galerkin.jl",     :moist),
    ("test_v2_defaults.jl",                 :moist),
    ("test_radiation.jl",                   :physics),
    ("test_radiation_driver.jl",            :physics),
    ("test_radiation_rrtmgp.jl",            :physics),
    ("test_radiation_cloud_optics.jl",      :physics),
    ("test_radiation_io.jl",                :io),
    ("test_louis_bl.jl",                    :physics),
    ("test_surface_fluxes.jl",              :physics),
    ("test_surface_layer.jl",               :physics),
    ("test_mynn_driver.jl",                 :physics),
    ("test_mynn_bl.jl",                     :physics),
    ("test_mynn_fidelity.jl",               :physics),
    ("test_mynn_edmf_live.jl",              :physics),
    ("test_mynn_ice.jl",                    :physics),
    ("test_mynn_wall_flux.jl",              :physics),
    ("test_bl_heat_flux_form.jl",           :physics),
    ("test_horizontal_water_mixing.jl",     :physics),
    ("test_horizontal_mixing_budget.jl",    :physics),
    ("test_horizontal_mixing_weak.jl",      :physics),
    ("test_horizontal_mixing_weak_rlr.jl",  :physics),
    ("test_lobe_relaxation.jl",             :physics),
    ("test_number_lobe_transport.jl",       :physics),
    ("test_rain_population_reconcile.jl",   :physics),
    ("test_cloud_evap_realization.jl",      :physics),
    ("test_remaining_reservoir.jl",         :physics),
    ("test_cloud_gate.jl",                  :physics),
    ("test_rain_number_realization.jl",     :physics),
    ("test_freezing_crystal_mass.jl",       :physics),
    ("test_ice_melt_coefficients.jl",       :physics),
    ("test_energy_partners.jl",             :physics),
    ("test_energy_budget.jl",               :physics),
    ("test_vapor_transform.jl",             :physics),
    ("test_tke_transform.jl",               :physics),
    ("test_driver_stages.jl",               :physics),
    ("test_si_water_slaving.jl",            :physics),
    ("test_si_flux_conservation.jl",        :physics),
    ("test_water_anchor.jl",                :physics),
    ("test_water_transport.jl",             :physics),
    ("test_water_transport_subcell.jl",             :physics),
    ("test_water_transport_trace_ratio.jl", :physics),
    ("test_water_transport_model.jl",       :physics),
    ("test_water_transport_cyl.jl",         :physics),
    ("test_water_transport_rrr.jl",         :physics),
    ("test_water_transport_rrr_model.jl",   :physics),
    ("test_water_transport_rrr_mynn.jl",    :physics),
    ("test_water_transport_nest_register.jl", :physics),
    ("test_water_transport_nest_mix.jl",    :physics),
    ("test_water_transport_rlr.jl",         :physics),
    ("test_water_transport_rlr_annulus.jl", :physics),
    ("test_water_transport_rlr_register.jl", :physics),
    ("test_water_transport_rlr_ringmix.jl", :physics),
    ("test_water_transport_rlr_nest_mix.jl", :physics),
    ("test_water_transport_rlr_model.jl",   :physics),
    ("test_water_transport_tile.jl",        :physics),
    ("test_fvw_tile_census.jl",             :physics),
    ("test_fvw_halo_widths.jl",             :physics),
    ("test_tile_transport_loops.jl",        :physics),
    ("test_dg_fallback_order.jl",           :physics),
    ("test_threaded_transforms.jl",         :physics),
    ("test_dg_grid_threads.jl",             :physics),
    ("test_rrr_census.jl",                  :physics),
    ("test_box_footprint.jl",               :physics),
    ("test_water_source_census.jl",         :physics),
    ("test_mass_energy_census.jl",          :physics),
    ("test_condensate_energy_carry.jl",     :physics),
    ("test_vapor_refit.jl",                 :physics),
    ("test_vapor_refit_rlr.jl",             :physics),
    ("test_wt_trace_floor.jl",              :physics),
    ("test_fallout_heating.jl",             :physics),
    ("test_wt_substeps.jl",                 :physics),
    ("test_l_q_per_time.jl",                :physics),
    ("test_axisym_mass_conservation.jl",    :physics),
    ("test_rlr_mass_conservation.jl",       :physics),
    ("test_twoway_radial_weight.jl",        :core),
    ("test_twoway_outer_sponge.jl",         :core),
    ("test_sponge_wind_target.jl",          :core),
    ("test_lateral_zone.jl",                :core),
    ("test_balanced_vortex_rlr.jl",         :physics),
    ("test_axis_keys.jl",                   :physics),
    ("test_rlr_capped_rings.jl",            :physics),
    ("test_rlr_three_patch_nest.jl",        :physics),
    ("test_rho_t_conversion.jl",            :io),
    ("test_slot3_audit.jl",                 :core),
    ("test_mynn_io.jl",                     :io),
    ("test_idealized_init.jl",              :core),
    ("test_spectralGrid.jl",                :core),
    ("test_output_formats.jl",              :io),
    ("test_netcdf_output.jl",               :io),
    ("test_netcdf_water_cells.jl",          :io),
    ("test_fortran_cap_census.jl",          :io),
    ("test_ice_reflectivity.jl",            :io),
    ("test_reference_state.jl",             :core),
    ("test_reference_migration.jl",         :core),
    ("test_plume_sounding.jl",              :core),
    ("test_api_migration.jl",               :core),
    ("test_config.jl",                      :core),
    ("test_config_equivalence.jl",          :core),
    ("test_run_driver.jl",                  :core),
    ("test_workers_per_patch.jl",           :core),
    ("test_water_transport_config.jl",      :core),
    ("test_generic_transforms.jl",          :core),
    ("test_linear_advection_integration.jl", :nesting_driver),
    ("test_nesting_config.jl",              :nesting_driver),
    ("test_nested_advection_oneway.jl",     :nesting_driver),
    ("test_nested_advection_twoway.jl",     :nesting_driver),
    ("test_nested_advection_subcycle.jl",   :nesting_driver),
    ("test_distributed_nesting.jl",         :nesting_driver),
    ("test_distributed_linear_advection.jl", :nesting_driver),
    ("test_distributed_rz.jl",              :nesting_driver),
    ("test_distributed_periodic_rirk.jl",   :nesting_driver),
    ("test_oneway_sw_slab.jl",              :nesting_driver),
    ("test_segment_driver.jl",              :nesting_driver),
    ("test_bitwise_restart.jl",             :nesting_driver),
    ("test_sponge_wind_restart.jl",         :nesting_driver),
    ("test_lateral_zone_restart.jl",        :nesting_driver),
    ("test_nest_mass_refit.jl",             :nesting_coupling),
    ("test_nest_border_relax.jl",           :nesting_coupling),
    ("test_nest_condensate_register.jl",    :nesting_coupling),
    ("test_nest_condensate_register_rlr.jl", :nesting_rlr),
    ("test_nest_water_mixing.jl",           :nesting_coupling),
    ("test_nest_water_mixing_rlr.jl",       :nesting_rlr),
    ("test_nest_interface_bookings.jl",     :nesting_coupling),
    ("test_subcell_nests.jl",               :nesting_coupling),
    ("test_nest_interface_bookings_rlr.jl", :nesting_rlr),
    ("test_nest_border_relax_rlr.jl",       :nesting_rlr),
    ("test_nest_bookings_water_mixing.jl",  :nesting_coupling),
    ("test_census_final_record.jl",         :nesting_driver),
    ("test_nest_water_refit.jl",            :nesting_coupling),
    ("test_nest_ring_coupling_cap.jl",      :nesting_driver),
    ("test_nest_post_solve.jl",             :nesting_coupling),
    ("test_nest_rlr_tiled.jl",              :nesting_driver),
    ("test_slurm_workers.jl",               :nesting_driver),
    ("test_spectral_transport.jl",          :nesting_driver),
    ("test_3d_timestepping.jl",             :nesting_driver),
    ("test_pv_mixing_floor.jl",             :core),
    ("test_pv_mixing_stochastic.jl",        :core),
    ("test_spline_factor.jl",               :core),
    ("test_rrr_tiling.jl",                  :core),
    ("test_3d_rrr_timestepping.jl",         :nesting_driver),
    ("test_water_transport_rrr_workers.jl", :nesting_driver),
    ("test_water_transport_rlr_workers.jl", :nesting_driver),
    ("test_allocations.jl",                 :allocations),
    ("test_benchmark_smoke.jl",             :io),
]

const TEST_GROUPS = (:core, :parity, :moist, :physics, :io,
                     :nesting_rlr, :nesting_coupling, :nesting_driver, :allocations)

# Names that stand for several groups of TEST_GROUPS; no file is tagged with one.
const TEST_GROUP_ALIASES = Dict(:nesting => (:nesting_rlr, :nesting_coupling, :nesting_driver))

"""
    test_files_for(group::AbstractString) -> Vector{String}

The files to run for `GROUP`: `"all"` (or empty) is every file in canonical order; otherwise
a comma-separated list of names from `TEST_GROUPS` or `TEST_GROUP_ALIASES`, kept in canonical
order, each file once. An unknown name errors before anything is loaded.
"""
function test_files_for(group::AbstractString)
    g = strip(group)
    (isempty(g) || g == "all") && return first.(TEST_FILES)
    wanted = Symbol.(strip.(split(g, ',')))
    for w in wanted
        w in TEST_GROUPS || haskey(TEST_GROUP_ALIASES, w) ||
            error("GROUP=$(g): \"$(w)\" is not a test group. " *
                  "Use all or a comma-separated subset of " *
                  join(string.([TEST_GROUPS..., keys(TEST_GROUP_ALIASES)...]), ", ") * ".")
    end
    leaves = mapreduce(w -> get(TEST_GROUP_ALIASES, w, (w,)), union, wanted)
    return [f for (f, tag) in TEST_FILES if tag in leaves]
end
