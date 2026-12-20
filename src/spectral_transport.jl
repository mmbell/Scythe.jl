# The spectral transport of a tiled patch: how the tile workers of one patch group exchange the
# patch spectral state every step (`ExecutionEnv.spectral_transport`, src/run_driver.jl).
#
# :shared  -- the patch B-array is ONE SharedArray mapped into every tile worker (one host). Each
#             tile writes its rows and adds its neighbour's halo into it; the loop master adds the
#             last halo; every worker then solves the whole patch (Springsteel's 3-arg
#             `splineTransform!(shared, patch, tile)`) and keeps its tile's window.
# :remote  -- the same model, bitwise, across hosts: every worker keeps its own process-local
#             SharedArray (Springsteel's methods take a SharedArray), the loop master gathers each
#             tile's rows into its own copy by remote calls, and then
#               reference (B1): ships the merged B-array to every worker, which solves it exactly
#                               as under :shared;
#               lean      (B2): solves the patch ONCE and ships each worker only its tile's
#                               window of the A-coefficients (`tile_window_rows`).
#             The patch-level FV water arrays (`FVWShared`) are moved the same way: each worker
#             holds its tile's window (rows 1:n, `fvw_rowstart = 1`), the loop master the patch.

"""
    check_spectral_transport_model(model, transport)

Refuse a resolved spectral transport the model cannot run under (called by `run_model` /
`run_nested_patch` and `integrate_model` before anything is set up).
"""
function check_spectral_transport_model(model, transport::Symbol)
    transport in (:shared, :remote, :remote_reference) || throw(ArgumentError(
        "spectral transport :$(transport) is not a resolved transport (:shared, :remote or " *
        ":remote_reference; :auto is resolved by integrate_model from the worker hosts)"))
    transport === :shared && return nothing
    error("the remote spectral transport is not built yet")
end
