# test/wt_cart_guard.jl -- the Cartesian bitwise guard of the FV/DG water transport kernels.
# Included by test/test_water_transport_cyl.jl. `wt_cart_guard()` runs a small walled x-z problem
# through every kernel the cylindrical metric touches (the mass closure from a spline-advected dry
# density, PLM and DG-P2 with the limiter `lim`, a two-moment family with the :limited and :upwind
# face ratios, sedimentation, the implicit vertical diffusion and its energy partner) and returns
# an FNV-1a checksum of the bits of every result. The expected values were recorded on the
# kernels BEFORE the cylindrical metric existed (development 33b7035), so any change of the
# Cartesian arithmetic, by one ulp anywhere, fails the guard.

using Scythe
using Springsteel

function _wtg_fnv(h::UInt64, A)
    for x in A
        b = reinterpret(UInt64, Float64(x))
        for s in 0:8:56
            h = (h ⊻ ((b >> s) & 0xff)) * 0x00000100000001b3
        end
    end
    return h
end

function wt_cart_guard(lim::Symbol = Scythe.WT_DG_LIMITER_DEFAULT)
    WT = Scythe
    CB = Springsteel.CubicBSpline
    Lx = 24000.0; Lz = 9000.0; ncx = 8; ncz = 12
    g = WT.WTGrid(WT.WTAxis(0.0, Lx, ncx), WT.WTAxis(0.0, Lz, ncz))
    mk(L, nc) = CB.Spline1D(CB.SplineParameters(xmin = 0.0, xmax = L, num_cells = nc,
                                                BCL = CB.R1T0, BCR = CB.R1T0))
    sx = mk(Lx, ncx); sz = mk(Lz, ncz)
    X = [g.ax.xg[i] for k in 1:g.nz, i in 1:g.nx]
    Z = [g.az.xg[k] for k in 1:g.nz, i in 1:g.nx]
    u = @. 12.0 * sin(π * X / Lx) * cos(π * Z / Lz)
    w = @. 3.0 * sin(π * Z / Lz) * sin(2π * X / Lx)
    rho0 = @. 1.1 * exp(-Z / 8000.0)
    function sdiv(rho)
        d = zeros(size(rho))
        for k in 1:g.nz
            a = CB.SAtransform(sx, CB.SBtransform(sx, rho[k, :] .* u[k, :]))
            d[k, :] .+= CB.SIxtransform(sx.params, a, sx.mishPoints)
        end
        for i in 1:g.nx
            a = CB.SAtransform(sz, CB.SBtransform(sz, rho[:, i] .* w[:, i]))
            d[:, i] .+= CB.SIxtransform(sz.params, a, sz.mishPoints)
        end
        d
    end
    blob = @. 1e-3 * exp(-((X - 9000.0)^2 + (Z - 4000.0)^2) / 1800.0^2)
    ratio = @. 1e7 * exp(1.5 * sin(X / 3000.0) + Z / 6000.0)
    h = UInt64(0xcbf29ce484222325)
    for (recon, rat) in ((:plm, :limited), (:plm, :upwind), (:dg, :limited), (:upwind, :upwind))
        work = WT.WTWork(g, 3, [WT.WTFamily([1, 2]), WT.WTFamily([3])]; reconstruction = recon,
                         ratio_reconstruction = rat, vertical_diffusion = true, dg_limiter = lim)
        r = copy(rho0)
        U = [copy(blob), blob .* ratio, 0.5 .* blob]
        Gx = zeros(g.nz, g.nx + 1)
        dt = 4.0
        for n in 1:60
            rb = r .- dt .* sdiv(r)
            WT.wt_face_values_x!(Gx, 0.5 .* (r .+ rb) .* u, g)
            copyto!(work.Gx0, Gx)
            ε = WT.wt_mass_closure!(work, r, rb, dt)
            Wq = @. 3.0 + 4.0 * (max(U[1], 0.0) / 1e-3)^0.3
            Wn = 0.7 .* Wq
            c = WT.wt_ssprk3!(U, work, Union{Nothing,Matrix{Float64}}[Wq, Wn, nothing], dt)
            K = [30.0 * exp(-g.az.xg[k] / 1500.0) for k in 1:g.nz, i in 1:g.nx]
            WT.wt_vertical_diffusion!(U, work, K, dt)
            dE = zeros(g.nz, g.nx)
            e = [2.5e6 + 9.81 * g.az.xg[k] for k in 1:g.nz, i in 1:g.nx]
            WT.wt_sed_energy_increment!(dE, work, 1, e, dt)
            WT.wt_diffusion_energy_increment!(dE, work, 1, e, dt)
            h = _wtg_fnv(h, (ε, c, WT.wt_total(U[1], g), WT.wt_total(U[2], g)))
            h = _wtg_fnv(h, work.Gx); h = _wtg_fnv(h, work.Gz); h = _wtg_fnv(h, dE)
            h = _wtg_fnv(h, work.Fsed[1]); h = _wtg_fnv(h, work.Fdif[2])
            for m in 1:3
                h = _wtg_fnv(h, U[m])
            end
            r = rb
        end
    end
    return h
end
