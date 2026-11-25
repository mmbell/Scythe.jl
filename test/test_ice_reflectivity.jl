# test/test_ice_reflectivity.jl -- the ISHMAEL ice term of the output reflectivity
# (`ice_reflectivity_Z`, `reflectivity_2m` = rain + cloud + ice, `reflectivity_ice`;
# src/netcdf_output.jl).
#
# Rayleigh, mass-squared form, Z_e = (|K_i|^2/|K_w|^2) (6/(pi rho_i))^2 int m^2 N da, in
# closed form over each species' nu = 4 gamma distribution in the a-axis, read at the
# population the microphysics reads (`_ice_effective`, the carried-number population gate).
#
# Each property is asserted ONCE over a sweep (count the failures, `@test nbad == 0`).

using Test
using Scythe
using Springsteel
using SparseArrays
using NCDatasets
using SpecialFunctions: gamma
using Springsteel: PeriodicBC, NeumannBC, DirichletBC

@testset "ice reflectivity (Rayleigh, mass-squared)" begin

    NU = Scythe.ISHMAEL_NU
    AO = Scythe.ISHMAEL_AO
    F43PI = Scythe.ISHMAEL_FOURTHIRDSPI
    KFAC = Scythe.REFL_K2_ICE / Scythe.REFL_K2_WATER
    RHO_I = Scythe.REFL_RHO_ICE

    # The species moments [per m^3] of a population of `N` [m^-3] spheroids gamma-distributed
    # in a (shape nu, scale a_n), habit delta*, bulk density rhobar: the model's carried
    # densities (TeX Eq. ice_moments: a_i = n a_n^2 c_n, c_i = n a_n c_n^2, no gamma factor;
    # the mass carries Gamma(nu+2+delta*)/Gamma(nu)).
    function moments(N, an, ds, rb)
        cn = AO^(1.0 - ds) * an^ds
        rho = N * rb * F43PI * AO^(1.0 - ds) * an^(2.0 + ds) * gamma(NU + 2.0 + ds) / gamma(NU)
        return (rho, N, N * an^2 * cn, N * an * cn^2)
    end

    # The same population's int m(a)^2 n(a) da by trapezoid quadrature in x = a/a_n, from the
    # particle mass m(a) = rhobar (4/3)pi a^2 c(a), c = a_o^(1-delta*) a^delta*, and the
    # number density n(a) = N x^(nu-1) e^(-x) / (Gamma(nu) a_n): independent of the closed
    # form and of every Scythe function.
    function Z_quad(N, an, ds, rb; xmax = 150.0, np = 60_001)
        h = xmax / (np - 1)
        s = 0.0
        for j in 0:(np - 1)
            x = j * h
            a = x * an
            m = rb * F43PI * AO^(1.0 - ds) * a^(2.0 + ds)
            f = m^2 * x^(NU - 1.0) * exp(-x) / gamma(NU)
            s += (j == 0 || j == np - 1) ? 0.5 * f : f
        end
        return KFAC * (6.0 / (pi * RHO_I))^2 * N * s * h
    end

    # Admissible populations: inside var_check's bounds, so no clamp re-derives them and the
    # population read back is the one written (axes above the 2 um floor band, below the
    # 1 mm cap, rni above 2 um, and both volume moments above the host loop's 1e-12 per kg
    # "too small to define a shape" threshold at every dry-air density used below).
    function admissible(N, an, ds, rb)
        cn = AO^(1.0 - ds) * an^ds
        rni = cbrt(an^2 * cn * gamma(NU + 2.0 + ds) / gamma(NU))
        return an > 2.5e-6 && cn > 2.5e-6 && max(an, cn) < 9.0e-4 && rni > 2.5e-6 &&
               min(N * an^2 * cn, N * an * cn^2) > 2.0e-11
    end
    SWEEP = [(N, an, ds, rb) for N in (1.0e2, 3.0e4, 1.0e7),
                                 an in (4.0e-6, 1.5e-5, 6.0e-5, 2.0e-4, 4.5e-4),
                                 ds in (0.6, 0.8, 1.0, 1.15, 1.28),
                                 rb in (60.0, 200.0, 500.0, 900.0)
             if admissible(N, an, ds, rb)]
    RHO_D = 0.6

    @testset "closed form equals quadrature of the distribution" begin
        @test length(SWEEP) > 100
        nbad = 0
        for (N, an, ds, rb) in SWEEP
            (rho, n, a, c) = moments(N, an, ds, rb)
            Z = Scythe.ice_species_reflectivity_Z(rho, n, a, c, RHO_D, 1)
            isapprox(Z, Z_quad(N, an, ds, rb); rtol = 1.0e-8) || (nbad += 1)
        end
        @test nbad == 0
    end

    @testset "solid spheres: the classical sixth moment of the diameter" begin
        # delta* = 1, rhobar = rho_i: m = rho_i (pi/6) D^3, so Z_e = (|K_i|^2/|K_w|^2) int N D^6
        # with D = 2a, i.e. 64 N a_n^6 Gamma(nu+6)/Gamma(nu). (The only difference is the
        # scheme's single-precision PI in its 4/3 pi, a 2e-9 relative factor.)
        nbad = 0; ntry = 0
        for N in (1.0e2, 1.0e5), an in (5.0e-6, 3.0e-5, 1.5e-4, 3.0e-4)
            (rho, n, a, c) = moments(N, an, 1.0, RHO_I)
            Z = Scythe.ice_species_reflectivity_Z(rho, n, a, c, RHO_D, 2)
            ntry += 1
            isapprox(Z, KFAC * 64.0 * N * an^6 * gamma(NU + 6.0) / gamma(NU); rtol = 1.0e-7) ||
                (nbad += 1)
        end
        @test ntry == 8 && nbad == 0
    end

    @testset "it is the ISHMAEL Fortran's vtrzi1, at rho_i in place of its 900" begin
        # module_mp_jensen_ishmael.F line 2796: 0.176/0.93 (6/PI)^2 (fourthirdspi rhobar
        # a_o^(1-delta*) / 2^(2+delta*))^2 rhoair/900^2 n (2 a_n)^(2(2+delta*))
        # Gamma(nu+2(2+delta*))/Gamma(nu), n per kg.
        nbad = 0
        for (N, an, ds, rb) in SWEEP
            (rho, n, a, c) = moments(N, an, ds, rb)
            Z = Scythe.ice_species_reflectivity_Z(rho, n, a, c, RHO_D, 1)
            b = 2.0 + ds
            zf = 0.176 / 0.93 * (6.0 / Scythe.ISHMAEL_PI)^2 *
                 (F43PI * rb * AO^(1.0 - ds) / 2.0^b)^2 * RHO_D / 900.0^2 * (N / RHO_D) *
                 (2.0 * an)^(2.0 * b) * gamma(NU + 2.0 * b) / gamma(NU)
            isapprox(Z, zf * (900.0 / RHO_I)^2 * (Scythe.ISHMAEL_PI / pi)^2; rtol = 1.0e-9) ||
                (nbad += 1)
        end
        @test nbad == 0
    end

    @testset "no population, no echo: zero or negative number, or no mass" begin
        nbad = 0; ntry = 0
        for rho in (1.0e-9, 1.0e-6, 1.0e-3, 3.0e-3), n in (0.0, -1.0, -1.0e4, -0.0),
            k in 1:3, a in (0.0, 1.0e-12, 1.0e-9), c in (0.0, 1.0e-12, 1.0e-9)
            ntry += 1
            Scythe.ice_species_reflectivity_Z(rho, n, a, c, RHO_D, k) === 0.0 || (nbad += 1)
        end
        # ...and number without mass (zero, negative, or at/below the scheme's QSMALL).
        for rho in (0.0, -1.0e-6, -1.0e-3, 0.5 * Scythe.ISHMAEL_QSMALL * RHO_D,
                    Scythe.ISHMAEL_QSMALL * RHO_D),
            n in (1.0, 1.0e4, 1.0e7), k in 1:3
            ntry += 1
            Scythe.ice_species_reflectivity_Z(rho, n, 1.0e-9, 1.0e-9, RHO_D, k) === 0.0 ||
                (nbad += 1)
        end
        @test ntry == 477 && nbad == 0
    end

    @testset "the population is the microphysics' own (_ice_effective, its floors)" begin
        # Live points, including the 2 um axis floor (volume moments in a refit lobe), the
        # small-ice and 1 mm limits that re-derive the number: Z is the closed form of the
        # tuple `_ice_effective` hands the rates, in both `mass_axes` modes.
        cases = [(1.0e-3, 1.0e4, 0.0, 0.0), (1.0e-5, 1.0e2, 0.0, 0.0),
                 (1.0e-6, 1.0e7, 1.0e-13, 1.0e-13), (2.0e-3, 0.5, 1.0e-9, 1.0e-9),
                 (1.0e-4, 1.0e3, 1.0e-10, 0.0), (1.0e-4, 1.0e3, 0.0, 1.0e-10),
                 moments(3.0e4, 6.0e-5, 1.0, 300.0)]
        nbad = 0; ntry = 0
        for (rho, n, a, c) in cases, k in 1:3, mc in (true, false)
            ntry += 1
            eff = Scythe._ice_effective(rho / RHO_D, n / RHO_D, a / RHO_D, c / RHO_D, k;
                                        mass_axes = mc)
            b = eff.betam
            Zx = KFAC * (6.0 / (pi * RHO_I))^2 * (eff.ni * RHO_D) *
                 (eff.rhobar * eff.alphv * eff.ani^b)^2 * gamma(NU + 2.0 * b) / gamma(NU)
            Z = Scythe.ice_species_reflectivity_Z(rho, n, a, c, RHO_D, k; mass_axes = mc)
            (Z > 0.0 && isapprox(Z, Zx; rtol = 1.0e-12)) || (nbad += 1)
        end
        @test ntry == 42 && nbad == 0
        # The option is honoured: at the axis floor the verbatim tuple holds less mass.
        @test Scythe.ice_species_reflectivity_Z(1.0e-3, 1.0e4, 0.0, 0.0, RHO_D, 1;
                                                mass_axes = false) <
              Scythe.ice_species_reflectivity_Z(1.0e-3, 1.0e4, 0.0, 0.0, RHO_D, 1)
    end

    @testset "units: Z per m^3 is independent of the dry-air density the moments are read per" begin
        # The rates read mixing ratios (per kg dry air); the file holds densities. The
        # division and the multiplication back must cancel: Z [m^6 m^-3] depends only on the
        # densities.
        nbad = 0
        for (N, an, ds, rb) in SWEEP, rd in (0.1, 0.45, 1.2)
            (rho, n, a, c) = moments(N, an, ds, rb)
            isapprox(Scythe.ice_species_reflectivity_Z(rho, n, a, c, rd, 1),
                     Scythe.ice_species_reflectivity_Z(rho, n, a, c, RHO_D, 1);
                     rtol = 1.0e-9) || (nbad += 1)
        end
        @test nbad == 0
        # m^6 m^-3 -> mm^6 m^-3 -> dBZ: 1 mm^6 m^-3 is 0 dBZ.
        @test Scythe._dBZ_floored(1.0e-18) == 0.0
    end

    @testset "additivity in linear Z: species sum, and rain + cloud + ice" begin
        nbad = 0; ntry = 0
        for i in 1:3:length(SWEEP), j in 2:5:length(SWEEP), k in (1, 17, 40)
            s1 = moments(SWEEP[i]...); s2 = moments(SWEEP[j]...)
            s3 = moments(SWEEP[min(k, length(SWEEP))]...)
            Zs = Scythe.ice_species_reflectivity_Z(s1..., RHO_D, 1) +
                 Scythe.ice_species_reflectivity_Z(s2..., RHO_D, 2) +
                 Scythe.ice_species_reflectivity_Z(s3..., RHO_D, 3)
            Zt = Scythe.ice_reflectivity_Z(s1..., s2..., s3..., RHO_D)
            ntry += 1
            Zt == Zs || (nbad += 1)
            # reflectivity_dBZ_2m with the ice term is the dBZ of the linear sum.
            for (rr, nr, rc) in ((1.0e-3, 1.0e3, 0.0), (1.0e-4, 1.0e4, 5.0e-4), (0.0, 0.0, 0.0))
                ntry += 1
                d0 = Scythe.reflectivity_dBZ_2m(rc, rr, nr, RHO_D, 1.0e8)
                Zr = isnan(d0) ? 0.0 : 10.0^(d0 / 10.0) * 1.0e-18
                d1 = Scythe.reflectivity_dBZ_2m(rc, rr, nr, RHO_D, 1.0e8, Zt)
                isapprox(d1, 10.0 * log10(1.0e18 * (Zr + Zt)); atol = 1.0e-9) || (nbad += 1)
            end
        end
        @test ntry > 100 && nbad == 0
        # With no ice term the six-argument form is the five-argument form, bitwise.
        nbad = 0
        for rc in (0.0, 1.0e-4), rr in (0.0, 1.0e-6, 1.0e-3), nr in (0.0, 1.0e3, 1.0e6)
            isequal(Scythe.reflectivity_dBZ_2m(rc, rr, nr, RHO_D, 1.0e8, 0.0),
                    Scythe.reflectivity_dBZ_2m(rc, rr, nr, RHO_D, 1.0e8)) || (nbad += 1)
        end
        @test nbad == 0
    end

    # ── mc_derived_fields ───────────────────────────────────────────────────────
    zp(nk) = zeros(Float64, nk)
    flat_ref(z) = Scythe.RegularReferenceProfiles(collect(z), zp(length(z)), zp(length(z)),
        zp(length(z)), zp(length(z)), zp(length(z)), zp(length(z)), zp(length(z)),
        zp(length(z)))
    IMU = (1.0e-12, 1.0e-2, 1.0e-16, 1.0e-16)
    cfg(ice; axis_mc = true) = Scythe.DerivedConfig(:none, 1.0e-7, :none, 1.0e-7, :none, 1.0,
        :none, IMU, 2, ice, false, 8.0e6, 100.0, "test", false, :eos, :none,
        Scythe.VAPOR_MU_DEFAULT, :none, Scythe.TKE_MU_DEFAULT, false, :mp, axis_mc)
    function slots_with(z; ice = nothing)
        n_i = 3; n_k = length(z)
        m(f) = [f(i, z[k]) for i in 1:n_i, k in 1:n_k]
        rho_d = m((i, zz) -> 1.15 * exp(-zz / 8500.0))
        s = (; p = m((i, zz) -> 1.0e5 * exp(-zz / 8000.0)), rho_d,
               E_t = m((i, zz) -> 1.15 * exp(-zz / 8500.0) * (718.0 * 290.0 + 9.81 * zz)),
               Q_ss = zeros(n_i, n_k), rho_v = zeros(n_i, n_k), u = zeros(n_i, n_k),
               w = zeros(n_i, n_k), rain = m((i, zz) -> i == 1 ? 1.0e-3 : 0.0),
               cloud = m((i, zz) -> i == 2 ? 2.0e-4 : 0.0),
               n_r = m((i, zz) -> i == 1 ? 3.0e3 : 0.0))
        return ice === nothing ? s : merge(s, (; ice))
    end

    @testset "derived fields: reflectivity_2m is rain + cloud + ice; ice off is bitwise" begin
        z = collect(0.0:500.0:4000.0); nk = length(z); ref = flat_ref(z)
        s0 = slots_with(z)
        d_off = Scythe.mc_derived_fields(z, s0, ref, cfg(false))
        # Ice off: the field is today's, bitwise, and there is no ice field.
        @test isequal(d_off.reflectivity_2m,
                      Scythe.reflectivity_dBZ_2m.(d_off.rho_c, d_off.rho_r, d_off.n_r,
                                                  d_off.rho_d, 1.0e8))
        @test !haskey(d_off, :reflectivity_ice)
        # Ice on but no ice anywhere: every field of the ice-off file, bitwise, and an
        # all-NaN (no echo) ice field.
        zer = ntuple(_ -> zeros(3, nk), 12)
        d_z = Scythe.mc_derived_fields(z, slots_with(z; ice = zer), ref, cfg(true))
        @test isequal(d_z.reflectivity_2m, d_off.reflectivity_2m)
        @test all(isnan, d_z.reflectivity_ice)
        # Ice on: species 1 everywhere in column 3 (no rain or cloud there), species 2 in
        # column 1 (under the rain), species 3 number-less (mass only) in column 2.
        ice = [zeros(3, nk) for _ in 1:12]
        p1 = moments(2.0e4, 8.0e-5, 1.0, 250.0); p2 = moments(5.0e3, 1.2e-4, 1.2, 150.0)
        for j in 1:4
            ice[j][3, :] .= p1[j]; ice[4 + j][1, :] .= p2[j]
        end
        ice[9][2, :] .= 1.0e-3                       # aggregate mass, no number
        d = Scythe.mc_derived_fields(z, slots_with(z; ice = Tuple(ice)), ref, cfg(true))
        Zi = Scythe.ice_reflectivity_Z.(ice..., d.rho_d)
        nbad = 0
        for i in 1:3, k in 1:nk
            # The ice-only field is the ice term's dBZ; the total is the dBZ of the linear
            # sum of the ice-off total and the ice term.
            isequal(d.reflectivity_ice[i, k], Scythe._dBZ_floored(Zi[i, k])) || (nbad += 1)
            Z0 = isnan(d_off.reflectivity_2m[i, k]) ? 0.0 :
                 10.0^(d_off.reflectivity_2m[i, k] / 10.0) * 1.0e-18
            isapprox(d.reflectivity_2m[i, k], 10.0 * log10(1.0e18 * (Z0 + Zi[i, k]));
                     atol = 1.0e-9) || (nbad += 1)
        end
        @test nbad == 0
        @test all(isfinite, d.reflectivity_ice[3, :]) && all(isfinite, d.reflectivity_ice[1, :])
        # The number-less aggregate column has no ice echo; its total is the cloud's.
        @test all(isnan, d.reflectivity_ice[2, :])
        @test isequal(d.reflectivity_2m[2, :], d_off.reflectivity_2m[2, :])
        # The fixed-N0 `reflectivity` is the rain/cloud product it always was.
        @test isequal(d.reflectivity, d_off.reflectivity)
        # The derived layer honours options[:ice_axis_mass_consistent] like the rates.
        ice_f = [zeros(3, nk) for _ in 1:12]
        ice_f[1][3, :] .= 1.0e-3; ice_f[2][3, :] .= 1.0e4      # volume moments lost
        dt = Scythe.mc_derived_fields(z, slots_with(z; ice = Tuple(ice_f)), ref, cfg(true))
        df = Scythe.mc_derived_fields(z, slots_with(z; ice = Tuple(ice_f)), ref,
                                      cfg(true; axis_mc = false))
        # (the verbatim 2 um crystals hold (r_n/2 um)^3 too little mass: below the echo floor)
        rt = dt.reflectivity_ice[3, :]; rf = df.reflectivity_ice[3, :]
        @test all(isfinite, rt) && all(isnan.(rf) .| (rt .> rf))
        # The pre-axis-option 22-field DerivedConfig defaults to the model's default (true).
        c22 = Scythe.DerivedConfig(:none, 1.0e-7, :none, 1.0e-7, :none, 1.0, :none, IMU, 2,
            true, false, 8.0e6, 100.0, "test", false, :eos, :none, Scythe.VAPOR_MU_DEFAULT,
            :none, Scythe.TKE_MU_DEFAULT, false, :mp)
        @test c22.ice_axis_mc === true
    end

    @testset "writer: reflectivity_ice and the total are in the file with ice on" begin
        SPAN = 8.0e3; ZTOP = 10.0e3
        mktempdir() do tmpdir
            o = Dict{Symbol,Any}(:semiimplicit => true, :exact_reference_state => true,
                                 :precipitation => true, :vertical_mixing => false,
                                 :condensate_transform => :bhyp, :rain_transform => :bhyp,
                                 :rain_moments => 2, :rain_number_transform => :bhyp,
                                 :ice_microphysics => :ishmael, :ice_transform => :bhyp)
            varnames = Scythe.mc_var_names(o)
            vars = Dict(v => i for (i, v) in enumerate(varnames))
            side_bc = Dict{String,Any}(v => PeriodicBC() for v in varnames)
            wall_bc = merge(Dict{String,Any}(v => NeumannBC() for v in varnames),
                            Dict{String,Any}("w" => DirichletBC()))
            gp = GridParameters(geometry = "RiRk", iMin = 0.0, iMax = SPAN, num_cells_i = 4,
                kMin = 0.0, kMax = ZTOP, num_cells_k = 20, BCL = side_bc, BCR = side_bc,
                BCB = wall_bc, BCT = wall_bc, vars = vars, l_q = Dict("default" => 2.0))
            ref_file = joinpath(tmpdir, "ir.ref")
            ppd = Dict{Symbol,Float64}(:Khdiff => 0.0, :Kvdiff => 0.0, :Kvdiff_heat => 0.0,
                :Kvdiff_water => 0.0, :Kv_mudiff => 0.0, :tau_qss => 10.0, :alpha => 0.0,
                :z_damp => 20.0e3, :f => 0.0, :N_r => 1.0e-3)
            model = ModelParameters(ts = 0.5, integration_time = 10.0, output_interval = 10.0,
                output_dir = tmpdir, equation_set = "moist_compressible_XZ",
                ref_state_file = ref_file, grid_params = gp, physical_params = ppd, options = o)
            gp = model.grid_params
            patch = createGrid(gp)
            pts = Scythe.getGridpoints(patch)
            zc = pts[1:gp.kDim, end]
            Tk = @. 300.0 - 0.0065 * zc
            p_Pa = @. 100000.0 * exp(-zc / 8000.0)
            rho_v = 0.8 .* Scythe.rho_v_sat.(Tk, p_Pa ./ 100.0)
            rho_d = (p_Pa .- (Scythe.Rv .* Tk .* rho_v)) ./ (Scythe.Rd .* Tk)
            Scythe.write_exact_ref_mc(ref_file, zc, p_Pa, rho_d, rho_v, zeros(length(zc)))
            patch.physical .= 0.0
            ii = Scythe.mc_ice_slot_indices(gp.vars)
            M = Scythe.MC_ICE_MU_DEFAULTS
            for i in 1:size(patch.physical, 1)
                z = pts[i, end]; g = exp(-((z - 7000.0) / 800.0)^2)
                (rho, n, a, c) = moments(1.0e4 * g + 1.0, 6.0e-5, 1.0, 300.0)
                patch.physical[i, ii[1], 1] = Scythe.total_slot(rho * g, :bhyp, M[1])
                patch.physical[i, ii[2], 1] = Scythe.total_slot(n, :bhyp, M[2])
                patch.physical[i, ii[3], 1] = Scythe.total_slot(a, :bhyp, M[3])
                patch.physical[i, ii[4], 1] = Scythe.total_slot(c, :bhyp, M[4])
            end
            spectralTransform!(patch)
            gridTransform!(patch)
            @test Scythe.derived_config(model).ice_axis_mc === true
            Scythe.write_output(patch, model, 0.0)
            NCDataset(joinpath(model.output_dir, "0.0.nc"), "r") do ds
                ok = haskey(ds, "reflectivity_ice") && haskey(ds, "reflectivity_2m")
                @test ok
                if ok
                    @test ds["reflectivity_ice"].attrib["units"] == "dBZ"
                    @test occursin("ice", ds["reflectivity_2m"].attrib["long_name"])
                    ri = Float64.(coalesce.(Array(ds["reflectivity_ice"])[1, :, :], NaN))
                    r2 = Float64.(coalesce.(Array(ds["reflectivity_2m"])[1, :, :], NaN))
                    @test count(isfinite, ri) > 0
                    # No rain or cloud in this state: the total IS the ice term.
                    @test isequal(ri, r2)
                end
            end
        end
    end
end
