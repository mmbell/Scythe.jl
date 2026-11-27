# test/test_freezing_crystal_mass.jl -- the homogeneous-freezing crystal mass
# (`physical_params[:ice_freezing_crystal_mass]`, default ISHMAEL_M_FLOOR; the PSD design note,
# revision 2, sec:anvil option A2, stage I0).
#
# A frozen cloud droplet becomes one crystal of its own mass, never lighter than the configured
# freezing crystal m_fz: n_dot = min(n_c/tau_hf, m_dot/m_fz). The default is the reader's floor
# crystal, bitwise the code before the parameter; a heavier crystal divides the number where the
# mass bound binds and leaves it where the droplet bound binds; the frozen MASS, the liquid
# back-reactions and the freezing heat do not depend on it. Rain keeps the reader's floor (a
# rain drop's mass is carried, n_r is prognostic).

using Test
using Scythe

@testset "homogeneous-freezing crystal mass (ice_freezing_crystal_mass)" begin
    MF = Scythe.ISHMAEL_M_FLOOR
    T = 273.15 - 36.0; tau = 5.0

    @testset "the parameter: default, explicit, validation" begin
        @test Scythe.ice_freezing_crystal_mass(Dict{Symbol,Float64}()) === MF
        @test Scythe.ice_freezing_crystal_mass(Dict{Symbol,Float64}(:ice_freezing_crystal_mass => 8MF)) === 8MF
        @test_throws ArgumentError Scythe.ice_freezing_crystal_mass(Dict{Symbol,Float64}(:ice_freezing_crystal_mass => 0.5MF))
        @test_throws ArgumentError Scythe.ice_freezing_crystal_mass(Dict{Symbol,Float64}(:ice_freezing_crystal_mass => NaN))
        @test haskey(Scythe.KNOWN_PHYSICAL_KEYS, :ice_freezing_crystal_mass)
    end

    @testset "the config surface: physics.microphysics.ice_freezing_crystal_mass" begin
        mktempdir() do dir
            c0 = Scythe.load_config(set = ["output.dir=$(dir)"])
            _, p0 = Scythe.build_physics(c0)
            @test !haskey(p0, :ice_freezing_crystal_mass)           # default: not written (bitwise)
            c8 = Scythe.load_config(set = ["output.dir=$(dir)", "physics.microphysics.ice_freezing_crystal_mass=2.96e-11"])
            _, p8 = Scythe.build_physics(c8)
            @test p8[:ice_freezing_crystal_mass] == 2.96e-11
            @test Scythe.load_config(Scythe.write_config(c8, joinpath(dir, "fz.toml"))) == c8
        end
    end

    @testset "_ice_homogeneous_rates: default bitwise; the number scales only where the mass bound binds" begin
        nc = 1.0e8 / 0.37                          # 100 cm^-3 at rho_d = 0.37, per kg
        ok_def = true; ok_mass = true; ok_drop = true; ok_m = true; ok_rain = true
        for qc in (1e-7, 1e-5, 1e-4, 2.7e-3, 1e-2), qr in (0.0, 1e-4), nr in (0.0, 1e5)
            h0 = Scythe._ice_homogeneous_rates(T, qc, nc, qr, nr, tau)
            h1 = Scythe._ice_homogeneous_rates(T, qc, nc, qr, nr, tau, MF)
            h8 = Scythe._ice_homogeneous_rates(T, qc, nc, qr, nr, tau, 8MF)
            ok_def &= h0 === h1
            ok_m &= h8.mim === h0.mim && h8.mimr === h0.mimr
            ok_rain &= h8.nimr === h0.nimr
            if qc < nc * MF                      # mass-bound at both
                ok_mass &= isapprox(h8.nim, h0.nim / 8; rtol = 1e-14)
            elseif qc > 8 * nc * MF              # droplet-bound at both
                ok_drop &= h8.nim === h0.nim
            end
        end
        @test ok_def
        @test ok_mass
        @test ok_drop
        @test ok_m
        @test ok_rain
    end

    # one column of the ice source routine at -36 C: cloud only (mass-bound, mixed, droplet-bound)
    make_S(n) = NamedTuple{Scythe.MC_SCRATCH_SLOTS}(ntuple(_ -> zeros(Float64, n), length(Scythe.MC_SCRATCH_SLOTS)))
    tab = Scythe.load_ishmael_tables_or_error()
    function column(m_fz)
        S = make_S(3)
        rd = 0.37; p = 26000.0
        for (k, rc) in enumerate((1.0e-5, 1.0e-3, 5.0e-3))
            S.Tk[k] = T; S.p[k] = p; S.p_hPa[k] = p / 100; S.rho_d[k] = rd
            rvs = Scythe.rho_v_sat(T, p / 100)
            S.rho_vs[k] = rvs; S.rho_v[k] = rvs; S.Q_ss[k] = 0.0; S.rho_c[k] = rc
            S.Q_s[k] = Scythe.Q_s_energy(T, p, rd, rvs / rd, rc / rd, 0.0)
            S.Q_s_i[k] = Scythe.Q_s_energy_ice(T, p, rd, rvs / rd, rc / rd, 0.0)
            S.f_cloud[k] = 1.0; S.f_rain[k] = 1.0; S.f_nrain[k] = 1.0
        end
        kw = m_fz === nothing ? (;) : (; m_fz)
        Scythe.mc_ice_sources!(S, tab, 0.15, 100.0, true, true, false, true, true, true, true, true,
                               true, true, tau, 1.0, 5.0, zeros(1, 0), 1;
                               agg_shape_trans = false, agg_shape_mu_a = 1e-16, agg_shape_mu_c = 1e-16, kw...)
        return S
    end

    @testset "mc_ice_sources!: default bitwise; mass, heat and liquid back-reactions unchanged; number scaled" begin
        S0 = column(nothing); S1 = column(MF); S2 = column(2MF); S8 = column(8MF)
        names = Scythe.MC_SCRATCH_SLOTS
        @test all(getfield(S0, n) == getfield(S1, n) for n in names)
        for n in (:ICE_C, :ICE_R, :FRZ_NET, :SRC_i1q, :SRC_i2q, :SRC_i3q)
            @test getfield(S8, n) == getfield(S0, n)
        end
        # the freezing species gets the number; level 1 mass-bound at both, level 3 droplet-bound at both
        # (the column also carries a number source that does not depend on m_fz -- the DeMott
        # activation at water saturation -- so the scaling is tested as N(m) = c + K/m)
        N0 = S0.SRC_i1n .+ S0.SRC_i2n; N2 = S2.SRC_i1n .+ S2.SRC_i2n; N8 = S8.SRC_i1n .+ S8.SRC_i2n
        @test isapprox((N0[1] - N2[1]) / (N0[1] - N8[1]), (1 - 1 / 2) / (1 - 1 / 8); rtol = 1e-10)
        @test N8[1] < N0[1] / 7
        @test isapprox(N8[3], N0[3]; rtol = 1e-12)
        @test N0[2] > N8[2] > N0[2] / 8           # droplet-bound at 1x, mass-bound at 8x
    end

    @testset "a heavier freezing crystal is a fixed point of var_check" begin
        ok = true
        for mfac in (1.0, 8.0, 27.0), q in (1e-6, 1e-4)
            m = mfac * MF; n = q / m
            v = Scythe._ice_nucleation_volume(q, n)          # the a = c volume moments of new spheres
            e = Scythe._ice_effective(q, n, v, v, 1; mass_axes = true)
            ok &= isapprox(e.ni, n; rtol = 1e-10)
        end
        @test ok
    end
end
