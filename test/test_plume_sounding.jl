using Test
using Scythe
using Springsteel

# Zero-buoyancy entraining-plume sounding (src/plume_sounding.jl, `[reference_state]
# source = "entraining_plume"`). One assertion per PROPERTY over a parameter sweep: each
# property counts its failures and asserts the count is zero.
#
# Sources: Singh & O'Gorman (2013, GRL) main text eqs. (1)-(4) and SI §S2 eqs. (1)-(2);
# Romps (2021, JAS 78) appendix eqs. (A6), (A10), (A11), (A28), (A29), (A33) restating the
# Romps (2014) RCE relative humidity.

const S = Scythe
const PLUME_SWEEP = [(ε, fo) for ε in (0.0, 0.05e-3, 0.1e-3, 0.2e-3, 0.4e-3)
                             for fo in (:pseudo, :reversible)]
plume_prm(ε, fo; kw...) = S.EntrainingPlumeSounding(; entrainment_rate = ε, fallout = fo, kw...)

@testset "Entraining-plume sounding" begin

    @testset "Romps (2021) RH: Fig. 2 values and the (A6)/(A11) identity" begin
        # Romps (2021) Fig. 2: T = 300 K, p = 100 kPa, ε = δ = 0.5 km⁻¹ -> RH_RCE ≈ 0.69 and
        # Γ ≈ 5.8 K/km (read off the figure; the model's own L_v(T), Buck q*).
        rh = S.romps_relative_humidity(300.0, 1.0e5, 0.5e-3, 0.5e-3)
        Γ = 1000.0 * S.romps_lapse_rate(300.0, 1.0e5, 0.5e-3, rh)
        @test abs(rh - 0.69) < 0.02
        @test abs(Γ - 5.8) < 0.2
        # Over a sweep, RH solves RH = δ/(δ + γ) with γ = A - B RH ((A6) with r = 1, (A11)),
        # lies in [0, 1], and ε = 0 gives δ/(δ + A).
        nbad = 0
        for T in 200.0:10.0:305.0, p in (2.0e4, 5.0e4, 1.0e5), ε in (0.0, 0.1e-3, 1.0e-3),
            δ in (0.0, 0.2e-3, 1.0e-3, 3.0e-3)
            r = S.romps_relative_humidity(T, p, ε, δ)
            A, B = S.romps_coefficients(T, p, ε)
            ok = 0.0 <= r <= 1.0 && isapprox(r, δ / (δ + A - B * r); rtol = 1e-10, atol = 1e-14)
            ε == 0.0 && (ok &= isapprox(r, δ / (δ + A); rtol = 1e-12, atol = 1e-14))
            nbad += !ok
        end
        @test nbad == 0
    end

    sounds = Dict(k => S.plume_sounding(plume_prm(k...)) for k in PLUME_SWEEP)

    @testset "hydrostatic balance" begin
        # dp/dz = -g ρ between every pair of levels (trapezoidal ρ), relative to g ρ.
        nbad = 0
        for (k, s) in sounds
            dz = s.z[2] - s.z[1]
            for i in 1:length(s.z)-1
                r = abs((s.p[i+1] - s.p[i]) / dz + Springsteel.Thermodynamics.gravity *
                        0.5 * (s.rho[i] + s.rho[i+1])) / (Springsteel.Thermodynamics.gravity * s.rho[i])
                nbad += r > 1.0e-4
            end
        end
        @test nbad == 0
    end

    @testset "zero buoyancy against the entraining plume" begin
        # Density temperatures recomputed from the fields: T_ρ = T (1 - q_t + q_v/ε_R);
        # the environment carries no condensate, the pseudo plume none after fallout.
        ϵR = Springsteel.Thermodynamics.Eps
        nbad = 0
        for ((ε, fo), s) in sounds, i in eachindex(s.z)
            (s.z[i] > s.z_bl && s.z[i] < s.z_tropopause) || continue
            Tρe = s.T[i] * (1.0 - s.q_v[i] + s.q_v[i] / ϵR)
            qt = fo === :pseudo ? s.q_v_plume[i] : s.q_t_plume[i]
            Tρp = s.T_plume[i] * (1.0 - qt + s.q_v_plume[i] / ϵR)
            nbad += abs(Tρe - Tρp) > 1.0e-8
        end
        @test nbad == 0
    end

    @testset "ε → 0: the plume is the model's reversible moist adiabat" begin
        # With no entrainment the reversible plume conserves the model's reversible θ_e
        # (Scythe.reversible_theta_e_pT, Emanuel 1994 eq. 4.5.11) from the LCL to 14 km or the
        # tropopause (above it the environment is no longer at zero buoyancy with the plume).
        nbad = 0
        for T0 in (296.0, 300.0, 303.0), rh0 in (0.75, 0.83, 0.9)
            prm = plume_prm(0.0, :reversible; surface_temperature = T0,
                            surface_relative_humidity = rh0, boundary_layer_depth = 100.0)
            s = S.plume_sounding(prm; z_top = 16.0e3)
            th = [S.reversible_theta_e_pT(s.p[i] / 100.0, s.T_plume[i],
                                          s.q_v_plume[i] / (1.0 - s.q_t_plume[i]),
                                          (s.q_t_plume[i] - s.q_v_plume[i]) / (1.0 - s.q_t_plume[i]))
                  for i in eachindex(s.z)
                  if s.z_lcl < s.z[i] < 14.0e3 && !(s.z[i] >= s.z_tropopause)]
            nbad += maximum(th) - minimum(th) > 0.05
        end
        @test nbad == 0
    end

    @testset "undilute CAPE: zero at ε = 0, increasing in ε, plausible at the default" begin
        es = [0.0, 0.025e-3, 0.05e-3, 0.1e-3, 0.15e-3, 0.2e-3, 0.3e-3, 0.4e-3]
        for ml in (0.0, 500.0)
            capes = [S.parcel_cape(s.z, s.p, s.T, s.q_v; mixed_layer_depth = ml).cape
                     for s in (S.plume_sounding(plume_prm(e, :pseudo)) for e in es)]
            nbad = (capes[1] > 5.0) + sum(diff(capes) .<= 0.0)
            @test nbad == 0
        end
        s = S.plume_sounding(S.EntrainingPlumeSounding())
        c = S.parcel_cape(s.z, s.p, s.T, s.q_v)
        @test 800.0 < c.cape < 1600.0
    end

    @testset "relative humidity in (0, 1] and equal to the analytic value" begin
        nbad = 0
        for ((ε, fo), s) in sounds
            prm = plume_prm(ε, fo)
            for i in eachindex(s.z)
                nbad += !(0.0 < s.rh[i] <= 1.0)
                z = s.z[i]
                (z >= s.z_bl + prm.transition_depth && z < s.z_tropopause) || continue
                r = S.romps_relative_humidity(s.T[i], s.p[i], s.eps[i], s.delta[i])
                if s.T[i] < 273.15        # the ice-saturation cap, where it binds
                    r = min(r, prm.ice_saturation_cap * S._ps_esi(s.T[i], s.p[i]) /
                               S._ps_esl(s.T[i], s.p[i]))
                end
                nbad += abs(s.rh[i] - r) > 1.0e-9
            end
        end
        @test nbad == 0
    end

    @testset ".ref round trip" begin
        # The written file, read back as the model reads it (linear θ, r_v; re-integrated
        # hydrostatically), reproduces the profile to the 50 m output spacing's accuracy.
        nbad = 0
        mktempdir() do d
            for ε in (0.0, 0.1e-3, 0.3e-3)
                prm = plume_prm(ε, :pseudo)
                f = S.write_plume_sounding(joinpath(d, "p.ref"), prm)
                s = S.plume_sounding(prm)
                r = S.read_sounding_profile(f; z_top = 25.0e3)
                n = length(r.z)
                nbad += maximum(abs.(r.T .- s.T[1:n])) > 0.15
                nbad += maximum(abs.(r.r_v .- s.r_v[1:n]) ./ s.r_v[1:n]) > 0.03
                nbad += maximum(abs.(r.p .- s.p[1:n])) > 1.0
            end
        end
        @test nbad == 0
    end

    @testset "boundary layer must stay below the LCL" begin
        @test_throws ErrorException S.plume_sounding(S.EntrainingPlumeSounding(boundary_layer_depth = 2000.0))
    end

    @testset "config: file-sourced configs unchanged, plume source round-trips" begin
        cfg = Scythe.RunConfig()
        @test cfg.reference_state.source === :file
        @test Scythe.reference_sounding_path(cfg) === cfg.reference_state.sounding
        # The canonical text of a file-sourced config carries exactly the four keys it had
        # before the plume option existed (so config_hash is unchanged).
        nbad = 0
        for case in ("ocean_warm_bubble", "ocean_2D_rce", "tc_axisym")
            f = joinpath(pkgdir(Scythe), "simulations", case, "scythe_config.toml")
            isfile(f) || continue
            c = Scythe.load_config(f)
            nbad += c.reference_state.source !== :file
            nbad += Set(keys(Scythe.to_dict(c)["reference_state"])) !=
                    Set(["sounding", "exact", "consistent_qss", "hydrostatic"])
            nbad += occursin("entraining_plume", Scythe.canonical_toml(c))
        end
        @test nbad == 0
        @test_throws ErrorException Scythe.RunConfig(reference_state = Scythe.ReferenceStateSection(source = :plume))
        mktempdir() do d
            pc = Scythe.RunConfig(output = Scythe.OutputSection(dir = d),
                           reference_state = Scythe.ReferenceStateSection(source = :entraining_plume,
                               entraining_plume = S.EntrainingPlumeSounding(entrainment_rate = 0.2e-3)))
            f = Scythe.write_config(pc, joinpath(d, "c.toml"))
            back = Scythe.load_config(f)
            @test back == pc
            p = Scythe.reference_sounding_path(pc)
            @test p == joinpath(d, "entraining_plume.ref") && isfile(p)
        end
    end
end
