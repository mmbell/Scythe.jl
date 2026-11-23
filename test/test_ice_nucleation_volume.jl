# test/test_ice_nucleation_volume.jl -- the VOLUME-MOMENT source of ice nucleation,
# `_ice_nucleation_volume`, in the ISHMAEL carried-moment convention.
#
# The carried moments are a_i = n a_n^2 c_n and c_i = n c_n^2 a_n with a_n, c_n the
# CHARACTERISTIC (gamma-scale) axes and NO gamma factor (module_mp_jensen_ishmael.F lines
# 1020-1037: ani = (ai^2/(ci ni))^(1/3)); the Gamma ratio belongs only to the mass relation
# q = rhobar (4/3)pi alpha* a_n^(2+ds) n Gamma(nu+2+ds)/Gamma(nu). Nucleated ice is nu = 4
# spheres at RHOI, so the source is Ndot a_c^3 with a_c the characteristic axis from the
# nucleated mass/number ratio through that relation. The first port formed Ndot a_c^3
# Gamma(nu+3)/Gamma(nu) (a factor 120 too much volume) from the premise "(4/3)pi a_i is the
# volume fraction", and its nuclei read back at the 50 kg/m3 density floor at 120^(1/3) = 4.9
# times the axis (q = 1e-6, n = 1e3 /kg: 34.1 um at 50 instead of 12.93 um at 920).
# reference/session_2026-11_psd_aerosol/accept/analysis/nucvol/nucvol_convention.txt.
#
# NO LOWER (OR UPPER) CLAMP on the nucleated axis. The Fortran derives the nucleated volume
# from the species mass at RHOI with no floor (line 2363) and lets var_check act on the merged
# population: a pure population of sub-floor nuclei (DeMott and homogeneous-freezing nuclei
# at M_MIN, i.e. a characteristic axis of 0.4055 um under nu = 4; 5 um Hallett-Mossop
# splinters at 1.01 um) enters var_check below the 2 um floor, takes the assigned-RHOI branch,
# and the small-ice limit cuts the number to what the mass supports at the floor crystal,
# M_FLOOR = Gamma(nu+3)/Gamma(nu) M_MIN = 120 M_MIN. The port clamped the axis UP to 2 um,
# and the reader then derived the density from it (the truncated exponent puts the axis a
# hair above the floor), clamped it to 50 kg/m3 and cut the number only 6.52x: 18.4x the
# Fortran's number, at 50 instead of 920.
#
# Every property is asserted ONCE over its sweep: the failures are counted and the count is
# tested, so a regression reports how many cases broke rather than flooding the log.

using Test
using Scythe
using SpecialFunctions: gamma

module NucVolFixtures
using Scythe
using SpecialFunctions: gamma

const NU = Scythe.ISHMAEL_NU; const GNU = Scythe.ISHMAEL_GAMMNU; const IGNU = Scythe.ISHMAEL_I_GAMMNU
const F43 = Scythe.ISHMAEL_FOURTHIRDSPI; const AO = Scythe.ISHMAEL_AO; const RHOI = Scythe.ISHMAEL_RHOI
const QNSMALL = Scythe.ISHMAEL_QNSMALL; const QASMALL = Scythe.ISHMAEL_QASMALL
const QSMALL = Scythe.ISHMAEL_QSMALL           # the reader's empty-species gate on the mass
const RMIN = Scythe.ISHMAEL_RMIN
const AMAX = 1.0e-3                           # var_check's large-ice limit on the max axis
const G3 = gamma(NU + 3.0) * IGNU             # Gamma(nu+3)/Gamma(nu) = 120 at nu = 4

# The characteristic axis of nu = 4 spheres at RHOI holding mass q in number n.
acharm(q, n) = cbrt(q / (n * F43 * RHOI * G3))

# ISHMAEL's nucleation block, module_mp_jensen_ishmael.F lines 2238-2364 (per kg; dq, dn the
# step's totalnuc/totalnucn added to the species), ported from
# tools/psd_offline/accept/nucvol_convention.jl. Returns the state var_check leaves (the
# stored ni, ai, ci) and the post-nucleation mass.
function f90_nucleate(q0, n0, a0, c0, rb0, ds0, dq, dn)
    qi = q0 + dq; ni = n0 + dn
    nucfrac = clamp(dq / qi, 0.0, 1.0)
    rhobar = RHOI * nucfrac + (1 - nucfrac) * rb0
    ai = max(a0, QASMALL); ci = max(c0, QASMALL); nib = max(n0, QNSMALL)
    ani = max((ai^2 / (ci * nib))^0.333333333333, 2e-6)
    cni = max((ci^2 / (ai * nib))^0.333333333333, 2e-6)
    ci = cni^2 * ani * ni; ai = ani^2 * cni * ni          # lines 2261-2262: POST-nucleation ni
    aniold = ani; cniold = AO^(1 - ds0) * aniold^ds0
    ds = ds0
    if nucfrac > 1e-5 && dn > 0
        anuc = clamp((dq * GNU / (RHOI * dn * F43 * gamma(NU + 3)))^0.3333333 *
                     gamma(NU + 4) / gamma(NU + 3), 2e-6, 3e-3)  # MASS-weighted; feeds delta* only
        g = gamma(NU + 2 + ds); g2 = gamma(NU + 3 + ds); g3 = gamma(NU + 2 + 2ds)
        amass = ani * g2 / g * (1 - nucfrac) + anuc * nucfrac
        cmass = cni * g3 / g * (1 - nucfrac) + anuc * nucfrac
        ani = max(amass * g / g2, 2e-6); cni = max(cmass * g / g3, 2e-6)
        ds = (ani > 1.1AO && cni > 1.1AO) ? (log(cni) - log(AO)) / (log(ani) - log(AO)) : 1.0
        ds = ds0 <= 1 ? min(max(ds, ds0), 1.0) : max(min(ds, ds0), 1.0)
    end
    alphstr = AO^(1 - ds)
    ani = (qi * GNU / (rhobar * ni * F43 * alphstr * gamma(NU + 2 + ds)))^(1 / (2 + ds))
    cni = alphstr * ani^ds
    ai += cniold * nib * 2 * aniold * (ani - aniold) + nib * aniold^2 * (cni - cniold) +
          aniold^2 * cniold * (ni - nib)
    ci += aniold * nib * 2 * cniold * (cni - cniold) + nib * cniold^2 * (ani - aniold) +
          cniold^2 * aniold * (ni - nib)
    ni = max(ni, QNSMALL); ai = max(ai, QASMALL); ci = max(ci, QASMALL)
    ds = (ani > 1.1AO && cni > 1.1AO) ? (log(cni) - log(AO)) / (log(ani) - log(AO)) : 1.0
    st = Scythe.ishmael_var_check(NU, AO, F43, GNU, qi, ds, ani, cni, rhobar, ni, ai, ci; RHOI = RHOI)
    return st, qi
end

# The sweep: characteristic axes from 0.3 um (below the 2 um reader floor) to 3 mm (above the
# 1 mm cap), at several numbers and two air densities (the source takes DENSITY rates).
const AXES = exp.(range(log(0.3e-6), log(3.0e-3); length = 61))
const NUMS = (1.0e-2, 1.0, 1.0e3, 1.0e5, 1.0e8)
const RHOA = (0.35, 1.1)

nucvol_alloc(q, n) = (Scythe._ice_nucleation_volume(q, n); @allocated Scythe._ice_nucleation_volume(q, n))

# The mass a population's own effective tuple holds (the gamma mass relation), per kg.
tuple_mass(e) = e.rhobar * F43 * e.alphstr * e.ani^(2 + e.deltastr) * e.ni *
                gamma(NU + 2 + e.deltastr) * IGNU

# The floor crystal: a 2 um characteristic-axis nu = 4 sphere at RHOI.
const MFLOOR = 120.0 * Scythe.ISHMAEL_M_MIN

# Per-crystal masses BELOW the floor crystal, in M_MIN: the DeMott / homogeneous-freezing
# nucleus (1), the 5 um Hallett-Mossop splinter (15.625), and a sweep up to a hair under 120.
const SUBFLOOR = (1.0, 15.625, exp.(range(log(1.5), log(119.9); length = 23))...)

include(joinpath(@__DIR__, "reference", "ishmael_nucfloor_refs.jl"))
end # module

@testset "ice nucleation: the volume-moment source in the carried convention a_i = n a_n^2 c_n" begin
    F = NucVolFixtures
    rel(x, y) = abs(x / y - 1)

    @testset "the source is Ndot a_c^3, a_c the mass-derived axis with no clamp (line 2363)" begin
        nbad = 0; ncase = 0
        for a in F.AXES, n in F.NUMS, ra in F.RHOA
            q = n * F.F43 * F.RHOI * F.G3 * a^3
            ncase += 1
            ac = F.acharm(q, n)
            v = Scythe._ice_nucleation_volume(ra * q, ra * n)
            rel(v, ra * n * ac^3) < 1e-12 || (nbad += 1)
        end
        @test ncase == length(F.AXES) * length(F.NUMS) * length(F.RHOA)
        @test nbad == 0
        # The defect's own number: an unclamped nucleus carries exactly 1/120 of the old source.
        @test Scythe._ice_nucleation_volume(1.0e-6, 1.0e3) ≈ 1.0e3 * F.acharm(1.0e-6, 1.0e3)^3 rtol = 1e-12
    end

    @testset "(1) empty-species readback: RHOI and ani = cni = a_c above the reader's floor" begin
        nbad = 0; nin = 0
        for a in F.AXES, n in F.NUMS, ra in F.RHOA, k in (1, 2), mx in (true, false)
            (a > F.RMIN * (1 + 1e-6) && a < F.AMAX * (1 - 1e-6)) || continue
            q = n * F.F43 * F.RHOI * F.G3 * a^3
            q > F.QSMALL || continue                  # below it the species reads as empty
            nin += 1
            # one second of the density-unit rates, added to an EMPTY species (mixing ratios)
            dq = ra * q; dn = ra * n
            dv = Scythe._ice_nucleation_volume(dq, dn)
            e = Scythe._ice_effective(dq / ra, dn / ra, dv / ra, dv / ra, k; mass_axes = mx)
            ac = F.acharm(q, n)
            ok = rel(e.rhobar, F.RHOI) < 1e-8 && rel(e.ani, ac) < 1e-8 && rel(e.cni, ac) < 1e-8 &&
                 rel(e.ni, n) < 1e-8 && abs(e.deltastr - 1.0) < 1e-6
            ok || (nbad += 1)
        end
        @test nin > 1000
        @test nbad == 0
    end

    @testset "(2) the Fortran nucleation block's END STATE, empty limit" begin
        # The brief's point case: 1e-6 kg/kg in 1e3 /kg reads 12.93 um at RHOI, both ways.
        st, qi = F.f90_nucleate(0.0, 0.0, 0.0, 0.0, F.RHOI, 1.0, 1.0e-6, 1.0e3)
        ef = Scythe._ice_effective(qi, st.ni, st.ai, st.ci, 1)
        v = Scythe._ice_nucleation_volume(1.0e-6, 1.0e3)
        es = Scythe._ice_effective(1.0e-6, 1.0e3, v, v, 1)
        @test round(1e6 * ef.ani; digits = 2) == 12.93 && rel(ef.rhobar, F.RHOI) < 1e-8
        @test round(1e6 * es.ani; digits = 2) == 12.93 && rel(es.rhobar, F.RHOI) < 1e-8
        # ...and over the sweep: the port's source, read back, is the Fortran's end state as the
        # next step's host loop reads it, wherever the nucleus is above the 2 um reader floor
        # (the 1 mm cap included: both re-derive the number at the cap).
        #
        # The band starts at 2^(1/3) * 2 um, not 2 um: the Fortran's stored a_i in the empty
        # limit is ~ 2 n (2 um)^3 WHATEVER the nucleus size (the lines 2261-2262 reset of the
        # floored 2 um axes at the POST-nucleation number, plus the `(ni - nibnuc)` term of the
        # differential), and its next read gets RHOI and a_c only because the axis that ai
        # implies is below a_c and the density clamp re-derives it from the mass. For
        # 2 um < a_c < 2.52 um it is not, and the Fortran reads 2.52 um at 920 (a_c/2.52 um)^3.
        nbad = 0; nin = 0
        for a in F.AXES, n in F.NUMS, k in (1, 2)
            a > cbrt(2.0) * F.RMIN * (1 + 1e-6) || continue
            q = n * F.F43 * F.RHOI * F.G3 * a^3
            q > F.QSMALL || continue
            nin += 1
            st, qi = F.f90_nucleate(0.0, 0.0, 0.0, 0.0, F.RHOI, 1.0, q, n)
            ef = Scythe._ice_effective(qi, st.ni, st.ai, st.ci, k)
            v = Scythe._ice_nucleation_volume(q, n)
            es = Scythe._ice_effective(q, n, v, v, k)
            ok = rel(es.rhobar, ef.rhobar) < 1e-8 && rel(es.ani, ef.ani) < 1e-8 &&
                 rel(es.cni, ef.cni) < 1e-8 && rel(es.ni, ef.ni) < 1e-8
            ok || (nbad += 1)
        end
        @test nin > 300
        @test nbad == 0
        # BELOW the floor: nuclei lighter than the floor crystal (DeMott, homogeneous cloud
        # freezing at its r_min bound, the splinters) read, both ways, at RHOI with the number
        # the small-ice limit leaves. The lines 2261-2262 double count does not survive there:
        # var_check's rni floor re-derives (ni, ai, ci) from the mass.
        nbad = 0; nin = 0
        for m in F.SUBFLOOR, n in F.NUMS, k in (1, 2)
            q = n * m * Scythe.ISHMAEL_M_MIN
            q > F.QSMALL || continue
            nin += 1
            st, qi = F.f90_nucleate(0.0, 0.0, 0.0, 0.0, F.RHOI, 1.0, q, n)
            ef = Scythe._ice_effective(qi, st.ni, st.ai, st.ci, k)
            v = Scythe._ice_nucleation_volume(q, n)
            es = Scythe._ice_effective(q, n, v, v, k)
            ok = rel(es.rhobar, ef.rhobar) < 1e-8 && rel(es.ani, ef.ani) < 1e-8 &&
                 rel(es.cni, ef.cni) < 1e-8 && rel(es.ni, ef.ni) < 1e-8 &&
                 rel(st.ni, es.ni) < 1e-8 && rel(st.rhobar, F.RHOI) < 1e-12
            ok || (nbad += 1)
        end
        @test nin > 80
        @test nbad == 0
    end

    @testset "(3) the population seed's n0-mass fallback is in the same convention" begin
        make_S(n) = NamedTuple{Scythe.MC_SCRATCH_SLOTS}(
            ntuple(_ -> zeros(Float64, n), length(Scythe.MC_SCRATCH_SLOTS)))
        tau = 10.0; ts = 0.5
        S = make_S(3)
        S.i1q .= 1.0e-5; S.i1n .= 0.0; S.i1a .= 0.0; S.i1c .= 0.0
        S.Tk .= 258.15; S.rho_d .= 1.0
        st = zeros(Float64, length(Scythe.MC_WATER_STATS), 1)
        Scythe._ice_population_reconcile!(S, st, 1, S.Tk, S.rho_d, tau, true, ts)
        rate = 1.0e-5 / tau
        nseed = rate / Scythe.ISHMAEL_M_MIN
        # mean mass M_MIN: the characteristic axis is the mass-derived 0.4055 um, unclamped,
        # a = c = n a_c^3 = rate Gamma(nu)/((4/3)pi RHOI Gamma(nu+3)), NOT n (2 um)^3.
        nbad = 0
        for i in 1:3
            (rel(S.SRC_i1a[i], nseed * F.acharm(rate, nseed)^3) < 1e-12 &&
             S.SRC_i1c[i] == S.SRC_i1a[i]) || (nbad += 1)
        end
        @test nbad == 0
    end

    @testset "(4) zeros, degree-one scaling, no allocations" begin
        nbad = 0
        for (q, n) in ((0.0, 1.0), (1.0, 0.0), (-1.0, 1.0), (1.0, -1.0), (0.0, 0.0))
            Scythe._ice_nucleation_volume(q, n) === 0.0 || (nbad += 1)
        end
        for a in F.AXES, n in F.NUMS
            q = n * F.F43 * F.RHOI * F.G3 * a^3
            v = Scythe._ice_nucleation_volume(q, n)
            rel(Scythe._ice_nucleation_volume(3.0 * q, 3.0 * n), 3.0 * v) < 1e-12 || (nbad += 1)
        end
        @test nbad == 0
        @test F.nucvol_alloc(1.0e-6, 1.0e3) == 0
    end

    @testset "(5) a pure sub-floor nucleus population reads at RHOI, number q/M_FLOOR, mass held" begin
        nbad = 0; nin = 0
        for m in F.SUBFLOOR, n in F.NUMS, ra in F.RHOA, k in (1, 2), mx in (true, false)
            q = n * m * Scythe.ISHMAEL_M_MIN               # per kg
            q > F.QSMALL || continue
            nin += 1
            v = Scythe._ice_nucleation_volume(ra * q, ra * n) / ra
            e = Scythe._ice_effective(q, n, v, v, k; mass_axes = mx)
            ok = e.rhobar == F.RHOI && rel(e.ni, q / F.MFLOOR) < 1e-9 &&
                 rel(F.tuple_mass(e), q) < 1e-9 && rel(e.rni, F.RMIN) < 1e-9 &&
                 rel(e.ani, F.RMIN) < 1e-9
            ok || (nbad += 1)
        end
        @test nin > 300
        @test nbad == 0
    end

    @testset "(6) Fortran parity (nucfloor_driver, REAL*4): the var_check end state of sub-floor nuclei" begin
        # Both Fortran var_check calls (in the nucleation block, and at the next host-loop
        # read) against the port's reader on the port's source, at the Fortran's REAL*4 rtol.
        nbad = 0
        for r in F.ISHMAEL_REF_NUCFLOOR
            q = r.N * r.mfac * Scythe.ISHMAEL_M_MIN
            v = Scythe._ice_nucleation_volume(q, r.N)
            e = Scythe._ice_effective(q, r.N, v, v, 1)
            ok = rel(cbrt(v / r.N), r.ani_in) < 1e-5 &&
                 rel(e.rhobar, r.rb1) < 1e-5 && rel(e.ni, r.ni1) < 1e-5 &&
                 rel(e.ani, r.ani1) < 1e-5 && rel(e.rni, r.rni1) < 1e-5 &&
                 rel(e.rhobar, r.rb2) < 1e-5 && rel(e.ni, r.ni2) < 1e-5 &&
                 rel(e.ani, r.ani2) < 1e-5 && rel(e.rni, r.rni2) < 1e-5
            ok || (nbad += 1)
        end
        @test length(F.ISHMAEL_REF_NUCFLOOR) == 20
        @test nbad == 0
    end

    @testset "(7) nuclei into existing above-floor ice: the merged moments, no number cut, mass held" begin
        # An existing consistent population (RHOI spheres of characteristic axis a0 > 2 um)
        # receives M_MIN nuclei; wherever the MERGED mean axis stays above the floor nothing
        # is cut: the reader keeps every crystal and every nucleus, and the mass.
        nbad = 0; nin = 0
        for a0 in exp.(range(log(5.0e-6), log(5.0e-4); length = 13)), n0 in (1.0e2, 1.0e4),
            frac in (1.0e-4, 1.0e-2, 0.3, 1.0), k in (1, 2)
            q0 = n0 * F.F43 * F.RHOI * F.G3 * a0^3
            v0 = n0 * a0^3
            dn = frac * n0; dq = dn * Scythe.ISHMAEL_M_MIN
            dv = Scythe._ice_nucleation_volume(dq, dn)
            q = q0 + dq; n = n0 + dn; v = v0 + dv
            cbrt(v / n) > F.RMIN * 1.01 || continue      # merged mean above the floor
            q > F.QSMALL || continue
            nin += 1
            e = Scythe._ice_effective(q, n, v, v, k)
            # (the axis to the host loop's truncated-exponent rounding, <= 1.3e-9)
            ok = rel(e.ni, n) < 1e-12 && rel(F.tuple_mass(e), q) < 1e-9 &&
                 rel(e.ani, cbrt(v / n)) < 1e-8
            ok || (nbad += 1)
        end
        @test nin > 150
        @test nbad == 0
    end

    @testset "(8) the var_check branch at the axis floor is not decided by rounding" begin
        # Moments that put the axis at RMIN (1 + s) for |s| up to 1e-9 -- far below any
        # physical scale, above the port's truncated-exponent bias (1.3e-11 for the twelve-
        # digit literal, 1.3e-9 for the ten-digit one at 2 um) -- must take ONE branch, the
        # one the Fortran takes at the floor (assigned RHOI). Large and small populations
        # exercise both host-loop axis paths (a_i >= 1e-12 and the spherical small-volume one).
        nbad = 0; nin = 0
        svals = (-1.0e-9, -1.0e-10, -1.0e-12, 0.0, 1.0e-12, 1.0e-10, 1.0e-9)
        for m in (1.0, 15.625, 60.0, 119.0, 120.0, 121.0, 500.0), n in (1.0e2, 1.0e7, 1.0e12),
            k in (1, 2)
            q = n * m * Scythe.ISHMAEL_M_MIN
            q > F.QSMALL || continue
            nin += 1
            ref = nothing; ok = true
            for s in svals
                v = n * (F.RMIN * (1 + s))^3
                e = Scythe._ice_effective(q, n, v, v, k)
                ref === nothing && (ref = e)
                ok &= rel(e.rhobar, ref.rhobar) < 1e-8 && rel(e.ni, ref.ni) < 1e-8
                # ...and the direct var_check call takes the assigned-RHOI branch at all of them
                d = Scythe.ishmael_var_check(F.NU, F.AO, F.F43, F.GNU, q, 1.0,
                                             F.RMIN * (1 + s), F.RMIN * (1 + s), F.RHOI, n,
                                             v, v; RHOI = F.RHOI)
                ok &= d.rhobar == F.RHOI
            end
            ok || (nbad += 1)
        end
        @test nin > 30
        @test nbad == 0
    end

    @testset "(9) DeMott: one resolved crystal per ice nucleus (V2), at M_FLOOR" begin
        # DeMott (2010) gives the number of ice CRYSTALS. Each activates as the smallest
        # crystal the reader holds, M_FLOOR (a 2 um characteristic-axis RHOI sphere), so the
        # carried and effective number agree from the start, and the deficit is n_IN minus the
        # EFFECTIVE ice1+ice2 crystal number. A box integration of DeMott alone, over a sweep
        # of time steps, air densities and temperatures, with the reader in the loop.
        sup = 0.02; tau = 1.0; tend = 30.0
        nbad_end = 0; nbad_stop = 0; nbad_mass = 0; nbad_dry = 0; nin = 0
        for T in (Scythe.T_0 - 21.0, Scythe.T_0 - 28.0, Scythe.T_0 - 34.0),
            rhoair in (0.4, 1.0), dt in (0.05, 0.1, 0.25, 0.5, 1.0)
            nIN = Scythe._ice_demott_rates(T, sup, rhoair, 0.0, tau).nnuccd * tau * rhoair
            q = 0.0; n = 0.0; v = 0.0                    # per kg, species 1 empty
            e0 = Scythe._ice_effective(0.0, 0.0, 0.0, 0.0, 2)
            mass_ok = true
            for _ in 1:round(Int, tend / dt)
                e = Scythe._ice_effective(q, n, v, v, 1)
                live = q > F.QSMALL && n > 0.0
                have = Scythe._ice_demott_crystals(e, e0, n, 0.0, live, false) * rhoair
                d = Scythe._ice_demott_rates(T, sup, rhoair, have, tau)
                d.nnuccd > 0 && (mass_ok &= rel(d.mnuccd / d.nnuccd, F.MFLOOR) < 1e-12)
                q += dt * d.mnuccd; n += dt * d.nnuccd
                v += dt * Scythe._ice_nucleation_volume(d.mnuccd, d.nnuccd)
            end
            nin += 1
            e = Scythe._ice_effective(q, n, v, v, 1)
            # ends at n_IN effective crystals, independent of dt (exact for dt = tau)
            rel(e.ni * rhoair, nIN) < 1e-6 || (nbad_end += 1)
            # ...the carried number is the effective number (nothing left for var_check)
            rel(e.ni, n) < 1e-9 || (nbad_end += 1)
            mass_ok && rel(q / n, F.MFLOOR) < 1e-12 || (nbad_mass += 1)
            # no further activation once reached: exactly none at dt = tau (the explicit step
            # closes the deficit), and only the exponential tail (< 1e-9 n_IN) below it; an
            # ice number at or past n_IN never activates
            have = Scythe._ice_demott_crystals(e, e0, n, 0.0, true, false) * rhoair
            r = Scythe._ice_demott_rates(T, sup, rhoair, have, tau).nnuccd * tau * rhoair
            (dt == tau ? r == 0.0 : r < 1e-9 * nIN) || (nbad_stop += 1)
            for x in (1.0, 1.0 + 1e-12, 2.0)
                Scythe._ice_demott_rates(T, sup, rhoair, x * nIN, tau).nnuccd == 0.0 ||
                    (nbad_stop += 1)
            end
            # nothing nucleates below water saturation
            for s in (-1e-6, -0.01, -0.2)
                Scythe._ice_demott_rates(T, s, rhoair, 0.0, tau).nnuccd == 0.0 || (nbad_dry += 1)
            end
        end
        @test nin == 30
        @test nbad_end == 0
        @test nbad_stop == 0
        @test nbad_mass == 0
        @test nbad_dry == 0
    end
end
