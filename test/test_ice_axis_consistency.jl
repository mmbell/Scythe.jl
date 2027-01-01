# test/test_ice_axis_consistency.jl -- GitHub issue #8: the ISHMAEL ice population at the 2 um
# AXIS FLOOR holds its mass (`_ice_effective(...; mass_axes)`, options[:ice_axis_mass_consistent],
# reference/Scythe_moist_compressible.tex §Departures (f)).
#
# When the volume moments are too small to define a shape the host loop floors both axes at
# 2 um, and `ishmael_var_check` entered with `ani` at that floor ASSIGNS the bulk density
# (`else rbdum = RHOI`) and re-derives nothing: the tuple's (ni, ani, cni, ai, ci, rhobar) hold
# (rni/ani)^3 too little mass. With `mass_axes = true` the floor population is the spheres
# var_check describes (density unchanged, `ani = cni` from the mass), put back through the
# checker. `mass_axes = false` is the verbatim port, and must stay bitwise.
#
# THE MASS IDENTITY used throughout is var_check's own density definition (lines 3131-3154),
#     q = ni * rhobar * (4/3)pi * ani^2 * cni * Gamma(nu + 2 + deltastr) / Gamma(nu),
# with the scheme's constants (ISHMAEL_FOURTHIRDSPI = (4/3)*ISHMAEL_PI, ISHMAEL_GAMMNU) and the
# tuple's OWN ni: the rni floor and the 1 mm cap re-derive the number, and that is the form the
# identity holds in there. (At deltastr = 1 the gamma factor is Gamma(nu + 3)/Gamma(nu).)

using Test
using Scythe
using Springsteel
using SparseArrays

isdefined(Main, :VaporTransformFixtures) || include("vapor_transform_fixtures.jl")

# The verbatim `_ice_effective` of the tree before the fix (development 2551240), copied so
# the off path can be compared bit for bit against it without a second checkout.
function ice_effective_v0(qi::Float64, ni::Float64, ai::Float64, ci::Float64, k::Int,
                          rhomax::Float64 = Scythe.ISHMAEL_RHOI)
    if !(qi > Scythe.ISHMAEL_QSMALL)
        return (deltastr = 1.0, ani = 2.0e-6, cni = 2.0e-6, rni = 2.0e-6,
                rhobar = (k == 3 ? 50.0 : Scythe.ISHMAEL_RHOI),
                ni = Scythe.ISHMAEL_QNSMALL, ai = Scythe.ISHMAEL_QASMALL,
                ci = Scythe.ISHMAEL_QASMALL,
                alphstr = 1.0, alphv = Scythe.ISHMAEL_FOURTHIRDSPI, betam = 3.0)
    end
    ni = max(ni, Scythe.ISHMAEL_QNSMALL)
    ai = max(ai, Scythe.ISHMAEL_QASMALL)
    ci = max(ci, Scythe.ISHMAEL_QASMALL)
    ani = max(((ai^2) / (ci * ni))^0.333333333333, 2.0e-6)
    cni = max(((ci^2) / (ai * ni))^0.333333333333, 2.0e-6)
    if ai < 1.0e-12 || ci < 1.0e-12
        ai = min(ai, ci)
        ci = ai
        ani = (ai / ni)^0.3333333333
        cni = (ci / ni)^0.3333333333
    end
    if ani < 2.0e-6 || cni < 2.0e-6
        ani = 2.0e-6
        cni = 2.0e-6
    end
    ci = cni^2 * ani * ni
    ai = ani^2 * cni * ni
    ds = (log(cni) - log(Scythe.ISHMAEL_AO)) / (log(ani) - log(Scythe.ISHMAEL_AO))
    return Scythe.ishmael_var_check(Scythe.ISHMAEL_NU, Scythe.ISHMAEL_AO,
                                    Scythe.ISHMAEL_FOURTHIRDSPI, Scythe.ISHMAEL_GAMMNU,
                                    qi, ds, ani, cni, Scythe.ISHMAEL_RHOI, ni, ai, ci;
                                    RHOI = rhomax)
end

"The mass the tuple's axes describe (var_check's density definition, the tuple's own ni)."
implied_mass(e) = e.ni * e.rhobar * Scythe.ISHMAEL_FOURTHIRDSPI * e.ani^2 * e.cni *
                  Scythe.gamma(Scythe.ISHMAEL_NU + 2.0 + e.deltastr) / Scythe.ISHMAEL_GAMMNU
"The mass the tuple's rni describes (var_check lines 3156-3159)."
rni_mass(e) = e.ni * e.rhobar * (4.0 * Scythe.ISHMAEL_PI / 3.0) * e.rni^3 *
              Scythe.gamma(Scythe.ISHMAEL_NU + 2.0 + e.deltastr) / Scythe.ISHMAEL_GAMMNU

"""The FLOOR set: `var_check` entered with `ani` AT 2 um (both host-loop floors deliver
exactly 2e-6, the pin and the `max`; an axis the moments put at the floor reads inside the
floor band `ishmael_above_axis_floor` defines, up to the truncated exponent's rounding) and
its small-ice limit did not fire. Read off the verbatim tuple: `deltastr >= 1` there, so its
`ani` is still the entry value."""
at_floor(e0) = !Scythe.ishmael_above_axis_floor(e0.ani) && e0.rni > Scythe.ISHMAEL_RMIN

"The cloud optics' ice effective radius from a tuple (radiation_cloud_optics.jl)."
reff(e) = e.rni * 1.0e6 *
          (Scythe.gamma(Scythe.ISHMAEL_NU + 2.0 + e.deltastr) /
           Scythe.gamma(Scythe.ISHMAEL_NU + (4.0 + 2.0 * e.deltastr) / 3.0)) *
          (e.rhobar / Scythe.ISHMAEL_RHOI)

const MASS_RTOL = 1.0e-9   # the port's truncated ^0.333333333333 roots: ~1e-11 * |ln x|

@testset "ice axis consistency at the 2 um floor (issue #8)" begin

    @testset "(a) the issue's example: the floor tuple holds the mass" begin
        q, n = 1.0e-5, 100.0
        e0 = Scythe._ice_effective(q, n, 1.0e-20, 1.0e-20, 1; mass_axes = false)
        # BEFORE: the verbatim port. ani = cni = 2 um, rni = 60 um, and the axes hold
        # (rni/ani)^3 = 2.7e4 too little mass.
        @test e0 === ice_effective_v0(q, n, 1.0e-20, 1.0e-20, 1)
        @test e0.ani == 2.0e-6 && e0.cni == 2.0e-6
        @test e0.rni ≈ 6.0022503545298986e-5 rtol = 1e-12
        @test e0.rhobar == 920.0 && e0.ni == 100.0
        @test !isapprox(implied_mass(e0), q; rtol = 1e-3)
        @test implied_mass(e0) / q ≈ (2.0e-6 / e0.rni)^3 rtol = 1e-9
        @test rni_mass(e0) ≈ q rtol = MASS_RTOL          # only rni was consistent
        # AFTER (the default): spheres at the density var_check assigned.
        e = Scythe._ice_effective(q, n, 1.0e-20, 1.0e-20, 1)
        @test e === Scythe._ice_effective(q, n, 1.0e-20, 1.0e-20, 1; mass_axes = true)
        @test implied_mass(e) ≈ q rtol = MASS_RTOL
        @test rni_mass(e) ≈ q rtol = MASS_RTOL
        @test e.deltastr == 1.0
        @test e.ani == e.cni
        @test e.ani ≈ e0.rni rtol = 1e-10
        @test e.ai == e.ci
        @test e.ai ≈ e.ni * e.ani^2 * e.cni rtol = 1e-14
        # Number, density and the radius every rni/rhobar/deltastr reader takes: unchanged.
        @test e.ni == e0.ni
        @test e.rhobar ≈ e0.rhobar rtol = 1e-14
        @test e.rni ≈ e0.rni rtol = 1e-14
        # ...and the tuple is a FIXED POINT of the checker.
        r = Scythe.ishmael_var_check(Scythe.ISHMAEL_NU, Scythe.ISHMAEL_AO,
                                     Scythe.ISHMAEL_FOURTHIRDSPI, Scythe.ISHMAEL_GAMMNU,
                                     q, e.deltastr, e.ani, e.cni, e.rhobar, e.ni, e.ai, e.ci)
        for f in (:deltastr, :ani, :cni, :rni, :rhobar, :ni, :ai, :ci)
            @test getfield(r, f) ≈ getfield(e, f) rtol = 1e-12
        end
        # Re-reading the repaired moments returns the same population (no floor any more).
        e2 = Scythe._ice_effective(q, e.ni, e.ai, e.ci, 1)
        @test !at_floor(Scythe._ice_effective(q, e.ni, e.ai, e.ci, 1; mass_axes = false))
        @test e2.ani ≈ e.ani rtol = 1e-9
        @test e2.rhobar ≈ e.rhobar rtol = 1e-9
    end

    # The sweep: q, n over the whole admissible range; (a, c) at both floors, one floored,
    # tiny positive, the monodisperse sphere at several sizes, prolate/oblate habits, and
    # the large-ice (1 mm cap) and small-ice (rni floor) limits; every species, both
    # ceilings for the aggregates.
    qs = (1.0e-11, 1.0e-9, 1.0e-7, 1.0e-5, 1.0e-3)
    ns = (0.0, 1.0e-6, 1.0e-2, 1.0, 1.0e2, 1.0e4, 1.0e6, 1.0e8, 1.0e10)
    function acs(n)
        out = Tuple{Float64,Float64}[(0.0, 0.0), (0.0, 1.0e-10), (1.0e-10, 0.0),
                                     (1.0e-30, 1.0e-30), (1.0e-20, 1.0e-18),
                                     (1.0e-13, 1.0e-13), (2.0e-12, 3.0e-12)]
        for r in (1.0e-7, 1.0e-6, 3.0e-6, 3.0e-5, 3.0e-4, 3.0e-3), phi in (0.1, 1.0, 5.0)
            # spheroid a-axis r, c-axis phi*r: a = n a^2 c, c = n c^2 a
            push!(out, (n * r^3 * phi, n * r^3 * phi^2))
        end
        return out
    end
    cases = Tuple{Float64,Float64,Float64,Float64,Int,Float64}[]
    for q in qs, n in ns, (a, c) in acs(n), k in 1:3
        push!(cases, (q, n, a, c, k, Scythe.ISHMAEL_RHOI))
        k == 3 && push!(cases, (q, n, a, c, k, Scythe.ISHMAEL_RHO_AGG))
    end

    # ONE assertion per property over the whole sweep: each case's check is tallied (count of
    # failures, and the first failing case for the message) and the tally asserted to be zero
    # after the loop, so a property is a single line of the summary however many cases it
    # covers. `visits` (printed below) says how many cases reached each conditional check.
    tally() = Dict{Symbol,Any}()
    function chk!(T, key::Symbol, ok::Bool, case)
        t = get!(() -> Any[0, 0, nothing], T, key)       # [visits, failures, first failing case]
        t[1] += 1
        if !ok
            t[2] += 1
            t[3] === nothing && (t[3] = case)
        end
        return ok
    end
    function assert_tally(T, keys)
        for key in keys
            t = get(T, key, [0, 0, nothing])
            @test (property = key, nbad = t[2], first_case = t[3]) ==
                  (property = key, nbad = 0, first_case = nothing)
        end
        return Dict(key => get(T, key, [0])[1] for key in keys)
    end

    @testset "(b) the mass identity holds on every branch with the fix on" begin
        nfloor = 0; ncap = 0; nfloor_rni = 0; nbad_off = 0; nbad_on = 0
        nbad_off_outside = 0; npin = 0; nhalf = 0
        T = tally()
        for case in cases
            (q, n, a, c, k, rmax) = case
            e0 = Scythe._ice_effective(q, n, a, c, k, rmax; mass_axes = false)
            e = Scythe._ice_effective(q, n, a, c, k, rmax)
            ok_on = isapprox(implied_mass(e), q; rtol = MASS_RTOL)
            ok_off = isapprox(implied_mass(e0), q; rtol = MASS_RTOL)
            nbad_on += !ok_on
            nbad_off += !ok_off
            fl = at_floor(e0)
            nfloor += fl
            # Off: the identity fails ONLY at the floor (where it holds to within the
            # shortfall (rni/2um)^3, which is 1 to rounding only at rni -> 2 um).
            (!ok_off && !fl) && (nbad_off_outside += 1)
            # On: the identity, the rni identity and the moment definitions hold everywhere.
            chk!(T, :mass_identity, ok_on, case)
            chk!(T, :rni_mass_identity, isapprox(rni_mass(e), q; rtol = MASS_RTOL), case)
            chk!(T, :ai_definition, isapprox(e.ai, e.ani^2 * e.cni * e.ni; rtol = 1e-12), case)
            chk!(T, :ci_definition, isapprox(e.ci, e.cni^2 * e.ani * e.ni; rtol = 1e-12), case)
            chk!(T, :rhobar_bounds,
                 e.rhobar <= rmax * (1 + 1e-14) && e.rhobar >= 50.0 * (1 - 1e-14), case)
            chk!(T, :deltastr_bounds, 0.55 <= e.deltastr <= 1.3, case)
            chk!(T, :axis_cap, max(e.ani, e.cni) <= 1.0e-3 * (1 + 1e-12), case)
            # The number changes ONLY where the 2 um floor or the 1 mm cap fires (the two
            # branches that re-derive it), never at the floor-sphere repair itself.
            ncap += max(e.ani, e.cni) == 1.0e-3
            nfloor_rni += e.rni == Scythe.ISHMAEL_RMIN
            if e.ni != max(n, Scythe.ISHMAEL_QNSMALL)
                chk!(T, :number_changes_only_at_rni_floor_or_cap,
                     e.rni == Scythe.ISHMAEL_RMIN || max(e.ani, e.cni) == 1.0e-3, case)
            end
            if fl
                # The repair: the population var_check described, at its density and habit —
                # spheres at the pin (both axes floored, deltastr = 1 exactly), the assigned
                # habit where only ani was floored (cni above it, deltastr > 1).
                if !Scythe.ishmael_above_axis_floor(e0.cni)    # both axes in the floor band
                    npin += 1
                    chk!(T, :pin_off_deltastr_one, e0.deltastr == 1.0, case)
                    chk!(T, :pin_on_sphere,
                         e.deltastr == 1.0 && e.ani == e.cni && e.ai == e.ci, case)
                else
                    nhalf += 1
                    chk!(T, :half_off_deltastr_above_one, e0.deltastr > 1.0, case)
                    chk!(T, :half_on_keeps_deltastr, e.deltastr == e0.deltastr, case)
                end
                chk!(T, :floor_keeps_rhobar, isapprox(e.rhobar, e0.rhobar; rtol = 1e-12), case)
                if e0.rni <= 1.0e-3
                    chk!(T, :floor_keeps_ni, e.ni == e0.ni, case)
                    chk!(T, :floor_keeps_rni, isapprox(e.rni, e0.rni; rtol = 1e-12), case)
                    # the cloud optics' r_eff
                    chk!(T, :floor_keeps_reff, isapprox(reff(e), reff(e0); rtol = 1e-12), case)
                else
                    # The floor tuple's rni broke the 1 mm cap; the sphere obeys it and
                    # re-derives the number like every other population past the cap.
                    chk!(T, :floor_past_cap_sphere_at_cap, e.ani == 1.0e-3, case)
                end
            end
        end
        visits = assert_tally(T, (:mass_identity, :rni_mass_identity, :ai_definition,
                                  :ci_definition, :rhobar_bounds, :deltastr_bounds,
                                  :axis_cap, :number_changes_only_at_rni_floor_or_cap,
                                  :pin_off_deltastr_one, :pin_on_sphere,
                                  :half_off_deltastr_above_one, :half_on_keeps_deltastr,
                                  :floor_keeps_rhobar, :floor_keeps_ni, :floor_keeps_rni,
                                  :floor_keeps_reff, :floor_past_cap_sphere_at_cap))
        @test npin > 50 && nhalf > 10      # both floor shapes were visited
        @info "issue #8 sweep" cases = length(cases) floor = nfloor pin = npin half = nhalf bad_off = nbad_off bad_on = nbad_on cap = ncap rni_floor = nfloor_rni
        @info "issue #8 sweep: cases reaching each check" visits...
        @test nfloor > 100              # the sweep really exercises the floor ...
        @test nbad_off > 100            # ... where the verbatim port fails the identity
        @test nbad_off_outside == 0     # ... and only there
        @test nbad_on == 0
        @test ncap > 0 && nfloor_rni > 0   # both number-re-deriving branches were visited
    end

    @testset "(c)/(d) bitwise: off is the verbatim port; on moves only the floor" begin
        T = tally()
        for case in cases
            (q, n, a, c, k, rmax) = case
            v0 = ice_effective_v0(q, n, a, c, k, rmax)
            chk!(T, :off_is_verbatim_port,
                 Scythe._ice_effective(q, n, a, c, k, rmax; mass_axes = false) === v0, case)
            if !at_floor(v0)
                chk!(T, :on_is_verbatim_off_the_floor,
                     Scythe._ice_effective(q, n, a, c, k, rmax) === v0, case)
            end
        end
        visits = assert_tally(T, (:off_is_verbatim_port, :on_is_verbatim_off_the_floor))
        @test visits[:off_is_verbatim_port] == length(cases)
        # The empty species is untouched by either path.
        @test Scythe._ice_effective(0.0, 1.0, 1.0, 1.0, 3) === ice_effective_v0(0.0, 1.0, 1.0, 1.0, 3)
    end

    @testset "the population seeds return a population that holds its mass" begin
        # `:local` from a neighbour in a refit lobe of its volume moments (a_nb, c_nb <= 0 on
        # the raw slots): before the fix the seeded (n, a, c) was the floor tuple.
        for (q, m_nb, a_nb, c_nb, k) in ((1.0e-5, 1.0e-9, 0.0, 0.0, 1),
                                         (1.0e-6, 5.0e-10, -1.0e-15, -2.0e-15, 2),
                                         (3.0e-5, 2.0e-8, 0.0, 1.0e-20, 3),
                                         (1.0e-7, 1.0e-11, 1.0e-24, 1.0e-24, 1))
            n0, a0, c0 = Scythe._ice_population_seed_local(q, m_nb, a_nb, c_nb, k; axis_mc = false)
            n1, a1, c1 = Scythe._ice_population_seed_local(q, m_nb, a_nb, c_nb, k)
            # The seed's own tuple (what `_ice_population_seed_local` reads `(n, a, c)` off).
            m_loc = clamp(m_nb, Scythe.ISHMAEL_M_MIN, Scythe.ISHMAEL_M_LARGE[k])
            n = q / m_loc; sc = n * (m_loc / m_nb)
            s_old = Scythe._ice_effective(q, n, sc * a_nb, sc * c_nb, k; mass_axes = false)
            s_new = Scythe._ice_effective(q, n, sc * a_nb, sc * c_nb, k)
            @test (n0, a0, c0) == (s_old.ni, s_old.ai, s_old.ci)
            @test (n1, a1, c1) == (s_new.ni, s_new.ai, s_new.ci)
            # BEFORE: the floor tuple, its moments holding (r_n / 2 um)^3 too little mass.
            @test at_floor(s_old)
            @test !isapprox(implied_mass(s_old), q; rtol = 1e-3)
            # AFTER: the seeded moments hold the mass, and the next read is the same
            # population (a fixed point of the checker, not one the next step must repair).
            @test isapprox(implied_mass(s_new), q; rtol = MASS_RTOL)
            @test n1 == n0
            e_new = Scythe._ice_effective(q, n1, a1, c1, k)
            # (to the 1e-10-exponent cube root of the host loop's sphere branch)
            @test e_new.ai ≈ a1 rtol = 1e-8
            @test e_new.ci ≈ c1 rtol = 1e-8
            @test e_new.ni == n1
            # The old seed does not repair itself: its moments put the axis AT the floor, so
            # re-reading it takes var_check's assigned-density branch again (the Fortran's
            # branch there) and returns the same mass-deficient floor tuple. (It used to be
            # re-derived by the density clamp, but only because the ten-digit exponent
            # literal put the re-read axis 1.3e-9 above the floor.)
            e_old = Scythe._ice_effective(q, n0, a0, c0, k; mass_axes = false)
            @test at_floor(e_old) && !isapprox(implied_mass(e_old), q; rtol = 1e-3)
        end
        # `:large` enters AT the floor (its incoming axis (QASMALL/QNSMALL)^0.3333333333 is
        # the floor's 2 um plus the ten-digit literal's 1.3e-9 rounding, inside the floor
        # band), so the mass-holding population is the issue-#8 repair's: spheres re-derived
        # from the mass at the species ceiling, then the 1 mm cap. It holds the mass at that
        # ceiling and is a sphere, for every species and mass.
        nbad = 0
        for q in (1.0e-11, 1.0e-9, 1.0e-6, 1.0e-3), k in 1:3
            n, a, c = Scythe._ice_population_seed_large(q, k)
            rmax = k == 3 ? Scythe.ISHMAEL_RHO_AGG : Scythe.ISHMAEL_RHOI
            an = cbrt(a / n)
            ok = a == c && isapprox(n * rmax * Scythe.ISHMAEL_FOURTHIRDSPI * an^3 *
                                    Scythe.gamma(Scythe.ISHMAEL_NU + 3.0) / Scythe.ISHMAEL_GAMMNU,
                                    q; rtol = 1e-9) && an <= 1.0e-3 * (1 + 1e-9)
            ok || (nbad += 1)
        end
        @test nbad == 0
    end

    @testset "the cloud optics are unchanged at the floor points" begin
        # One column, every level a floor point of species 1 (and 2), one live consistent
        # level, with the optics read through both settings of the option.
        nl = 6
        rd = fill(0.6, nl)
        ice = zeros(nl, 12)
        for kk in 1:nl
            q = 10.0^(-8 + 0.6 * kk)                     # 1e-7.4 .. 1e-4.4 kg/kg
            ice[kk, 1] = q * rd[kk]                      # rho_i1
            ice[kk, 2] = 1.0e3 * rd[kk]                  # n_i1
            ice[kk, 3] = kk == nl ? 1.0e3 * (5.0e-5)^3 * rd[kk] : 0.0
            ice[kk, 4] = ice[kk, 3]
            ice[kk, 5] = 0.3 * q * rd[kk]                # species 2: floor, c lobe only
            ice[kk, 6] = 1.0e3 * rd[kk]
            ice[kk, 7] = 1.0e-14 * rd[kk]
            ice[kk, 8] = 0.0
        end
        dz = fill(500.0, nl)
        off = Scythe.CloudOpticsParams(Dict{Symbol,Any}(:ice_microphysics => :ishmael,
                                                        :ice_axis_mass_consistent => false),
                                       Dict{Symbol,Float64}())
        on = Scythe.CloudOpticsParams(Dict{Symbol,Any}(:ice_microphysics => :ishmael),
                                      Dict{Symbol,Float64}())
        @test on.ice_axis_mc && !off.ice_axis_mc
        c0 = Scythe.CloudOpticsColumn(nl); c1 = Scythe.CloudOpticsColumn(nl)
        r0 = Scythe.cloud_optics_column!(c0, off, rd, zeros(nl), zeros(nl), ice, dz)
        r1 = Scythe.cloud_optics_column!(c1, on, rd, zeros(nl), zeros(nl), ice, dz)
        @test r0 == r1
        @test c0.iwp == c1.iwp && c0.cf == c1.cf
        @test all(isapprox.(c1.re_ice, c0.re_ice; rtol = 1e-12))
        # (the floor really was entered: the species-1 levels below the top are floor points)
        @test at_floor(Scythe._ice_effective(ice[1, 1] / rd[1], ice[1, 2] / rd[1], 0.0, 0.0, 1;
                                             mass_axes = false))
    end

    @testset "(e) zero allocations" begin
        f(q, n, a, c, k, m) = Scythe._ice_effective(q, n, a, c, k; mass_axes = m)
        g(q, n, a, c, k, m) = Scythe._ice_population_seed_local(q, 1.0e-9, a, c, k; axis_mc = m)
        f(1.0e-5, 100.0, 0.0, 0.0, 1, true); f(1.0e-5, 100.0, 0.0, 0.0, 1, false)
        g(1.0e-5, 100.0, 0.0, 0.0, 1, true)
        @test (@allocated f(1.0e-5, 100.0, 0.0, 0.0, 1, true)) == 0
        @test (@allocated f(1.0e-5, 100.0, 0.0, 0.0, 1, false)) == 0
        @test (@allocated f(1.0e-3, 1.0e-4, 0.0, 0.0, 3, true)) == 0
        @test (@allocated g(1.0e-5, 100.0, 0.0, 0.0, 1, true)) == 0
    end

    # ── Driver level: a cold ice sheet whose carried volume moments are in a refit lobe ──
    # The periodic XZ fixture tile (vapor_transform_fixtures.jl) with the ice family, density
    # slots (`tr = :none`), and species 1 seeded between 6.5 and 9.5 km (-20 to -40 C) with
    # live mass and number and NEGATIVE a, c — the lobe state 99.9-100 % of the measured floor
    # points are in (reference/session_2026-11_psd_aerosol/issue8/classify_pinned.txt).
    F = Main.VaporTransformFixtures
    sheet(z) = (6500.0 < z < 9500.0) ? sin(pi * (z - 6500.0) / 3000.0)^2 : 0.0
    # `depth` is the lobe of the carried a, c [m^3/m^3 at the sheet's centre]. The mass-holding
    # target there is n r_n^3 = 4.4e-11 (q = 4e-5 kg/kg on 2e5 crystals/kg, r_n = 7.6 um).
    function floor_seed(depth)
        return function (patch, pts, V, col)
            for i in 1:size(patch.physical, 1)
                w = sheet(pts[i, end])
                w > 0.0 || continue
                patch.physical[i, V["rho_i1"], 1] = 2.0e-5 * w
                patch.physical[i, V["n_i1"], 1] = 1.0e5 * w
                patch.physical[i, V["a_i1"], 1] = depth * w
                patch.physical[i, V["c_i1"], 1] = depth * w
                # The seeded ice comes out of the vapor (the derived anchor is unchanged).
                patch.physical[i, V["rho_v"], 1] = -2.0e-5 * w
            end
            return nothing
        end
    end
    tile(tmp, tag, on; depth = -1.0e-10, more = Dict{Symbol,Any}()) =
        F.vt_tile(tmp, tag; ice = true, tr = :none, seed! = floor_seed(depth),
                  extra = merge(Dict{Symbol,Any}(:ice_axis_mass_consistent => on), more))
    # the original ISHMAEL melting coefficients (the default until the melt-defaults flip)
    melt_orig = Dict{Symbol,Any}(:ice_prandtl_cp => false, :ice_melt_capacitance => false)
    ck(m, p) = (F.vt_checksum(m.var_np1), F.vt_checksum(p.physical),
                F.vt_checksum(m.mc_water_stats))

    # Per column, after `advance_column`: the species-1 moments the rates read (the scratch
    # holds the recovered column per m^3; `_ice_effective` takes them per kg dry air). `ratio`
    # is the sum of the SIGNED carried a over the sum of the mass-holding target, over the
    # ice points (1 = consistent, < 0 a lobe).
    function census!(acc, m, on)
        S = m.mc_scratch[Threads.threadid()]
        for i in eachindex(S.i1q)
            rd = S.rho_d[i]
            q = max(S.i1q[i], 0.0) / rd; n = max(S.i1n[i], 0.0) / rd
            (q > Scythe.ISHMAEL_QSMALL && n > 0.0) || continue
            a = max(S.i1a[i], 0.0) / rd; c = max(S.i1c[i], 0.0) / rd
            e0 = Scythe._ice_effective(q, n, a, c, 1; mass_axes = false)
            e = Scythe._ice_effective(q, n, a, c, 1; mass_axes = on)
            acc[1] += 1
            acc[2] += at_floor(e0)
            acc[3] += !isapprox(implied_mass(e), q; rtol = MASS_RTOL)
            tgt = Scythe._ice_effective(q, n, a, c, 1; mass_axes = true).ai
            acc[4] += S.i1a[i]
            acc[5] += tgt * rd
        end
        return acc
    end
    function run_census(tmp, tag, on, nsteps; depth)
        m, p, mo = tile(tmp, tag, on; depth)
        hist = NamedTuple[]
        for t in 1:nsteps
            acc = zeros(5)
            for col in 1:F.vt_ncols(p, mo)
                Scythe.advance_column(m, col, t)
                census!(acc, m, on)
            end
            Scythe.calcTendency(m)
            gridTransform!(p)
            push!(hist, (pts = Int(acc[1]), floor = Int(acc[2]), bad = Int(acc[3]),
                         ratio = acc[4] / acc[5]))
        end
        return hist
    end

    @testset "(c) driver: option false is bitwise the tree before the fix" begin
        # GOLDEN: this fixture's three-step checksums (var_np1, physical, mc_water_stats) on
        # development 2551240, the tree before the fix (where the option did not exist). The first two
        # components were re-seeded when the ice-nucleation volume-moment convention fix moved them.
        # RE-SEEDED at 50438aa (fv-rce-tc, 2026-11-28): moved by the step-mean sinks on the remaining
        # reservoir (d13a1e8), the cloud gate (fe7c68c), the a/c habit-moment draws (3770dc6) and the
        # per-donor ice-stage debit (3fc6cff); see that commit for which arms moved.
        # CENSUS CHECKSUM (third entry) RE-SEEDED on census-melt (2026-12-06): `MC_W_SRC` books
        # the surface source with the model's Adams-Bashforth weights; the state checksums did
        # not move (reference/session_2026-11_psd_aerosol/census_melt/RESEED_LIST_census.txt).
        # CAPACITANCE CONTINUITY (2026-12-26): the ice values re-seeded for the exact 1/1.57 and 1/1.75 of
        # `capacitance_gamma`; with the Fortran's 0.6369427 and 0.5714285 put back the old ones return bitwise.
        # JULIA 1.13.6 (2027-01-01): re-seeded with no code change. A bitwise value holds for one Julia
        # version and architecture (here macOS aarch64; 1.12.5 before); the fields moved by rounding.
        golden_off = (0x00000000015e972073b192d2938d58f1, 0x00000000323e6c7b434a3d76a50632e8,
                      0x000000000000010ed43f9b0fc0373db0)
        # MELT DEFAULTS (2026-12-06): `golden_off` above is the tree before the fix, whose melting
        # coefficients were the original scheme's; it is reproduced bitwise with both melting
        # options pinned off. `golden_off_melt` is the same arm on the default (corrected)
        # coefficients (reference/session_2026-11_psd_aerosol/census_melt/RESEED_LIST_meltdefaults.txt).
        golden_off_melt = (0x000000000163fc153d6ac6a3fee20a20, 0x0000000043f1ef45931dabe902e2d39b,
                           0x000000000000010ee4d0d73585945f96)
        mktempdir() do tmp
            mo0, po0, moo0 = tile(tmp, "ax_off_orig", false; more = melt_orig)
            F.vt_run!(mo0, po0, moo0, 3)
            got_orig = ck(mo0, po0)
            @test got_orig == golden_off
            m, p, mo = tile(tmp, "ax_off", false)
            F.vt_run!(m, p, mo, 3)
            got_off = ck(m, p)
            get(ENV, "SCYTHE_PRINT_GOLDENS", "") == "1" &&
                println("GOLDEN ice_axis off (original melt) => $(got_orig)")
            m1, p1, mo1 = tile(tmp, "ax_on", true)
            F.vt_run!(m1, p1, mo1, 3)
            got_on = ck(m1, p1)
            get(ENV, "SCYTHE_PRINT_GOLDENS", "") == "1" &&
                println("GOLDEN ice_axis off => $(got_off)  on => $(got_on)")
            @test got_off == golden_off_melt
            # ...and the fixture DOES reach the floor: the default path differs.
            @test got_on[1] != got_off[1]
        end
    end

    @testset "the consistency source heals the carried moments toward the target" begin
        mktempdir() do tmp
            nsteps = 20                                   # 10 s = 2 tau_varcheck
            # A SHALLOW lobe (5 % of the target): the lobe lets the moments heal inside the run.
            h_on = run_census(tmp, "heal_on", true, nsteps; depth = -2.0e-12)
            h_off = run_census(tmp, "heal_off", false, nsteps; depth = -2.0e-12)
            # The sheet starts entirely at the floor (lobe a, c beside live mass and number).
            @test h_on[1].pts > 0
            @test h_on[1].floor == h_on[1].pts
            @test h_off[1].floor == h_off[1].pts
            # ON: the effective tuple holds the mass at every point at every step...
            @test all(h -> h.bad == 0, h_on)
            # ...and the carried a relaxes toward the mass-holding target, out of the lobe
            # and toward 1 (1 - e^-2 = 0.86 for the relaxation alone over 2 tau_varcheck), and
            # the points leave the floor.
            @test h_on[1].ratio < 0.0
            @test issorted([h.ratio for h in h_on])
            @test h_on[end].ratio > 0.5
            @test h_on[end].floor < h_on[1].floor ÷ 2
            # OFF: the target is the floor population, which holds (2 um / r_n)^3 = 1.8 % of
            # the mass: the carried a climbs out of the lobe to that and the sheet stays at
            # the floor, its tuple failing the mass identity throughout.
            @test h_off[end].ratio < 0.05
            @test h_off[end].floor > (9 * h_off[end].pts) ÷ 10
            @test all(h -> h.bad > 0, h_off)
            # A DEEP lobe (2.3x the target, the measured median is ~0.2 of the column maximum):
            # it is the lobe, not the target, that limits the healing; the carried a still
            # rises at ~target/tau_varcheck with the fix and ~55x slower without it.
            d_on = run_census(tmp, "deep_on", true, nsteps; depth = -1.0e-10)
            d_off = run_census(tmp, "deep_off", false, nsteps; depth = -1.0e-10)
            rise_on = d_on[end].ratio - d_on[1].ratio
            rise_off = d_off[end].ratio - d_off[1].ratio
            @test all(h -> h.bad == 0, d_on)
            @test rise_on > 1.0
            @test rise_off < 0.1 * rise_on
            fmt(h) = join([string(round(x.ratio; sigdigits = 3), " ", x.floor, "/", x.pts)
                           for x in h[[1, 5, 10, 20]]], "; ")
            @info "issue #8 healing: carried a / target, floor/ice pts at steps 1, 5, 10, 20" shallow_on = fmt(h_on) shallow_off = fmt(h_off) deep_on = fmt(d_on) deep_off = fmt(d_off)
        end
    end
end
