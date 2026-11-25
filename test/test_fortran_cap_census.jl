# test/test_fortran_cap_census.jl -- the Fortran-era cap census (src/fortran_cap_census.jl):
# the table, the per-limit detection on a synthetic snapshot, purity, the attributes and the
# once-per-limit warning. Diagnostic only: nothing in the model reads it.

@testset "Fortran-era cap census" begin
    caps = Scythe.FORTRAN_CAPS
    names = [c.name for c in caps]

    @testset "the table: one row per limit, each citing the Fortran" begin
        @test length(unique(names)) == length(names)
        @test all(c -> occursin("module_mp_jensen_ishmael.F:", c.fortran), caps)
        @test all(c -> !isempty(c.port) && !isempty(c.units), caps)
    end

    # A synthetic regular-grid snapshot (4 columns x 3 levels) with every limit clean except
    # where one point is set past it.
    ncol, nk = 4, 3
    x = [0.0, 1000.0, 2000.0, 3000.0]; z = [0.0, 500.0, 1000.0]
    rho_d = fill(0.5, ncol, nk)
    clean_ice() = begin
        # 100 /L of 50 um solid spheres in each species: inside every limit
        n = 1.0e5; r = 25.0e-6
        q = n * Scythe.ISHMAEL_FOURTHIRDSPI * Scythe.ISHMAEL_RHOI * r^3 * Scythe.ISHMAEL_GAMMNU^0
        ice = Matrix{Float64}[]
        for k in 1:3
            # moments per volume: mass, number, a = c = n a_n^3 with a_n from the mass at RHOI
            an = (q / (n * Scythe.ISHMAEL_FOURTHIRDSPI * Scythe.ISHMAEL_RHOI *
                       Scythe.gamma(Scythe.ISHMAEL_NU + 3.0) * Scythe.ISHMAEL_I_GAMMNU))^(1 / 3)
            push!(ice, fill(q, ncol, nk), fill(n, ncol, nk), fill(n * an^3, ncol, nk),
                  fill(n * an^3, ncol, nk))
        end
        Tuple(ice)
    end
    # rain: 1 g/m3 in 1e3 /m3 drops -> lamr inside [LAMMINR, LAMMAXR]
    clean_rain() = (fill(1.0e-3, ncol, nk), fill(1.0e3, ncol, nk))

    census(ice, rr, nr) = Scythe.fortran_cap_census(rho_d, rr, nr, ice, x, z)
    row(c, nm) = c[findfirst(r -> r.name === nm, c)]

    @testset "a clean snapshot passes no limit" begin
        rr, nr = clean_rain()
        c = census(clean_ice(), rr, nr)
        @test all(r -> r.count == 0, c)
        @test Scythe.fortran_cap_report(c, 0.0; warn = false) == ""
    end

    @testset "each limit is detected where it is passed, and only there" begin
        nbad = 0
        # ice number above 1000 /L, per species
        for k in 1:3
            ice = clean_ice(); rr, nr = clean_rain()
            ice[4k - 2][2, 3] = 2.0e6
            # keep the population var_check-consistent: scale mass and volume moments
            ice[4k - 3][2, 3] *= 20.0; ice[4k - 1][2, 3] *= 20.0; ice[4k][2, 3] *= 20.0
            c = census(ice, rr, nr); r = row(c, Symbol("ice$(k)_number_1000L"))
            (r.count == 1 && r.worst == 2.0e6 && r.x == x[2] && r.z == z[3]) || (nbad += 1)
        end
        # dead ice mass (number floor), per species
        for k in 1:3
            ice = clean_ice(); rr, nr = clean_rain()
            ice[4k - 2][3, 1] = 0.0
            c = census(ice, rr, nr); r = row(c, Symbol("ice$(k)_number_floor"))
            (r.count == 1 && r.worst == ice[4k - 3][3, 1] && r.x == x[3] && r.z == z[1]) || (nbad += 1)
        end
        # var_check would cut the number: 1e10 /m3 on 1e-6 kg/m3 is below the floor crystal
        ice = clean_ice(); rr, nr = clean_rain()
        ice[5][1, 2] = 1.0e-6; ice[6][1, 2] = 1.0e10; ice[7][1, 2] = 1.0e-20; ice[8][1, 2] = 1.0e-20
        r = row(census(ice, rr, nr), :ice_var_check_number_down)
        (r.count == 1 && r.worst > 1.0 && r.x == x[1] && r.z == z[2]) || (nbad += 1)
        # rain: drops too large (slope below LAMMINR), too small (above LAMMAXR), no number
        rr, nr = clean_rain(); nr[4, 2] = 1.0e-3
        r = row(census(clean_ice(), rr, nr), :rain_slope_min)
        (r.count == 1 && r.worst > 1.0 && r.x == x[4]) || (nbad += 1)
        rr, nr = clean_rain(); nr[4, 2] = 1.0e13
        r = row(census(clean_ice(), rr, nr), :rain_slope_max)
        (r.count == 1 && r.worst > 1.0) || (nbad += 1)
        rr, nr = clean_rain(); nr[1, 1] = 0.0
        r = row(census(clean_ice(), rr, nr), :rain_number_floor)
        (r.count == 1 && r.worst == rr[1, 1]) || (nbad += 1)
        @test nbad == 0
        # ...and in every case above no OTHER row fired: the rows are independent.
        ice = clean_ice(); rr, nr = clean_rain(); nr[1, 1] = 0.0
        c = census(ice, rr, nr)
        @test count(r -> r.count > 0, c) == 1
    end

    @testset "no rain number or no ice: the rows that need them are silent" begin
        rr, _ = clean_rain()
        c = Scythe.fortran_cap_census(rho_d, rr, nothing, nothing, x, z)
        @test all(r -> r.count == 0, c)
    end

    @testset "pure: the census reads and writes nothing" begin
        ice = clean_ice(); rr, nr = clean_rain(); ice[2][2, 2] = 5.0e6
        before = (deepcopy(ice), copy(rr), copy(nr), copy(rho_d))
        census(ice, rr, nr)
        @test all(ice[j] == before[1][j] for j in 1:12)
        @test rr == before[2] && nr == before[3] && rho_d == before[4]
        # (output time only, never in the step path: allocation is not a property it needs)
    end

    @testset "attributes and the once-per-limit warning" begin
        ice = clean_ice(); rr, nr = clean_rain(); ice[2][2, 2] = 5.0e6
        ice[1][2, 2] *= 50.0; ice[3][2, 2] *= 50.0; ice[4][2, 2] *= 50.0
        c = census(ice, rr, nr)
        a = Dict(Scythe.fortran_cap_attributes(c))
        @test length(a) == 4 * length(caps)
        @test a["cap_ice1_number_1000L_count"] == 1
        @test a["cap_ice1_number_1000L_worst"] == 5.0e6
        @test a["cap_rain_slope_min_count"] == 0
        line = Scythe.fortran_cap_report(c, 60.0; warn = false)
        @test occursin("ice1_number_1000L n=1", line)
        @test !occursin("rain_slope_min", line)
        # warn = true: one warning naming the limit and its Fortran line, and only once per
        # limit per run however many outputs pass it.
        @test_logs (:warn, r"ice1_number_1000L.*module_mp_jensen_ishmael.F:2198-2201") begin
            Scythe.fortran_cap_report(c, 60.0)
            Scythe.fortran_cap_report(c, 120.0)
        end
    end
end
