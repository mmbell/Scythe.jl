# test_netcdf_water_cells.jl -- the FV/DG water in `<t>.nc` (src/water_transport_output.jl): the
# regular grid holds the conservative means of the transport's sub-cells over the output cells,
# on every geometry, single patch and nested, and `netcdf_subcells` writes every sub-cell.

using Test
using Scythe
using Springsteel
using SparseArrays
using SharedArrays
using Distributed
using NCDatasets
using Printf
using Springsteel: NeumannBC, DirichletBC, NaturalBC

include("fvw_model_fixtures.jl")
isdefined(@__MODULE__, :nbr_run) || include("rlr_booking_helpers.jl")

const NWC_GEOMS = [
    ("x-z", (;)),
    ("x-z periodic", (; periodic = true)),
    ("axisymmetric", (; axisym = true)),
    ("RRR", (; rrr = true)),
    ("RRR periodic", (; rrr = true, periodic = true)),
    ("RLR", (; rlr = true)),
    ("RLR capped", (; rlr = true, gpkw = (; max_ring_points = 32))),
    # output finer than the sub-cells, and not commensurate with the spline cells
    ("x-z fine output", (; gpkw = (; i_regular_out = 60, k_regular_out = 101))),
    ("RLR odd output", (; rlr = true, gpkw = (; i_regular_out = 7, j_regular_out = 11, k_regular_out = 10)))]

nwc_tag(lab) = replace(lab, " " => "_", "-" => "")

# a patch with the balanced reference and no perturbation; the FV slots are the test's to fill
function nwc_patch(tmp, lab, kw; mode = :dg_condensate, ice = false, subcells = false, extra = Dict{Symbol,Any}())
    o = merge(Dict{Symbol,Any}(:fortran_cap_warnings => false), extra)
    subcells && (o[:netcdf_subcells] = true)
    model, patch, pts, col = fvm_model(tmp, nwc_tag(lab); mode, ice, extra = o, kw...)
    patch.physical .= 0.0
    return model, patch, pts
end

# a rough non-negative field without symmetry
nwc_rough(n, seed) = [abs(sin(12.9898 * (g + 101 * seed)) * 43758.5453) % 1.0 for g in 1:n]

nwc_write(patch, model, t = 60.0) = (Scythe.write_output(patch, model, t);
                                     joinpath(model.output_dir, "$(t).nc"))

# the content of a file variable by the file's own cell volumes
function nwc_mass(ds, name)
    A = Array(ds[name]); A = ndims(ds[name]) > ndims(ds["cell_area"]) + 1 ? selectdim(A, 1, 1) : A
    a, d = Array(ds["cell_area"]), Array(ds["cell_thickness"])
    return sum(a .* dropdims(sum(A .* reshape(d, ntuple(_ -> 1, ndims(A) - 1)..., :); dims = ndims(A)); dims = ndims(A)))
end

# the transport's content by the model's own quadrature, independent of the output code (per
# radian on the axisymmetric cylinder there, the full annulus in the file)
nwc_full(model) = model.equation_set == "moist_compressible_axisym" ? 2pi : 1.0
nwc_transport_mass(patch, model, s) = nwc_full(model) * sum(fvm_weights(model, patch) .* view(patch.physical, :, s, 1))

@testset "FV/DG water on the output grid" begin
    tmp = mktempdir()

    @testset "$(lab): content, bounds, constants" for (lab, kw) in NWC_GEOMS
        model, patch, pts = nwc_patch(tmp, lab, kw; ice = true)
        named = Scythe.fvw_output_names(model)
        @test sort(first.(named)) == sort(Scythe.fvw_fv_slots(model))
        for (n, (s, name, _)) in enumerate(named)
            patch.physical[:, s, 1] .= 1.0e-3 .* nwc_rough(size(patch.physical, 1), n)
        end
        NCDataset(nwc_write(patch, model), "r") do ds
            for (s, name, _) in named
                m = nwc_transport_mass(patch, model, s)
                @test isapprox(nwc_mass(ds, name), m; rtol = 1e-12)
                @test isapprox(ds[name].attrib["domain_integral"], m; rtol = 1e-12)
                lo, hi = extrema(view(patch.physical, :, s, 1))
                @test ds[name].attrib["subcell_min"] == lo && ds[name].attrib["subcell_max"] == hi
                a, b = extrema(Array(ds[name]))
                @test lo * (1 - 1e-13) <= a && b <= hi * (1 + 1e-13)
            end
            @test isapprox(sum(ds["cell_thickness"][:]), FVM_ZTOP; rtol = 1e-13)
            @test ds.attrib["netcdf_grid"] == "regular"
        end
        # a uniform sub-cell field is uniform in the file, a zero one exactly zero
        patch.physical .= 0.0
        c = Scythe.mc_slot(model.grid_params.vars, "rho_c")
        patch.physical[:, c, 1] .= 1.0e-3
        NCDataset(nwc_write(patch, model, 61.0), "r") do ds
            @test all(v -> isapprox(v, 1.0e-3; rtol = 1e-13), Array(ds["rho_c"]))
            @test all(iszero, Array(ds["rho_r"]))
        end
    end

    @testset "$(lab): one full sub-cell, whichever it is" for (lab, kw) in NWC_GEOMS[1:6]
        model, patch, pts = nwc_patch(tmp, "one " * lab, kw)
        s = Scythe.mc_slot(model.grid_params.vars, "rho_c")
        kDim = model.grid_params.kDim
        x = unique(pts[:, 1]); z = pts[1:kDim, end]
        nq = Scythe.WT_NQ
        map = Scythe.fvw_output_map(patch, model)
        # every sub-cell position inside one spline cell, away from the ends
        for qx in 1:nq, qz in 1:nq
            xs = x[3nq+qx]; zs = z[4nq+qz]
            g = findfirst(r -> pts[r, 1] == xs && pts[r, end] == zs, axes(pts, 1))
            patch.physical[:, s, 1] .= 0.0
            patch.physical[g, s, 1] = 1.0
            NCDataset(nwc_write(patch, model), "r") do ds
                A = Array(ds["rho_c"])
                @test isapprox(nwc_mass(ds, "rho_c"), nwc_transport_mass(patch, model, s); rtol = 1e-12)
                # it lies in the output cells around it and nowhere else
                hit = findall(>(0.0), A)
                @test !isempty(hit)
                xr = Array(ds[NCDatasets.dimnames(ds["rho_c"])[2]]); zr = Array(ds[NCDatasets.dimnames(ds["rho_c"])[end]])
                @test all(I -> abs(xr[I[2]] - xs) <= xr[2] - xr[1] && abs(zr[Tuple(I)[end]] - zs) <= zr[2] - zr[1], hit)
                @test maximum(A) < 1.0
            end
            if lab == "x-z"
                # by hand: the share of each output cell the sub-cell fills
                fx = Scythe.WTAxis(0.0, FVM_SPAN, FVM_NCELL).xf; fz = Scythe.WTAxis(0.0, FVM_ZTOP, FVM_NCELL_K).xf
                i = 3nq + qx; k = 4nq + qz; dx = FVM_SPAN / FVM_NCELL; dz = FVM_ZTOP / FVM_NCELL_K
                share(f, m, p, d) = max(0.0, min(f[m+1], p + d / 2) - max(f[m], p - d / 2)) / d
                NCDataset(joinpath(model.output_dir, "60.0.nc"), "r") do ds
                    xr, zr = Array(ds["x"]), Array(ds["z"])
                    want = [share(fx, i, a, dx) * share(fz, k, b, dz) for a in xr, b in zr]
                    @test maximum(abs.(Array(ds["rho_c"])[1, :, :] .- want)) < 1e-12
                end
            end
        end
    end

    @testset "periodic direction: both ends hold the cell around the seam" begin
        model, patch, pts = nwc_patch(tmp, "seam", (; periodic = true))
        s = Scythe.mc_slot(model.grid_params.vars, "rho_c")
        patch.physical[:, s, 1] .= nwc_rough(size(patch.physical, 1), 3)
        NCDataset(nwc_write(patch, model), "r") do ds
            A = Array(ds["rho_c"])[1, :, :]
            @test A[1, :] == A[end, :]
            # the mean without the duplicate column (the diagnostics' rule) is the domain mean
            d = Array(ds["cell_thickness"])
            @test isapprox(sum(A[1:(end-1), :] * d) / (size(A, 1) - 1) * FVM_SPAN,
                           nwc_transport_mass(patch, model, s); rtol = 1e-12)
        end
    end

    @testset "spline variables untouched, bit for bit ($(lab))" for (lab, kw) in NWC_GEOMS[[1, 3, 4, 6]]
        model, patch, pts, col = fvm_model(tmp, "spl" * nwc_tag(lab); mode = :dg_condensate, kw...)
        seedkw = Base.structdiff((; kw...), (; gpkw = nothing))
        raw = fvm_seed!(patch, pts, model, col; seedkw...)
        V = model.grid_params.vars
        for s in Scythe.fvw_fv_slots(model)
            patch.physical[:, s, 1] .= raw[:, s, 1]
        end
        before = (copy(patch.spectral), copy(patch.physical))
        reg = Springsteel.regularGridTransform(patch, Springsteel.getRegularGridpoints(patch))
        NCDataset(nwc_write(patch, model), "r") do ds
            for (name, v) in (("p_prime", "p"), ("rho_d_prime", "rho_d"), ("Q_ss_prime", "Q_ss"),
                              ("rho_v_prime", "rho_v"), ("u", "u"), ("w", "w"), ("v", "v"))
                haskey(ds, name) || continue
                A = Array(ds[name])
                flat = vec(permutedims(selectdim(A, 1, 1), reverse(1:(ndims(A)-1))))
                @test flat == reg[:, Scythe.mc_slot(V, v), 1]
            end
        end
        # writing changes nothing of the model
        @test patch.spectral == before[1] && patch.physical == before[2]
    end

    @testset "spline water: the file has no FV additions" begin
        model, patch, pts, col = fvm_model(tmp, "splinewater"; fv = false)
        fvm_seed!(patch, pts, model, col)
        NCDataset(nwc_write(patch, model), "r") do ds
            @test !haskey(ds, "cell_area") && !haskey(ds, "cell_thickness")
            @test !haskey(ds.attrib, "fv_water_on_grid") && !haskey(ds["rho_c"].attrib, "cell_methods")
        end
    end

    @testset "the vapor as an FV slot: the mean of the total" begin
        model, patch, pts = nwc_patch(tmp, "vapor", (;); mode = :dg)
        s = Scythe.mc_slot(model.grid_params.vars, "rho_v")
        patch.physical[:, s, 1] .= 1.0e-4 .* nwc_rough(size(patch.physical, 1), 5)
        ctx = Scythe.netcdf_output_context(patch, model)
        full = view(patch.physical, :, s, 1) .+ repeat(ctx.vapor_sub, size(patch.physical, 1) ÷ length(ctx.vapor_sub))
        NCDataset(nwc_write(patch, model), "r") do ds
            @test isapprox(nwc_mass(ds, "rho_v"), sum(fvm_weights(model, patch) .* full); rtol = 1e-12)
        end
    end

    @testset "netcdf_subcells round-trips every sub-cell ($(lab))" for (lab, kw) in NWC_GEOMS[[1, 3, 4, 6, 7]]
        model, patch, pts = nwc_patch(tmp, "sub " * lab, kw; ice = true, subcells = true)
        kDim = model.grid_params.kDim
        named = Scythe.fvw_output_names(model)
        for (n, (s, _, _)) in enumerate(named)
            patch.physical[:, s, 1] .= nwc_rough(size(patch.physical, 1), n)
        end
        NCDataset(nwc_write(patch, model), "r") do ds
            g = ds.group["subcells"]
            @test Array(g["z"]) == pts[1:kDim, end]
            for (s, name, _) in named
                A = Array(g[name])                                   # (horizontal..., z), i outer
                @test vec(permutedims(A, reverse(1:ndims(A)))) == patch.physical[:, s, 1]
                @test isapprox(nwc_mass(g, name), nwc_transport_mass(patch, model, s); rtol = 1e-12)
            end
            if haskey(g, "radius")
                @test Array(g["radius"]) == pts[1:kDim:end, 1]
                @test Array(g["azimuth"]) ≈ rad2deg.(pts[1:kDim:end, 2])
                @test Array(g["ring"]) == [findfirst(==(r), unique(pts[:, 1])) for r in pts[1:kDim:end, 1]]
            elseif haskey(g, "y")
                @test vec([y for y in Array(g["y"]), x in Array(g["x"])]) == pts[1:kDim:end, 2]
                @test vec([x for y in Array(g["y"]), x in Array(g["x"])]) == pts[1:kDim:end, 1]
            else
                @test Array(g["x"]) == pts[1:kDim:end, 1]
            end
        end
    end

    @testset "netcdf_subcells: refusals and the config key" begin
        ok(o) = (model = first(fvm_model(tmp, "opt"; mode = :dg_condensate, extra = o)); Scythe.validate_output_options(model))
        @test ok(Dict{Symbol,Any}(:netcdf_subcells => true)) === nothing
        @test_throws "Bool" ok(Dict{Symbol,Any}(:netcdf_subcells => 1))
        @test_throws ":netcdf" ok(Dict{Symbol,Any}(:netcdf_subcells => true, :output_formats => [:csv]))
        m = first(fvm_model(tmp, "optspl"; fv = false, extra = Dict{Symbol,Any}(:netcdf_subcells => true)))
        @test_throws "spline water has none" Scythe.validate_output_options(m)
        case = joinpath(pkgdir(Scythe), "simulations", "ocean_warm_bubble", "scythe_config.toml")
        base = load_config(case)
        on = load_config(case; set = ["output.netcdf_subcells=true"])
        @test build_model(on).options[:netcdf_subcells] === true
        @test !haskey(build_model(base).options, :netcdf_subcells)
        @test !occursin("netcdf_subcells", Scythe.canonical_toml(base)) &&
              occursin("netcdf_subcells = true", Scythe.canonical_toml(on))
        path = write_config(on, joinpath(tmp, "on.toml"))
        @test load_config(path) == on
    end
end

# nests: every patch's file through the nested driver, against the master's own state and the
# FV census line of the same time
@testset "FV/DG water on the output grid: nests" begin
    added = addprocs(2; exeflags = ["--project=$(Base.active_project())", "--threads=1"])
    try
        @everywhere added using Springsteel
        @everywhere added using Scythe
        tmp = mktempdir()
        for geom in ("RiRk", "RLR")
            r = nbr_run(joinpath(tmp, geom), "pair"; wpp = [1, 1], geom, sym = geom == "RiRk",
                        extra = ["output.netcdf_subcells=true"])
            cfg = nbr_cfg(joinpath(tmp, geom), "pair"; geom)
            edge = cfg.grid.boundaries[2]
            t = cfg.run.integration_time
            per = geom == "RiRk" ? 2pi : 1.0          # the axisymmetric census is per radian
            for (i, dir) in enumerate(r.dirs[1])
                line = last(filter(l -> occursin("Scythe: FV water:", l), readlines(joinpath(dir, "scythe_out.log"))))
                W = parse(Float64, match(r"domain FV water (\S+)", line)[1])
                NCDataset(joinpath(dir, "$(t).nc"), "r") do ds
                    g = ds.group["subcells"]
                    rad = Array(g[haskey(g, "radius") ? "radius" : "x"])
                    nominal = i == 1 ? rad .< edge : rad .> edge
                    file = 0.0; census = 0.0
                    for name in ("rho_c", "rho_r")
                        A = Array(g[name])
                        @test vec(permutedims(A)) == r.physical[i][:, r.vars[name], 1]
                        m = nwc_mass(g, name)
                        @test m > 0.0
                        @test isapprox(nwc_mass(ds, name), m; rtol = 1e-12)
                        file += m
                        census += sum((Array(g["cell_area"]).*(A*Array(g["cell_thickness"])))[nominal])
                    end
                    @printf("  %s patch %d: file %.6e, nominal region %.6e, FV census %.6e\n", geom, i, file, census, W * per)
                    @test isapprox(census, W * per; rtol = 1e-10)
                end
            end
        end
    finally
        rmprocs(added)
    end
end
