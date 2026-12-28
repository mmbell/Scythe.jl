# The conservative interface bookings on the Fourier-ring cylinder RLR (spline r, Fourier azimuth,
# spline z). The scheme is src/nest_interface_bookings.jl's (variant K5p, the fixed-temperature
# partner; read its header first); this file holds what the ring geometry changes. Record:
# reference/session_2026-11_psd_aerosol/rlr_nest_bookings/RESULTS.txt.
#
# BLOCKS. The B-vector of a slot is stored per vertical block z AND azimuthal slot s (s = 1: k = 0;
# 2k, 2k + 1: the cosine and sine of k). The refit is linear in each, so the RiRk block index z
# becomes the pair (s, z), `b = (z - 1) nsb + s` with `nsb = 1 + 2 kb`. The census integral is
# 2 pi times the sum of the k = 0 blocks; the k >= 1 blocks carry the azimuthal position of a booking.
#
# WHICH k ARE BOOKED: k <= kb, the ring-coupling cap k_c of the interface (`couple_kmax`), below
# which the two patches exchange their state. Above it they do not, there is no agreed flux, and
# nothing is booked; the partner's loads stop at k_c too, so the loop the cap cuts stays cut.
#
# TERMS (per booked slot, block and interface; f = b_0 + 2 sum_k (b_R cos k lam - b_I sin k lam)):
#   ff   the face contribution. The product (qbar + q') u is formed at x_I on an azimuthal grid that
#        holds it alias-free, from the wavenumbers every ring of the patch's nominal cell next to the
#        junction carries (kf), and projected on k <= kb. The dynamics form it at the ring points with
#        each ring's own truncation: where all rings of a cell carry k the radial sum telescopes to
#        the face; a k only some of them carry does not, and stays in the dynamics' own residual.
#   T    the collar transfer: the collar rings' end state (summed by the tiles that own them) minus the
#        refit's integral over them.
#   Pin  k = 0: I_tot.a - sum B, as on RiRk. k >= 1: I_tot.(a - a_free), a_free the fit with the R3X
#        sides freed: there the axis BC admits no constant, so I_tot.a - sum B would contain an axis
#        term that is not made at the interface.
#   shape  the `:local` direction of src/nest_mass_refit.jl per azimuthal slot, with the slot's own
#        spline (axis BC per wavenumber, `wavenumber_cut`).
#   partner  p and Q_ss at fixed temperature, at the ring points of the parent's interface zone.
#
# Ring counts, capacities, azimuths and radii are read from the grid, so capped rings need nothing
# special. Everything runs on the group master except the collar share (whole rings per tile).

"""
    NEST_BOOKS_RING_KMAX

Study and test switch (`Ref{Int}`, default no limit): the largest wavenumber the RLR bookings carry is
`min(couple_kmax, NEST_BOOKS_RING_KMAX[])`; 0 books the ring mean only. Set on every group master.
"""
const NEST_BOOKS_RING_KMAX = Ref(typemax(Int))

# ── Linear functionals of a slot's refit, per azimuthal slot ─────────────────────────────────

"""
`nf` linear functionals F of the refitted coefficients of one state slot, evaluated without a solve:
`F . a = G' B + H' ahat`, `G = SA(F, 0)`, `H = F - pq G` (src/nest_mass_refit.jl). The splines of
azimuthal slots with equal parameters share a matrix pair; `runs` lists (pair, azimuthal slots).
"""
struct NBRingFun
    nsl::Int                               # azimuthal slots carried: 1 + 2K
    runs::Vector{Tuple{Int,UnitRange{Int}}}
    G::Vector{Matrix{Float64}}             # [bI, nf]
    H::Vector{Matrix{Float64}}
    hasahat::Bool
end

# the radial spline of azimuthal slot s of state column v
_nbr_spline(patch, v::Int, s::Int) = s == 1 ? patch.ibasis.data[1, v] :
    Springsteel._wn_spline(patch.ibasis, iseven(s) ? 2 : 3, v, s ÷ 2)

# (splines, group of each azimuthal slot): slots with equal spline parameters form one group
function _nbr_groups(patch, v::Int, nsl::Int)
    sps = CubicBSpline.Spline1D[]
    gid = zeros(Int, nsl)
    for s in 1:nsl
        sp = _nbr_spline(patch, v, s)
        g = findfirst(q -> q === sp || q.params == sp.params, sps)
        g === nothing && (push!(sps, sp); g = length(sps))
        gid[s] = g
    end
    return sps, gid
end

function _nbr_runs(gid::Vector{Int})
    runs = Tuple{Int,UnitRange{Int}}[]
    a = 1
    for s in 2:(length(gid) + 1)
        if s > length(gid) || gid[s] != gid[a]
            push!(runs, (gid[a], a:(s - 1)))
            a = s
        end
    end
    return runs
end

"""
    _nbr_fun(patch, v, K, F; free = nothing) -> NBRingFun

The functionals `F` (`[bI, nf]`) of slot `v` for the wavenumbers `0:K`. `free = (left, right)`
frees those R3X sides (`nest_border_free_spline`): the functionals of the patch's own fit.
"""
function _nbr_fun(patch, v::Int, K::Int, F::Matrix{Float64}; free = nothing)
    sps, gid = _nbr_groups(patch, v, 1 + 2K)
    G = Matrix{Float64}[]; H = Matrix{Float64}[]
    free === nothing || (sps = [nest_border_free_spline(sp, free...) for sp in sps])
    ha = CubicBSpline._has_ahat(first(sps))
    for sp in sps
        isempty(sp.lower) || error("nest_interface_bookings: an i-direction positivity bound (a nonlinear fit)")
        CubicBSpline._has_ahat(sp) == ha || error("nest_interface_bookings: azimuthal slots with and without border data")
        g = similar(F); pq = Matrix(sp.pq)
        for f in axes(F, 2)
            g[:, f] .= _nmr_sa0(sp, F[:, f])
        end
        h = F .- pq * g
        let b = [sin(0.7m) + 0.1m for m in axes(F, 1)], ah = zeros(size(F, 1))
            haskey(sp.params.BCL, "R3X") && (ah[1:3] .= [0.3, -0.2, 0.1])
            haskey(sp.params.BCR, "R3X") && (ah[(end - 2):end] .= [0.2, 0.1, -0.4])
            a = CubicBSpline.SAtransform(sp, b, ah)
            ex = F' * a; fast = g' * b .+ h' * ah
            maximum(abs.(ex .- fast)) <= 1e-10 * (maximum(abs, ex) + norm(F) * norm(b)) || error(
                "nest_interface_bookings: solve-free functional check failed (slot column $v)")
        end
        push!(G, g); push!(H, h)
    end
    return NBRingFun(1 + 2K, _nbr_runs(gid), G, H, ha)
end

"""
    _nbr_apply!(out, f, B, v, ah, bI, nz, nslz) -> out

`out[:, (z - 1) f.nsl + s] = F . a` of the refit of slot `v` of `B` (all vertical blocks `z`, azimuthal
slots `s <= f.nsl`), `ah` the patch's registry of border data (one column per stored block), `nslz`
the azimuthal slots the patch stores per vertical block.
"""
function _nbr_apply!(out::AbstractMatrix{Float64}, f::NBRingFun, B::Matrix{Float64}, v::Int,
                     ah::Union{Nothing,Matrix{Float64}}, bI::Int, nz::Int, nslz::Int)
    for z in 1:nz, (g, r) in f.runs
        o = (z - 1) * nslz
        dst = view(out, :, ((z - 1) * f.nsl) .+ r)
        src = reshape(view(B, ((o + first(r) - 1) * bI + 1):((o + last(r)) * bI), v), bI, length(r))
        mul!(dst, transpose(f.G[g]), src)
        (f.hasahat && ah !== nothing) &&
            mul!(dst, transpose(f.H[g]), view(ah, :, (o + first(r)):(o + last(r))), 1.0, 1.0)
    end
    return out
end

# ── Azimuthal synthesis and projection ───────────────────────────────────────────────────────

# values at the azimuths lam from the slots of k <= K: [N, 1 + 2K]
function _nbr_syn(lam::AbstractVector{Float64}, K::Int)
    S = ones(length(lam), 1 + 2K)
    for k in 1:K
        S[:, 2k] .= 2.0 .* cos.(k .* lam)
        S[:, 2k + 1] .= -2.0 .* sin.(k .* lam)
    end
    return S
end

# the slots of k <= K of values on the equispaced ring lam, zero above the ring's own kmax: [1 + 2K, N]
function _nbr_proj(lam::AbstractVector{Float64}, K::Int, kmax::Int)
    N = length(lam)
    P = zeros(1 + 2K, N)
    P[1, :] .= 1.0 / N
    for k in 1:min(K, kmax)
        P[2k, :] .= cos.(k .* lam) ./ N
        P[2k + 1, :] .= -sin.(k .* lam) ./ N
    end
    return P
end

# ── Per-patch data ───────────────────────────────────────────────────────────────────────────

"""One ring of a parent's interface zone (the partner's points)."""
struct NBRingZone
    N::Int
    K::Int                         # wavenumbers of the state read there (the ring's kmax)
    synK::Matrix{Float64}          # [N, 1 + 2K]
    synb::Matrix{Float64}          # [N, nsb]
    projc::Matrix{Float64}         # [1 + 2 k_c, N]
    g::Matrix{Float64}             # [nsb, booked slot]: the shape's value at this ring
    p::Matrix{Float64}             # [N, kD] at the state that starts the step: p',
    rd::Matrix{Float64}            # rho_d',
    nv::Matrix{Float64}            # the vapor slot
end

"""One interface side of an RLR patch, as the bookings see it (`NBSide`'s ring counterpart)."""
struct NBRingSide
    kind::Symbol
    xI::Float64
    sgn::Float64
    fac::Float64
    link::Int
    kb::Int                        # booked wavenumbers k <= kb
    nsb::Int                       # 1 + 2 kb
    kf::Int                        # wavenumbers of the state at the face
    face::Vector{NBRingFun}        # per `evals` entry: the value at x_I
    syn::Matrix{Float64}           # [n, 1 + 2 kf] and
    proj::Matrix{Float64}          # [nsb, n] on the face's azimuthal grid
    err::Vector{NBRingFun}         # per booked slot: I_tot.a (:pin), I_col.a (:collar)
    free::Vector{NBRingFun}        # :pin: I_tot.a_free
    D::Array{Float64,3}            # :collar: [m, s, booked slot] the shape's B, and
    Fg::Matrix{Float64}            # [s, booked slot] its nominal integral
    kc::Int                        # the ring-coupling cap (the partner's loads)
    rings::Vector{NBRingZone}      # :collar
    state::Vector{NBRingFun}       # :collar: p, rho_d, vapor at the zone's rings
    hp::Matrix{Float64}            # :collar: [m, ring] radial loads of a unit value, p and
    hq::Matrix{Float64}            # Q_ss
end

"""
    NestRingBooks

`NestBooks` on RLR: the same per-step quantities with the block index `b = (z - 1) nsb + s` of the side.
"""
mutable struct NestRingBooks <: AbstractNestBooks
    names::Vector{String}
    slots::Vector{Int}
    cat::Vector{Symbol}
    cfac::Vector{Float64}
    work::Vector{Bool}
    qbar::Matrix{Float64}
    vp::Int; vq::Int; vd::Int; vv::Int
    sd::Int; sv::Int
    pbar::Vector{Float64}; rdbar::Vector{Float64}; nvbar::Vector{Float64}
    vtr::Symbol; vmu::Float64
    sides::Vector{NBRingSide}
    nz::Int; nslz::Int; bI::Int; kD::Int
    ts::Float64
    evals::Vector{Int}                # state columns at x_I: u, p, the booked slots
    kop::Dict{Int,Matrix{Float64}}    # per state column: vertical fit-and-evaluate operator [k, z]
    Phi::Array{Float64,3}             # [b, s, side]
    hist::Array{Float64,4}
    ff::Array{Float64,3}
    Eside::Array{Float64,3}           # [b, s, side]: T-like side errors (`_nb_side_error`)
    colshare::Array{Float64,3}        # [b, s, side]
    gain::Array{Float64,3}            # [b, s, side]: pin error the load does not show (vapor_refit_rlr.jl)
    share_jobs::Vector{Tuple{Int,Int,Vector{Tuple{Int,Int,Int,Float64}}}}  # (worker, side, rings (row, N, kmax, weight))
    nstep::Int
    win::Array{Float64,4}
    last_up::Array{Float64,4}
    recv::Array{Float64,4}
    own_prev::Array{Float64,3}
    add::Array{Float64,3}
    tns::Vector{Float64}
end

_nb_side_error(nb::NestRingBooks, d::Int) = view(nb.Eside, :, :, d)
nest_books_need_physical(::NestRingBooks) = false

"The booked wavenumbers of an RLR interface with ring-coupling cap `kc`."
nest_books_ring_kb(kc::Int) = min(kc, NEST_BOOKS_RING_KMAX[])

function _nest_ring_books_setup(patch, model, parent_links, child_links, inj_maps, workerids)
    NEST_BOOKS_HOLD === :T || error("nest_interface_bookings on RLR: only the fixed-temperature partner is built")
    o = model.options
    gp = model.grid_params
    vars = gp.vars
    ref = _nb_reference(model, workerids)
    names, slots = ref.names, ref.slots
    ns = length(slots)
    nz = gp.b_kDim; kD = gp.kDim
    sp1 = patch.ibasis.data[1, slots[1]]
    bI = length(sp1.b)
    nslz = 1 + 2 * (patch.params.iDim + patch.params.patchOffsetL)
    size(patch.spectral, 1) == bI * nslz * nz || error("nest_interface_bookings: unexpected RLR spectral layout")
    nr = patch.params.iDim
    ring = [patch.jbasis.data[r, 1] for r in 1:nr]
    kmax = [q.params.kmax for q in ring]
    row0 = cumsum(vcat(1, [kD * q.params.yDim for q in ring]))       # first patch row of every ring
    ring_of(row) = searchsortedlast(row0, row)
    xs = sp1.mishPoints
    mub = sp1.params.mubar
    radial = sp1.params.weight === :radial
    radial || error("nest_interface_bookings on RLR needs the radially weighted fit (i_weight = :radial)")
    evals = unique(vcat([vars["u"], vars["p"]], slots))
    kop = Dict(v => _nb_kop(patch.kbasis.data[v], kD, nz) for v in unique(vcat(evals, [vars["Q_ss"]])))
    wtot = vec(sum(sp1._sb_matrix; dims = 1))                        # radial quadrature weights (radius included)
    pinL, pinR = _r3x_side_left(gp), _r3x_side_right(gp)
    unitload(v, m) = CubicBSpline.SBtransform(patch.ibasis.data[1, v].params, m)
    value_at(v, x) = [(e = zeros(bI); e[m] = 1.0;
                       CubicBSpline.SItransform(patch.ibasis.data[1, v].params, e, x, 0)) for m in 1:bI]
    face_data(x, rings) = (kf = minimum(kmax[r] for r in rings);
                           (kf, [_nbr_fun(patch, v, kf, reshape(value_at(v, x), bI, 1)) for v in evals]))
    face_grid(kf, kb) = (n = 2kf + kb + 2; lam = [2π * (j - 1) / n for j in 1:n];
                         (_nbr_syn(lam, kf), _nbr_proj(lam, kb, kb)))
    none = NBRingFun[]
    sides = NBRingSide[]
    jobs = Tuple{Int,Int,Vector{Tuple{Int,Int,Int,Float64}}}[]
    collar_of(cl) = sort(unique(ring_of.(cl.collar_rows)))
    incollar = falses(nr)
    for cl in child_links
        incollar[collar_of(cl)] .= true
    end
    zoneused = Set{Int}()
    for (li, pl) in enumerate(parent_links)
        side = pl.meta.secondary_side
        (side === :right ? pinR : pinL) || error("nest_interface_bookings: the $(side) side is not R3X")
        x = side === :right ? gp.iMax : gp.iMin
        kb = nest_books_ring_kb(pl.couple_kmax)
        kf, face = face_data(x, side === :right ? ((nr - mub + 1):nr) : (1:mub))
        syn, proj = face_grid(kf, kb)
        Ftot = [reshape(unitload(v, ones(nr)), bI, 1) for v in slots]
        push!(sides, NBRingSide(:pin, x, side === :right ? -1.0 : 1.0, x, li, kb, 1 + 2kb, kf, face, syn, proj,
                                [_nbr_fun(patch, v, kb, F) for (v, F) in zip(slots, Ftot)],
                                [_nbr_fun(patch, v, kb, F; free = (pinL, pinR)) for (v, F) in zip(slots, Ftot)],
                                zeros(0, 0, 0), zeros(0, 0), pl.couple_kmax, NBRingZone[], none,
                                zeros(0, 0), zeros(0, 0)))
    end
    dx = (gp.iMax - gp.iMin) / gp.num_cells
    for (li, cl) in enumerate(child_links)
        cr = collar_of(cl)
        cr == collect(first(cr):last(cr)) && length(cr) == mub || error("nest_interface_bookings: the collar is not one cell of rings")
        left = first(cr) == 1
        x = left ? gp.iMin + dx : gp.iMax - dx
        kb = nest_books_ring_kb(cl.couple_kmax); nsb = 1 + 2kb
        kf, face = face_data(x, left ? (last(cr) .+ (1:mub)) : (first(cr) .- (1:mub)))
        syn, proj = face_grid(kf, kb)
        mcol = zeros(nr); mcol[cr] .= 1.0
        err = [_nbr_fun(patch, v, kb, reshape(unitload(v, mcol), bI, 1)) for v in slots]
        # the :local direction and its nominal integral, per azimuthal slot; its values at the rings
        Z = nest_mass_local_zone(sp1.params.num_cells, left ? :left : :right, :collar)
        (first(Z) >= 1 && last(Z) <= bI && isempty(intersect(zoneused, Z))) || error(
            "nest_interface_bookings: the booking zones of this patch ($(sp1.params.num_cells) cells) overlap or leave it; widen the patch")
        union!(zoneused, Z)
        D = zeros(bI, nsb, ns); Fg = zeros(nsb, ns); g = zeros(nr, nsb, ns)
        for (si, v) in enumerate(slots)
            Inom = unitload(v, Float64.(.!incollar))
            sps, gid = _nbr_groups(patch, v, nsb)
            for (gi, sp) in enumerate(sps)
                pq = Matrix(sp.pq)
                da = zeros(bI); da[Z] .= pq[Z, Z] \ Inom[Z]
                Dd = pq * da
                a = _nmr_sa0(sp, Dd)
                norm(a .- da) <= 1e-9 * norm(da) || error(
                    "nest_interface_bookings: the booking zone at x = $(x) touches a boundary-folded or pinned " *
                    "coefficient ($(sp1.params.num_cells) cells); the patch is too narrow")
                vals = CubicBSpline.SItransform(sp.params, da)
                for s in findall(==(gi), gid)
                    D[:, s, si] .= Dd; Fg[s, si] = dot(Inom, a); g[:, s, si] .= vals
                end
            end
        end
        zr = findall(r -> any(!iszero, view(g, r, :, :)), 1:nr)
        kc = cl.couple_kmax
        rings = map(zr) do r
            lam = Vector{Float64}(ring[r].mishPoints); N = length(lam)
            NBRingZone(N, kmax[r], _nbr_syn(lam, kmax[r]), _nbr_syn(lam, kb), _nbr_proj(lam, kc, kmax[r]),
                       g[r, :, :], zeros(N, kD), zeros(N, kD), zeros(N, kD))
        end
        kst = maximum(kmax[zr])
        at(v) = reduce(hcat, [value_at(v, xs[r]) for r in zr])
        state = [_nbr_fun(patch, v, kst, at(v)) for v in (vars["p"], vars["rho_d"], ref.vv)]
        Hx(v) = reduce(hcat, [(e = zeros(nr); e[r] = 1.0; unitload(v, e)) for r in zr])
        push!(sides, NBRingSide(:collar, x, left ? 1.0 : -1.0, x, li, kb, nsb, kf, face, syn, proj, err, none, D, Fg,
                                kc, rings, state, Hx(vars["p"]), Hx(vars["Q_ss"])))
        for (w, sel, local_rows) in inj_maps[li]
            prow = cl.collar_rows[sel]
            rj = Tuple{Int,Int,Int,Float64}[]
            for r in sort(unique(ring_of.(prow)))
                i = findfirst(==(row0[r]), prow)
                (i === nothing || count(p -> ring_of(p) == r, prow) != kD * ring[r].params.yDim) &&
                    error("nest_interface_bookings: worker $(w) does not own whole collar rings")
                push!(rj, (local_rows[i], ring[r].params.yDim, kmax[r], wtot[r]))
            end
            push!(jobs, (w, length(sides), rj))
        end
    end
    nb_ = nz * maximum(s.nsb for s in sides)
    np = max(length(parent_links), 1); nc = max(length(child_links), 1); nsd = length(sides)
    nb = NestRingBooks(names, slots, ref.cat, ref.cfac, ref.work, ref.qbar,
                       vars["p"], vars["Q_ss"], vars["rho_d"], ref.vv, ref.sd, ref.sv,
                       ref.pbar, ref.rdbar, ref.nvbar, ref.vtr, ref.vmu, sides, nz, nslz, bI, kD, model.ts,
                       evals, kop, zeros(nb_, ns, nsd), zeros(nb_, ns, nsd, 3), zeros(nb_, ns, nsd),
                       zeros(nb_, ns, nsd), zeros(nb_, ns, nsd), zeros(nb_, ns, nsd), jobs, 0,
                       zeros(nb_, ns, np, 2), zeros(nb_, ns, np, 2), zeros(nb_, ns, nc, 2), zeros(nb_, ns, nc),
                       zeros(nb_, ns, nsd), zeros(3))
    _nb_restore!(nb, model)
    println("nest_interface_bookings: slots $(join(names, ", ")), sides " *
            join(["$(s.kind)@x=$(s.xI) (k <= $(s.kb), face k <= $(s.kf)" *
                  (s.kind === :collar ? ", $(length(s.rings)) partner rings)" : ")") for s in sides], ", "))
    return nb
end

# ── The collar share ─────────────────────────────────────────────────────────────────────────

"""
    nest_ring_collar_share(mtile, slots, rings, kb, nz) -> [nz (1 + 2 kb), nslots]

ON THE WORKER, after `calcTendency`: the end state's integral over the collar rings this tile owns, per
booked slot, vertical block and azimuthal slot. `rings` lists (tile row of the ring's first point,
points, ring kmax, radial weight).
"""
function nest_ring_collar_share(mtile, slots::Vector{Int}, rings, kb::Int, nz::Int)
    kD = mtile.tile.params.kDim
    nsb = 1 + 2kb
    out = zeros(nsb, nz, length(slots))
    for (r0, N, km, W) in rings
        lam = [mtile.tilepoints[r0 + (l - 1) * kD, 2] for l in 1:N]
        P = _nbr_proj(lam, kb, km)
        for (si, v) in enumerate(slots)
            ph = reshape(mtile.tile.physical[r0:(r0 + N * kD - 1), v, 1], kD, N)
            out[:, :, si] .+= W .* (P * transpose(mtile.tile.kbasis.data[v]._sb_matrix * ph))
        end
    end
    return reshape(out, nsb * nz, length(slots))
end

function nest_books_gather!(nb::NestRingBooks)
    fill!(nb.colshare, 0.0)
    for (w, d, rings) in nb.share_jobs
        kb = nb.sides[d].kb
        out = fetch(get_from(w, :(Scythe.nest_ring_collar_share(mtile, $(nb.slots), $(rings), $(kb), $(nb.nz)))))
        out isa Exception && throw(out)
        @views nb.colshare[axes(out, 1), :, d] .+= out
    end
    return nb
end

# ── The face flux and the zone state ─────────────────────────────────────────────────────────

# vertical fit's response to its own border data (0 unless the k spline carries one)
function _nbr_k0(kcol, kD::Int)
    (CubicBSpline._has_ahat(kcol) && any(!iszero, kcol.ahat)) || return zeros(kD)
    return CubicBSpline.SItransform(kcol.params, CubicBSpline.SAtransform(kcol, zeros(length(kcol.b)), collect(kcol.ahat)))
end

# the plain Matrix behind a B-array (BLAS needs it)
_nbr_mat(B::Matrix{Float64}) = B
_nbr_mat(B) = sdata(B)::Matrix{Float64}

function nest_books_phi!(nb::NestRingBooks, patch, B0::AbstractMatrix{Float64})
    t0 = time_ns()
    B = _nbr_mat(B0)
    for (d, s) in enumerate(nb.sides)
        V = map(enumerate(nb.evals)) do (e, v)
            C = zeros(1, nb.nz * (1 + 2 * s.kf))
            _nbr_apply!(C, s.face[e], B, v, Springsteel._wavenumber_ahat_matrix(patch, v), nb.bI, nb.nz, nb.nslz)
            # [azimuth, k]
            (s.syn * (reshape(C, :, nb.nz) * transpose(nb.kop[v]))) .+ transpose(_nbr_k0(patch.kbasis.data[v], nb.kD))
        end
        U = V[1]; P = V[2]                      # evals starts with u, p
        for (si, v) in enumerate(nb.slots)
            q = V[findfirst(==(v), nb.evals)] .+ transpose(view(nb.qbar, :, si))
            nb.work[si] && (q .+= P)
            F = (s.proj * (q .* U)) * transpose(patch.kbasis.data[v]._sb_matrix)      # [s, z]
            @views nb.Phi[1:length(F), si, d] .= s.fac .* vec(F)
        end
        # the zone's state for the partner of the step this state starts
        isempty(s.rings) || _nbr_state!(nb, s, patch, B)
    end
    nb.tns[NB_T_FACE] += time_ns() - t0
    return nb
end

function _nbr_state!(nb::NestRingBooks, s::NBRingSide, patch, B::Matrix{Float64})
    nsl = first(s.state).nsl
    C = zeros(length(s.rings), nb.nz * nsl)
    for (j, (v, fld)) in enumerate(((nb.vp, :p), (nb.vd, :rd), (nb.vv, :nv)))
        _nbr_apply!(C, s.state[j], B, v, Springsteel._wavenumber_ahat_matrix(patch, v), nb.bI, nb.nz, nb.nslz)
        k0 = transpose(_nbr_k0(patch.kbasis.data[v], nb.kD)); Kt = transpose(nb.kop[v])
        for (q, r) in enumerate(s.rings)
            Cq = reshape(C[q, :], nsl, nb.nz)
            (getfield(r, fld)::Matrix{Float64}) .= (r.synK * (view(Cq, 1:(1 + 2 * r.K), :) * Kt)) .+ k0
        end
    end
    return nothing
end

# ── The bookings ─────────────────────────────────────────────────────────────────────────────

# this step's side errors: Pin on a child side, the collar transfer T on a parent side
function _nbr_side_errors!(nb::NestRingBooks, B::Matrix{Float64}, patch)
    fill!(nb.Eside, 0.0)
    for (d, s) in enumerate(nb.sides), (si, v) in enumerate(nb.slots)
        n = nb.nz * s.nsb
        ah = Springsteel._wavenumber_ahat_matrix(patch, v)
        Ia = zeros(1, n)
        _nbr_apply!(Ia, s.err[si], B, v, ah, nb.bI, nb.nz, nb.nslz)
        if s.kind === :collar
            @views nb.Eside[1:n, si, d] .= nb.colshare[1:n, si, d] .- vec(Ia)
        else
            If = zeros(1, n)
            _nbr_apply!(If, s.free[si], B, v, nothing, nb.bI, nb.nz, nb.nslz)
            for z in 1:nb.nz                       # k = 0: against the end state itself
                o = (z - 1) * nb.nslz * nb.bI
                If[1, (z - 1) * s.nsb + 1] = sum(view(B, (o + 1):(o + nb.bI), v))
            end
            @views nb.Eside[1:n, si, d] .= vec(Ia) .- vec(If) .+ nb.gain[1:n, si, d]
        end
    end
    return nothing
end

function nest_books_apply!(nb::NestRingBooks, shared::AbstractMatrix{Float64}, patch, t::Int)
    t0 = time_ns()
    B = _nbr_mat(shared)
    _nbr_side_errors!(nb, B, patch)
    for (d, s) in enumerate(nb.sides)
        s.kind === :collar || continue
        n = nb.nz * s.nsb
        @views nb.add[1:n, :, d] .= .-nb.Eside[1:n, :, d] .- (nb.recv[1:n, :, s.link, 1] .+ nb.recv[1:n, :, s.link, 2]) .-
                                    nb.own_prev[1:n, :, s.link]
        for (si, v) in enumerate(nb.slots), z in 1:nb.nz, a in 1:s.nsb
            lam = nb.add[(z - 1) * s.nsb + a, si, d] / s.Fg[a, si]
            o = ((z - 1) * nb.nslz + (a - 1)) * nb.bI
            @views B[(o + 1):(o + nb.bI), v] .+= lam .* s.D[:, a, si]
        end
    end
    nb.tns[NB_T_BOOK] += time_ns() - t0
    t1 = time_ns()
    for (d, s) in enumerate(nb.sides)
        s.kind === :collar && _nbr_partner!(nb, s, d, B, patch)
    end
    nb.tns[NB_T_PARTNER] += time_ns() - t1
    return nothing
end

# The partner of this step's bookings on one collar side (`nest_booking_partner` at fixed T): the
# increments of rho_d and the vapor slot at every ring point of the zone, dp and dQ_ss there with the
# state that starts the step, and their loads for k <= k_c into the B of p and Q_ss.
function _nbr_partner!(nb::NestRingBooks, s::NBRingSide, d::Int, B::Matrix{Float64}, patch)
    n = nb.nz * s.nsb
    all(iszero, view(nb.add, 1:n, :, d)) && return nothing
    lam(si) = reshape(view(nb.add, 1:n, si, d), s.nsb, nb.nz) ./ view(s.Fg, :, si)
    Lr = lam(nb.sd); Lv = lam(nb.sv)
    Kr = transpose(nb.kop[nb.vd]); Kv = transpose(nb.kop[nb.vv])
    Sp = transpose(patch.kbasis.data[nb.vp]._sb_matrix); Sq = transpose(patch.kbasis.data[nb.vq]._sb_matrix)
    nsc = 1 + 2 * s.kc
    for (q, r) in enumerate(s.rings)
        dd = r.synb * ((view(r.g, :, nb.sd) .* Lr) * Kr)       # [azimuth, k]
        dn = r.synb * ((view(r.g, :, nb.sv) .* Lv) * Kv)
        DP = similar(dd); DQ = similar(dd)
        _nbr_partner_points!(DP, DQ, dd, dn, r.p, r.rd, r.nv, nb)
        for (v, X, S, H) in ((nb.vp, DP, Sp, s.hp), (nb.vq, DQ, Sq, s.hq))
            L = (r.projc * X) * S                              # [azimuthal slot, z]
            for z in 1:nb.nz, a in 1:nsc
                o = ((z - 1) * nb.nslz + (a - 1)) * nb.bI
                l = L[a, z]
                @inbounds for m in 1:nb.bI
                    B[o + m, v] += H[m, q] * l
                end
            end
        end
    end
    return nothing
end

@noinline function _nbr_partner_points!(DP::Matrix{Float64}, DQ::Matrix{Float64}, dd::Matrix{Float64},
                                        dn::Matrix{Float64}, pp::Matrix{Float64}, rdp::Matrix{Float64},
                                        sl::Matrix{Float64}, nb::NestRingBooks)
    @inbounds for k in axes(DP, 2), l in axes(DP, 1)
        p = nb.pbar[k] + pp[l, k]
        rho_d = nb.rdbar[k] + rdp[l, k]
        rho_v = recover_rho_v(sl[l, k], nb.nvbar[k], nb.vtr, nb.vmu)
        Tk = eos_temperature(p, rho_d, rho_v)
        drv = recover_rho_v(sl[l, k] + dn[l, k], nb.nvbar[k], nb.vtr, nb.vmu) - rho_v
        hPa = p / 100.0
        dp, dq, _ = nest_booking_partner(dd[l, k], drv, 0.0, 0.0, Tk, rho_d, rho_v, 0.0,
                                         drho_vsat_dT(Tk, hPa), drho_vsat_dp(Tk, hPa); hold = :T)
        DP[l, k] = dp; DQ[l, k] = dq
    end
    return nothing
end

# ── Messages and transit ─────────────────────────────────────────────────────────────────────

# the blocks of a link: both ends size them by the interface's own kb
_nbr_nblk(nb::NestRingBooks, kind::Symbol, li::Int) =
    nb.nz * only(s.nsb for s in nb.sides if s.kind === kind && s.link == li)

function nest_books_up_msg!(nb::NestRingBooks, li::Int)
    @views nb.last_up[:, :, li, :] .= nb.win[:, :, li, :]
    @views nb.win[:, :, li, :] .= 0.0
    return nest_books_initial_msg(nb, li)
end
nest_books_initial_msg(nb::NestRingBooks, li::Int) = nb.last_up[1:_nbr_nblk(nb, :pin, li), :, li, :]

function _nb_put_recv!(nb::NestRingBooks, recv, li::Int, msg::Array{Float64,3})
    n = _nbr_nblk(nb, :collar, li)
    size(msg, 1) == n || error("nest_interface_bookings: a child's message has $(size(msg, 1)) blocks, the interface $(n)")
    @views recv[1:n, :, li, :] .= msg
    return recv
end

# the domain integrals live in k = 0: 2 pi x the sum over the vertical blocks
function nest_books_transit(nb::NestRingBooks, recv::AbstractArray{Float64,4} = nb.recv)
    out = Dict(:dry => 0.0, :energy => 0.0, :water => 0.0)
    for s in nb.sides
        s.kind === :collar || continue
        for si in eachindex(nb.slots), z in 1:nb.nz
            b = (z - 1) * s.nsb + 1
            out[nb.cat[si]] -= 2π * nb.cfac[si] *
                               ((recv[b, si, s.link, 1] + recv[b, si, s.link, 2]) + nb.own_prev[b, si, s.link])
        end
    end
    return (out[:dry], out[:energy], out[:water])
end
