# test/rlr_nest_ring_helpers.jl -- fixtures shared by test_water_transport_rlr_register.jl (the ring
# register) and test_water_transport_rlr_nest_mix.jl (horizontal mixing across a ring junction): a
# chain of cut ring patches with the nested driver's schedule, no model. Not a test file.

const WG = Scythe

# the Springsteel ring rule at GLOBAL ring indices, or capped (the junction study's cell-stagger layout)
function rg_ring(i; cap = 0)
    (cap <= 0 || 4 + 4i <= cap) && return 4 + 4i, (i - 1) * π / (4 + 4i)
    c = cap ÷ 4 - 1
    return cap, ((c - 1) + ((i - 1) ÷ WG.WT_NQ - (c - 1) ÷ WG.WT_NQ)) * π / cap
end
rg_rings(is; cap = 0) = (t = [rg_ring(i; cap) for i in is]; ([first(x) for x in t], [last(x) for x in t]))
rg_row(r, d) = WG.WT_NQ * round(Int, r / d)            # global index of the last ring inside radius r

mutable struct RGPatch
    g::WG.WTRingGrid
    work::WG.WTRingWork
    U::Vector{Matrix{Float64}}
    rd::Matrix{Float64}
    op::Union{Nothing,WG.WTRingOpen}
    inner::Union{Nothing,WG.WTRingOpenFace}            # the face to its child (free)
    outer::Union{Nothing,WG.WTRingOpenFace}            # the face to its parent (imposed)
    fw::Union{Nothing,WG.WTRingFaceWeights}            # the first guess at `inner`, from the patch's OWN rings
    ownr::Vector{Float64}                              # the own rings around `inner`: radius, count, origin
    ownN::Vector{Int}
    owno::Vector{Float64}
    Gu::Matrix{Float64}                                # the first guesses at unit amplitude
    Gv::Matrix{Float64}
    # the exchange with the child
    ovr::Union{Nothing,WG.WTOverlap}                   # child active -> this patch's frozen row
    ovg::Union{Nothing,WG.WTOverlap}                   # this patch's packed row -> the child's ghost row
    pack::UnitRange{Int}
    blk0::Array{Float64,3}
    blk::Array{Float64,3}
    scr::Array{Float64,3}
    coll::Array{Float64,3}
    transit::Array{Float64,3}                          # the child's booked outflow, in flight
end

mish(g, F) = [F(g.ar.xg[g.row[c]], g.lam[c], g.az.xg[k]) for k in 1:g.nz, c in 1:g.ncol]

"""
A chain of patches from the axis out: junction radii `rs` (rs[1] = 0), cells `ds` per patch.
"""
function rg_chain(rs, ds, az; cap = 0, nmom = 1, fams = [WG.WTFamily(collect(1:nmom))], recon = :plm,
                  ratio = :limited, lim = :mood_outflow)
    np = length(ds); NQ = WG.WT_NQ
    P = RGPatch[]
    for i in 1:np
        d = ds[i]
        i0 = rg_row(rs[i], d); i1 = rg_row(rs[i+1], d)
        inner = i > 1 ? rg_ring(rg_row(rs[i], ds[i-1]); cap) : nothing          # the child's last ring
        outer = i < np ? rg_ring(rg_row(rs[i+1], ds[i+1]) + 1; cap) : nothing   # the parent's first ring
        g = WG.wt_ring_nest_grid(rs[i], rs[i+1], (i1 - i0) ÷ NQ, rg_rings((i0+1):i1; cap)..., az; inner, outer)
        op = np == 1 ? nothing :
             WG.WTRingOpen(g; left = i > 1 ? NQ : 0, right = i < np ? NQ : 0, left_free = true,
                           right_free = false, nmom)
        fi = i > 1 ? first(op.faces) : nothing; fo = (i < np) ? last(op.faces) : nothing
        fw = nothing; oN = Int[]; oo = Float64[]; orr = Float64[]
        if i > 1
            oN, oo = rg_rings((i0-NQ+1):(i0+NQ); cap)
            orr = vcat(g.ar.xg[1:NQ], g.ar.xg[(NQ+1):(2NQ)])
            fw = WG.wt_ring_face_weights(g, fi, oN, oo, NQ)
        end
        e = zeros(0, 0, 0)
        push!(P, RGPatch(g, WG.WTRingWork(g, nmom, fams; reconstruction = recon, ratio_reconstruction = ratio,
                                        dg_limiter = lim),
                         [zeros(g.nz, g.ncol) for _ in 1:nmom], ones(g.nz, g.ncol), op, fi, fo, fw, orr, oN, oo,
                         zeros(g.nz, g.nseg), zeros(g.nz, g.ncol), nothing, nothing, 1:0, e, e, e, e, e))
    end
    for i in 2:np
        p = P[i]; c = P[i-1]
        WG.wt_ring_face_check(c.g, c.outer, p.g, p.inner)
        p.ovr, _ = WG.wt_ring_nest_overlap(c.g, c.op, p.g, p.inner)
        p.ovg, p.pack = WG.wt_ring_nest_overlap(p.g, p.op, c.g, c.outer; local_src = true)
        nz = p.g.nz
        p.blk = zeros(nz, length(p.pack), nmom + 1); p.blk0 = copy(p.blk); p.scr = copy(p.blk)
        p.coll = zeros(nz, length(p.ovr.dst), nmom + 1)
        p.transit = zeros(size(c.outer.mout))
    end
    return P
end

function rg_flow!(P, u, v)
    for p in P
        WG.wt_ring_first_guess!(p.work, mish(p.g, u), mish(p.g, v))
        if p.inner !== nothing
            own = hcat([[u(p.ownr[i], p.owno[i] + 2π * (m - 1) / p.ownN[i], p.g.az.xg[k]) for k in 1:p.g.nz]
                        for i in eachindex(p.ownN) for m in 1:p.ownN[i]]...)
            WG.wt_ring_face_guess!(p.work, p.inner, p.fw, own)
        end
        p.Gu .= p.work.Gr0; p.Gv .= p.work.Gl0
    end
end
rg_cols(p) = p.op === nothing ? (1:p.g.ncol) : (p.op.ca:p.op.cb)
rg_total(p, m = 1) = sum(p.g.area[c] * p.g.az.h[k] * p.U[m][k, c] for c in rg_cols(p), k in 1:p.g.nz)
rg_transit(P, m = 1) = sum((sum(p.g.az.h[k] * p.transit[k, j, m] for k in 1:p.g.nz, j in axes(p.transit, 2))
                            for p in P if p.inner !== nothing); init = 0.0)

# the exchange at rest: the child's restriction up, the parent's row down
function rg_exchange!(P)
    for i in 2:length(P)
        p = P[i]; c = P[i-1]
        WG.wt_nest_restrict!(p.coll, c.U, c.rd, p.ovr)
        WG.wt_nest_pack!(p.blk, p.U, p.rd, p.pack)
        p.blk0 .= p.blk
    end
end

const RGNONE(n) = Union{Nothing,Matrix{Float64}}[nothing for _ in 1:n]
rate(p, s) = s === nothing ? p.rd : p.rd .* (1 .+ s)
# one step of patch i (and the window of everything inside it); `s(r, λ, z)`: a relative dry-density
# change rate (then the density follows the fluxes), or nothing (steady density)
function rg_advance!(P, i, dt, nsub, a; s = nothing, threaded = false, εs = nothing)
    p = P[i]; nm = length(p.U); W = RGNONE(nm)
    if p.inner !== nothing
        WG.wt_nest_unpack!(p.U, p.rd, p.ovr.dst, p.coll)
        WG.wt_ring_fill_frozen!(p.U, p.rd, p.g, p.op)
        p.inner.rin .= p.transit ./ dt
        WG.wt_open_reset!(p.inner)
    end
    p.work.Gr0 .= a .* p.Gu; p.work.Gl0 .= a .* p.Gv
    rb = s === nothing ? p.rd : p.rd .* (1 .+ dt .* mish(p.g, s))
    ε = WG.wt_mass_closure!(p.work, p.rd, rb, dt; open = p.op, threaded)
    εs === nothing || push!(εs[i], ε)
    WG.wt_ssprk3!(p.U, p.work, W, dt; open = p.op, threaded)
    s === nothing || (p.rd .= p.work.rhod_end)
    i == 1 && return
    c = P[i-1]
    p.blk0 .= p.blk
    WG.wt_nest_pack!(p.blk, p.U, p.rd, p.pack)
    c.outer.G .= p.inner.G
    c.outer.rin .= p.inner.mout ./ dt
    WG.wt_open_reset!(c.outer)
    for j in 1:nsub
        WG.wt_nest_ghost!(c.U, c.rd, p.blk0, p.blk, (j - 1) / nsub, p.ovg, p.scr)
        WG.wt_ring_fill_frozen!(c.U, c.rd, c.g, c.op)
        rg_advance!(P, i - 1, dt / nsub, nsub, a; s, threaded, εs)
    end
    p.transit .= c.outer.mout
    WG.wt_nest_restrict!(p.coll, c.U, c.rd, p.ovr)
    return
end
# the register primed as if a window of the uniform state `qs` had run before t = 0
function rg_prime!(P, dt, nsub, a, qs; s = nothing)
    for i in length(P):-1:2
        p = P[i]; c = P[i-1]; h = dt / nsub^(length(P) - i)
        p.work.Gr0 .= a .* p.Gu; p.work.Gl0 .= a .* p.Gv
        rb = s === nothing ? p.rd : p.rd .* (1 .+ h .* mish(p.g, s))
        WG.wt_mass_closure!(p.work, p.rd, rb, h; open = p.op)
        for m in eachindex(qs)
            p.transit[:, :, m] .= h .* max.(p.inner.G, 0.0) .* qs[m]
        end
        c.outer.G .= p.inner.G
    end
end
function rg_run!(P, nst, dt, nsub, amp; s = nothing, threaded = false, each = n -> nothing)
    tot() = sum(rg_total, P) + rg_transit(P)
    t0 = tot(); worst = 0.0; mn = Inf
    for n in 1:nst
        rg_advance!(P, length(P), dt, nsub, amp(n); s, threaded)
        worst = max(worst, abs(tot() / t0 - 1))
        mn = min(mn, minimum(minimum(view(p.U[m], :, rg_cols(p))) for p in P, m in eachindex(first(P).U)))
        each(n)
    end
    return worst, mn
end
# cell means of q(r, λ, z), r-weighted midpoints
function rg_means(g, q)
    [begin
         i = g.row[c]; a2 = g.ar.xf[i]^2; b2 = g.ar.xf[i+1]^2; h = 2π / g.N[i]
         sum(q(sqrt(a2 + (p - 0.5) / 4 * (b2 - a2)), g.lam[c] + ((m - 0.5) / 4 - 0.5) * h,
               g.az.xf[k] + (n - 0.5) / 4 * g.az.h[k]) for p in 1:4, m in 1:4, n in 1:4) / 64
     end for k in 1:g.nz, c in 1:g.ncol]
end
function rg_l1(P, q)
    e = 0.0; w = 0.0
    for p in P
        x = rg_means(p.g, q)
        for c in rg_cols(p), k in 1:p.g.nz
            e += p.g.area[c] * p.g.az.h[k] * abs(p.U[1][k, c] - x[k, c]); w += p.g.area[c] * p.g.az.h[k] * x[k, c]
        end
    end
    return e / w
end

# a divergent asymmetric flow, no flow through R or the ground and lid
const RGH = 9.0e3
rg_u(R) = (r, λ, z) -> 8.0 * sin(π * r / R) * cos(π * z / RGH) + 5.0 * cos(λ - 0.4) * (1 - (r / R)^2) + 2.0 * cos(5λ + r / 9.0e3) * (1 - (r / R)^2)
rg_v(R) = (r, λ, z) -> -5.0 * sin(λ - 0.4) * (1 - (r / R)^2) + 3.0 * r / R

# (junctions, cells, ring cap): 1:1 and 2:1, capped and not, a pair and a chain
const RG_LAYOUTS = [("2:1", [0.0, 24.0e3, 56.0e3], [4.0e3, 8.0e3], 0), ("1:1", [0.0, 24.0e3, 56.0e3], [4.0e3, 4.0e3], 0),
                    ("2:1 capped", [0.0, 24.0e3, 56.0e3], [4.0e3, 8.0e3], 32), ("1:1 capped", [0.0, 24.0e3, 56.0e3], [4.0e3, 4.0e3], 32),
                    ("chain 2:1|2:1", [0.0, 16.0e3, 40.0e3, 88.0e3], [2.0e3, 4.0e3, 8.0e3], 0),
                    ("chain 2:1|2:1 capped", [0.0, 16.0e3, 40.0e3, 88.0e3], [2.0e3, 4.0e3, 8.0e3], 48)]
