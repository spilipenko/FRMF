module PeakPatchBM

# A BM96-faithful peak-patch implementation (Bond & Myers 1996, ApJS 103, 1).
# See PEAKPATCH_BM96_PLAN.md for why this exists and which questions are still open.
#
# The essential difference from PeakPatch.jl's `compute_pp`: the filter hierarchy emits
# CANDIDATE POINTS ONLY (BM96 S4 III.D). No volume is claimed during the scan. Each
# candidate's Lagrangian radius R_pk is then found on a single, near-unfiltered field by
# marching lattice shells outward until collapse just occurs (S4 V.B, App. E), and exclusion
# runs once afterwards over the resulting list, ordered by descending mass (S3.2).
#
# Consequence: the filter grid sets candidate sampling density, not mass -- which is what
# makes the result independent of how many filter scales are used.

using Printf: @printf
using FFTW: set_num_threads
using Statistics: mean
using ..Cosmology: CosmologyParams, rho_bar_m
using ..PowerSpectrum: normalize_amplitude
using ..GrowthFactor: delta_c, growth_factor
using ..GridField: make_k_grid, generate_field, smooth_field_into!, _make_irfft_plan
using ..MassFunction: mass_from_R

export compute_pp_bm96, shell_table, bin_catalog

# ─── shell geometry ──────────────────────────────────────────────────────────
#
# BM96 App. E: "We step in radius by 'shells' of the lattice about the center. Because of the
# cubical symmetry of the grid, the shells (outside the center pixel) come in discrete radial
# steps and contain at least six cells each ... The radial sampling is roughly even in R^2,
# since R^2/a_L^2 is an integer that is the sum of 1, 2, or 3 squares of integers."
#
# `shell_table(rmax)` enumerates every lattice offset with dx^2+dy^2+dz^2 <= rmax^2, grouped
# by that integer squared-radius and sorted outward. Returned as flat arrays plus per-shell
# index ranges, so stage 2 is a single linear walk with no allocation per candidate.

"""
    shell_table(rmax_cells) -> (dx, dy, dz, r2, starts, counts)

Lattice shells about the origin out to `rmax_cells`, sorted by squared radius.
`dx/dy/dz` are flat Int16 offset lists; shell `m` occupies indices
`starts[m] : starts[m]+counts[m]-1`, and has squared radius `r2[m]` (in cells^2).
Shell 1 is the centre cell itself.
"""
function shell_table(rmax_cells::Int)
    r = rmax_cells
    rmax2 = r*r
    buckets = Dict{Int,Vector{NTuple{3,Int16}}}()
    for dz in -r:r, dy in -r:r, dx in -r:r
        d2 = dx*dx + dy*dy + dz*dz
        d2 > rmax2 && continue
        push!(get!(buckets, d2, NTuple{3,Int16}[]), (Int16(dx), Int16(dy), Int16(dz)))
    end
    r2 = sort!(collect(keys(buckets)))
    nsh = length(r2)
    counts = [length(buckets[q]) for q in r2]
    starts = Vector{Int}(undef, nsh)
    acc = 1
    for m in 1:nsh; starts[m] = acc; acc += counts[m]; end
    ntot = acc - 1
    dx = Vector{Int16}(undef, ntot); dy = similar(dx); dz = similar(dx)
    for m in 1:nsh
        off = buckets[r2[m]]
        for (j, o) in enumerate(off)
            i = starts[m] + j - 1
            dx[i], dy[i], dz[i] = o
        end
    end
    (dx, dy, dz, r2, starts, counts)
end

# ─── stage 2: the radius search ──────────────────────────────────────────────
#
# App. E, Eqs. (E1)-(E3). Fbar(<R) is a CUMULATIVE quantity built by a trapezoidal recurrence
# over stored per-shell means, so each cell is read exactly once as the march goes outward:
#
#   dF[m]            = (1/n[m]) * sum_{p in shell m} F_p                              (E1)
#   R^3[m] Fbar[m]   = R^3[m-1] Fbar[m-1] + 0.5(dF[m-1]+dF[m])(R^3[m] - R^3[m-1])     (E2)
#
# and the crossing is interpolated in R^3 between the two bracketing shells (E3) -- there are
# no refinement iterations and this is NOT a bisection.
#
# Q2 (see the plan): S3.1 calls R_pk the *largest* collapsing radius while E3 brackets the
# *first* crossing. This takes the first crossing, which is what E3 describes and what keeps
# the cost bounded; `search_all_crossings` exists to measure how often that matters.

"""
    peak_radius(F, ix, iy, iz, N, cell, fc, shells; rmax_shell=0, record=nothing)

Lagrangian radius at which the top-hat average about cell `(ix,iy,iz)` first falls through the
collapse threshold `fc`, by the BM96 shell march. Returns `(R_pk, Fbar_at_Rpk, m_cross)` or
`(NaN, NaN, 0)` if no crossing is found out to the table's edge -- BM96 App. E: "If we reach
the peak center after stepping inward without finding a collapse, then we throw out the peak".

`record`, if given, is filled with Fbar at every shell (for the Q1/Q2 diagnostic sweep).
"""
function peak_radius(F::Array{Float32,3}, ix::Int, iy::Int, iz::Int, N::Int, cell::Float64,
                     fc::Float64, shells; rmax_shell::Int=0, record=nothing)
    dx, dy, dz, r2, starts, counts = shells
    nsh = rmax_shell > 0 ? min(rmax_shell, length(r2)) : length(r2)
    Fbar_prev = 0.0; dF_prev = 0.0; R3_prev = 0.0
    @inbounds for m in 1:nsh
        s = 0.0
        for i in starts[m]:(starts[m] + counts[m] - 1)
            jx = ix + dx[i]; jy = iy + dy[i]; jz = iz + dz[i]
            jx = jx < 1 ? jx + N : (jx > N ? jx - N : jx)
            jy = jy < 1 ? jy + N : (jy > N ? jy - N : jy)
            jz = jz < 1 ? jz + N : (jz > N ? jz - N : jz)
            s += Float64(F[jx, jy, jz])
        end
        dF = s / counts[m]
        # R of a shell is taken as its lattice radius; the centre cell seeds the recurrence
        # with the cell's own value over a sphere of one half-cell (volume-matched below).
        R3 = (sqrt(Float64(r2[m])) * cell)^3
        if m == 1
            Fbar = dF                      # centre cell: the average over a point is itself
            R3_prev = R3; dF_prev = dF; Fbar_prev = Fbar
            record !== nothing && push!(record, (sqrt(Float64(r2[m]))*cell, Fbar))
            continue
        end
        num = R3_prev * Fbar_prev + 0.5 * (dF_prev + dF) * (R3 - R3_prev)
        Fbar = R3 > 0 ? num / R3 : dF
        record !== nothing && push!(record, (sqrt(Float64(r2[m]))*cell, Fbar))
        if Fbar_prev >= fc && Fbar < fc
            # (E3): interpolate the crossing linearly in R^3
            w = (Fbar_prev - fc) / (Fbar_prev - Fbar)
            R3c = R3_prev + (R3 - R3_prev) * w
            return (cbrt(R3c), fc, m)
        end
        R3_prev = R3; dF_prev = dF; Fbar_prev = Fbar
    end
    return (NaN, NaN, 0)
end

# ─── stage 1: candidates ─────────────────────────────────────────────────────
# BM96 S4 III.D: for each Gaussian filter, largest to smallest, find 26-neighbour peaks above
# the threshold and append their positions, "(Do not include peaks that have been listed at a
# larger filter.)" -- de-duplicating POINTS, not volume. Nothing is claimed here.
#
# Q7 (plan): the de-dup criterion is unspecified. This uses exact-cell matching; BM96's own
# threshold test predicts n(M) should be insensitive to it, which doubles as a self-check.
function _collect_candidates_noclaim!(seen::Array{Bool,3}, dR::Array{Float32,3},
                                       thr::Float32, N::Int, prev::Vector{Int}, next::Vector{Int})
    nbuf = isdefined(Threads, :maxthreadid) ? Threads.maxthreadid() : Threads.nthreads()
    per = [Tuple{Int,Int,Int}[] for _ in 1:nbuf]
    Threads.@threads :static for iz in 1:N
        buf = per[Threads.threadid()]
        izp, izn = prev[iz], next[iz]
        @inbounds for iy in 1:N
            iyp, iyn = prev[iy], next[iy]
            for ix in 1:N
                v = dR[ix, iy, iz]
                v <= thr && continue
                ixp, ixn = prev[ix], next[ix]
                ismax = true
                for (jx, jy, jz) in ((ixp,iyp,izp),(ix,iyp,izp),(ixn,iyp,izp),
                                     (ixp,iy, izp),(ix,iy, izp),(ixn,iy, izp),
                                     (ixp,iyn,izp),(ix,iyn,izp),(ixn,iyn,izp),
                                     (ixp,iyp,iz ),(ix,iyp,iz ),(ixn,iyp,iz ),
                                     (ixp,iy, iz ),              (ixn,iy, iz ),
                                     (ixp,iyn,iz ),(ix,iyn,iz ),(ixn,iyn,iz ),
                                     (ixp,iyp,izn),(ix,iyp,izn),(ixn,iyp,izn),
                                     (ixp,iy, izn),(ix,iy, izn),(ixn,iy, izn),
                                     (ixp,iyn,izn),(ix,iyn,izn),(ixn,iyn,izn))
                    if dR[jx,jy,jz] >= v; ismax = false; break; end
                end
                ismax && push!(buf, (ix, iy, iz))
            end
        end
    end
    out = Tuple{Int,Int,Int}[]
    for b in per, c in b
        @inbounds if !seen[c[1], c[2], c[3]]
            seen[c[1], c[2], c[3]] = true
            push!(out, c)
        end
    end
    out
end

# ─── stage 3: exclusion ──────────────────────────────────────────────────────
# S1 implements FULL exclusion (BM96 S4 VI.A): "the most massive peak in a set of mutually
# overlapping peaks is retained, while the others are discarded". The overlap test is the
# sum-of-radii condition |r1-r2| <= R1+R2 (S3.2) -- NOT centre-in-sphere.
# Binary reduction (S4 VI.B), which instead shrinks both masses, is S2 of the plan.
#
# Candidates are binned into a coarse cell list so the pairwise test stays near-linear.
function _full_exclusion(px, py, pz, R, M, L::Float64)
    n = length(R)
    order = sortperm(M; rev=true)             # S3.2: decreasing peak mass
    Rmax = isempty(R) ? 0.0 : maximum(R)
    binsize = max(2*Rmax, L/64)
    nb = max(1, floor(Int, L / binsize))
    binsize = L / nb
    bin(x) = clamp(floor(Int, x / binsize), 0, nb-1)
    grid = Dict{NTuple{3,Int},Vector{Int}}()
    keep = fill(false, n)
    wrap(d) = (d > L/2 ? d - L : (d < -L/2 ? d + L : d))
    for idx in order
        bx, by, bz = bin(px[idx]), bin(py[idx]), bin(pz[idx])
        clash = false
        for ddz in -1:1, ddy in -1:1, ddx in -1:1
            key = (mod(bx+ddx, nb), mod(by+ddy, nb), mod(bz+ddz, nb))
            lst = get(grid, key, nothing); lst === nothing && continue
            for j in lst
                dx = wrap(px[idx]-px[j]); dy = wrap(py[idx]-py[j]); dz = wrap(pz[idx]-pz[j])
                if dx*dx + dy*dy + dz*dz <= (R[idx] + R[j])^2
                    clash = true; break
                end
            end
            clash && break
        end
        clash && continue
        keep[idx] = true
        push!(get!(grid, (bx,by,bz), Int[]), idx)
    end
    findall(keep)
end

# BM96 S3.2 option 3, "binary exclusion/reduction", their adopted standard (S4.1.3, Fig. 9d):
#
#   "For each pair, throw away the smaller of the two if its center lies within the larger
#    peak. Otherwise, reduce the volume of each of the two peaks by partitioning using a plane
#    that contains the circle formed by intersection of the surfaces of the two Lagrangian
#    spheres ... After all pairs of peaks are checked, then for each peak the fractional
#    reductions from all its pairings are summed to obtain a total reduction. If the peak is
#    reduced to zero mass, then it is eliminated ... it is treated as a reduction in radius
#    retaining sphericity of the patch."
#
# Plane position (Eq. 3.15): d1 = (d^2 + R1^2 - R2^2)/2d, d2 = d - d1.
# Mass loss (Eq. 3.17):      dM_j/M_j = 1/2 - (3/4)(d_j/R_j) + (1/4)(d_j/R_j)^3,
# which is exactly the spherical cap beyond the plane (verified).
#
# Plan Q3: S3.2 says sum all pairwise reductions (one pass, original radii); S4.1.3 says
# "proceeds to reduce the masses until overlaps are removed" (iterative). `iterate` selects.
# Plan Q4: S4.1.3 says binary reduction begins from the half-exclusion survivors; `half_first`
# selects. Both default to the S4.1.3 reading, which is the one tied to their Fig. 9d.
@inline _cap_frac(x) = x >= 1 ? 0.0 : (x <= 0 ? 0.5 : 0.5 - 0.75x + 0.25x^3)

function _binary_reduction(px, py, pz, R0, M0, L::Float64, rho_m::Float64;
                           half_first::Bool=true, iterate::Bool=false, max_iter::Int=8)
    n = length(R0)
    R = copy(R0); M = copy(M0)
    alive = fill(true, n)
    order = sortperm(M0; rev=true)
    wrap(d) = (d > L/2 ? d - L : (d < -L/2 ? d + L : d))
    # neighbour lists are rebuilt per sweep from the current radii
    function neighbours(Rcur)
        Rmax = maximum(Rcur[alive]; init=0.0)
        binsize = max(2*Rmax, L/64); nb = max(1, floor(Int, L/binsize)); binsize = L/nb
        bin(x) = clamp(floor(Int, x/binsize), 0, nb-1)
        grid = Dict{NTuple{3,Int},Vector{Int}}()
        for i in 1:n
            alive[i] || continue
            push!(get!(grid, (bin(px[i]),bin(py[i]),bin(pz[i])), Int[]), i)
        end
        (grid, nb, bin)
    end

    # (a) half-exclusion: drop a peak whose centre lies inside a MORE massive peak (S3.2)
    if half_first
        grid, nb, bin = neighbours(R)
        for i in order
            alive[i] || continue
            for ddz in -1:1, ddy in -1:1, ddx in -1:1
                lst = get(grid, (mod(bin(px[i])+ddx,nb), mod(bin(py[i])+ddy,nb), mod(bin(pz[i])+ddz,nb)), nothing)
                lst === nothing && continue
                for j in lst
                    (j == i || !alive[j] || M0[j] >= M0[i]) && continue   # j is the smaller
                    dx=wrap(px[i]-px[j]); dy=wrap(py[i]-py[j]); dz=wrap(pz[i]-pz[j])
                    sqrt(dx*dx+dy*dy+dz*dz) <= max(R[i], R[j]) && (alive[j] = false)
                end
            end
        end
    end

    # (b) binary reduction: sum pairwise cap fractions, then shrink radii to match
    for sweep in 1:(iterate ? max_iter : 1)
        grid, nb, bin = neighbours(R)
        frac = zeros(n)
        for i in 1:n
            alive[i] || continue
            for ddz in -1:1, ddy in -1:1, ddx in -1:1
                lst = get(grid, (mod(bin(px[i])+ddx,nb), mod(bin(py[i])+ddy,nb), mod(bin(pz[i])+ddz,nb)), nothing)
                lst === nothing && continue
                for j in lst
                    (j <= i || !alive[j]) && continue          # each pair once
                    dx=wrap(px[i]-px[j]); dy=wrap(py[i]-py[j]); dz=wrap(pz[i]-pz[j])
                    d = sqrt(dx*dx+dy*dy+dz*dz)
                    (d <= 0 || d >= R[i]+R[j]) && continue     # no overlap
                    di = (d*d + R[i]^2 - R[j]^2)/(2d); dj = d - di
                    frac[i] += _cap_frac(di/R[i])
                    frac[j] += _cap_frac(dj/R[j])
                end
            end
        end
        changed = false
        for i in 1:n
            alive[i] || continue
            f = frac[i]
            if f >= 1.0                                        # "reduced to zero mass"
                alive[i] = false; changed = true
            elseif f > 0
                M[i] = M0[i] * (1 - f)
                R[i] = (3M[i]/(4pi*rho_m))^(1/3)               # radius follows the mass
                changed = true
            end
        end
        (iterate && changed) || break
    end
    (findall(alive), R, M)
end

"""
    bin_catalog(masses, V, M_grid) -> Vector{Float64}

Differential n(M) = dn/dlnM from a halo catalogue, on log-uniform bins centred on `M_grid`.
Separate from the catalogue-producing code on purpose: `compute_pp_bm96` returns halos, and
binning is downstream analysis (BM96 S4.2 likewise describes "the final list of peaks").
"""
function bin_catalog(masses::Vector{Float64}, V::Float64, M_grid::Vector{Float64})
    nM = length(M_grid)
    dlnM = log(M_grid[end]/M_grid[1]) / (nM - 1)
    edges = vcat(M_grid ./ exp(dlnM/2), M_grid[end]*exp(dlnM/2))
    cnt = zeros(Int, nM)
    for m in masses
        i = searchsortedlast(edges, m)
        1 <= i <= nM && (cnt[i] += 1)
    end
    n = cnt ./ (V * dlnM)
    n[cnt .== 0] .= NaN
    n
end

"""
    compute_pp_bm96(N, L, z, cosmo; kwargs...) -> NamedTuple

BM96 peak-patch (S1 of PEAKPATCH_BM96_PLAN.md): spherical collapse criterion, full exclusion.

Returns a halo CATALOGUE -- `x, y, z_pos, R_pk, M` vectors plus diagnostics -- not binned
counts; use `bin_catalog`. The filter count `n_filters` sets candidate sampling density only,
so results should be insensitive to it (BM96 S4.1.1); that is the acceptance test.

Redshift convention (plan Q8): the field stays at z=0 and the threshold is `Delta_c/D(z)`,
applied in BOTH the candidate cull and the collapse test. BM96 S4 III.B divides the threshold
while S4 V.B grows the field -- equivalent, but S3.1 reads as if it does both, which would
divide by D twice. Exactly one division happens here.
"""
function compute_pp_bm96(N::Int, L::Float64, z::Float64, cosmo::CosmologyParams;
                          n_filters::Int=30, seed::Int=42, Nreal::Int=1,
                          generator=generate_field,
                          rmax_cells::Int=48, R_min_factor::Float64=3.0,
                          minimal_smooth::Float64=0.49, R_pk_min_cells::Float64=0.0,
                          exclusion::Symbol=:binary, half_first::Bool=true,
                          iterate_reduction::Bool=false,
                          fftw_threads::Int=1, verbose::Bool=false)
    cell = L / N
    R_filters = exp.(range(log(R_min_factor*cell), log(L/4), length=n_filters))
    A  = normalize_amplitude(cosmo)
    Dz = growth_factor(z, cosmo)
    fc = 1.686 / Dz                      # one division by D(z); see Q8 above
    rho_m = rho_bar_m(cosmo)
    set_num_threads(fftw_threads)
    shells = shell_table(rmax_cells)

    k_cpu, _ = make_k_grid(N, L)
    work = Array{ComplexF32}(undef, N÷2+1, N, N)
    dR   = Array{Float32}(undef, N, N, N)
    Fmin = Array{Float32}(undef, N, N, N)
    plan = _make_irfft_plan(work, N)
    prev = [i == 1 ? N : i-1 for i in 1:N]
    next = [i == N ? 1 : i+1 for i in 1:N]

    cats = NamedTuple[]
    verbose && println("  BM96 peak-patch: N=$N, L=$L, z=$z, $(n_filters) filters, " *
                       "rmax=$(rmax_cells) cells, jl_threads=$(Threads.nthreads())")
    for r in 1:Nreal
        dh, norm, _ = generator(N, L, A, cosmo; seed = seed + r - 1)
        # Stage 0: the single near-unfiltered field all radii are measured on (App. E:
        # a "minimal" Gaussian filter R_G = 0.49 a_L, matched to the Nyquist wavenumber).
        smooth_field_into!(Fmin, work, dh, k_cpu, minimal_smooth*cell, N, norm, plan)

        # Stage 1: candidates from the filter hierarchy, largest scale first.
        seen = fill(false, N, N, N)
        cand = Tuple{Int,Int,Int}[]
        for i in n_filters:-1:1
            smooth_field_into!(dR, work, dh, k_cpu, R_filters[i], N, norm, plan)
            append!(cand, _collect_candidates_noclaim!(seen, dR, Float32(fc), N, prev, next))
        end

        # Stage 2: per-candidate radius search on Fmin. Independent per candidate.
        nc = length(cand)
        Rp = fill(NaN, nc); Fb = fill(NaN, nc)
        Threads.@threads :static for q in 1:nc
            ix, iy, iz = cand[q]
            Rp[q], Fb[q], _ = peak_radius(Fmin, ix, iy, iz, N, cell, fc, shells)
        end
        # App. E: non-collapsing candidates are dropped. `R_pk_min_cells` additionally culls
        # sub-cell radii -- marginal candidates whose Fbar falls through f_c inside the first
        # shell, an artefact of applying the candidate threshold to the FILTERED field while
        # the radius search runs on the minimally smoothed one.
        good = findall(q -> isfinite(Rp[q]) && Rp[q] >= R_pk_min_cells*cell, eachindex(Rp))
        px = [ (cand[q][1] - 0.5) * cell for q in good ]
        py = [ (cand[q][2] - 0.5) * cell for q in good ]
        pz = [ (cand[q][3] - 0.5) * cell for q in good ]
        Rg = Rp[good]
        Mg = (4pi/3) .* rho_m .* Rg.^3

        # Stage 3: one exclusion pass over the list, ordered by descending mass.
        if exclusion === :full
            kept = _full_exclusion(px, py, pz, Rg, Mg, L); Rk = Rg[kept]; Mk = Mg[kept]
        elseif exclusion === :binary
            kept, Rr, Mr = _binary_reduction(px, py, pz, Rg, Mg, L, rho_m;
                                             half_first=half_first, iterate=iterate_reduction)
            Rk = Rr[kept]; Mk = Mr[kept]
        elseif exclusion === :none
            kept = collect(eachindex(Rg)); Rk = Rg; Mk = Mg
        else
            error("exclusion must be :binary, :full or :none (got $exclusion)")
        end
        verbose && @printf("    r%d: %d candidates -> %d collapsed -> %d after %s exclusion\n",
                           r, nc, length(good), length(kept), exclusion)
        push!(cats, (x=px[kept], y=py[kept], z=pz[kept], R=Rk, M=Mk,
                     n_candidates=nc, n_collapsed=length(good)))
    end
    (catalogs=cats, R_filters=R_filters, A=A, fc=fc, Dz=Dz, L=L, N=N,
     n_filters=n_filters, z=z)
end

end # module
