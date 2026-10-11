# scripts/p1_exclusion_anatomy.jl
# Anatomy of Method P1's exclusion, per peak and per redshift.
#
# Motivating puzzle: exclusion is weak at z=5 (2% of the box claimed) and dominant at z=0
# (54%), so naively P1 should agree with simulations BEST at high z. The measured agreement
# is the opposite -- FRMF/sim runs 0.478 at z=5 rising to 0.798 at z=0. Something other than
# the global amount of exclusion is hurting the high-z mass function.
#
# Two diagnostics, from one instrumented pass:
#
# (1) Per peak, M/M_G, where M_G = (4pi/3) rho R^3 is the NOMINAL mass of the filter sphere --
#     what the peak would be assigned with no exclusion at all. In compute_pp this ratio is
#     exactly `n_new / V_nominal`, the fraction of its own sphere a peak actually claims, and
#     f_min = 0.2 is a hard floor on it. Mean M/M_G and its mass dependence say how much each
#     surviving peak is being truncated, as opposed to how much volume is globally claimed.
#
# (2) n(M) under n_R, at the production geometry, against the simulated mass functions.
#
# Also records nearest-neighbour separations in units of R, to test whether peaks at z=5 are
# strongly clustered -- local crowding can truncate peaks heavily even when the globally
# claimed volume is small.
#
# N=512, L=100, one realization, CPU. Usage:
#   JULIA_NUM_THREADS=16 julia --project=. scripts/p1_exclusion_anatomy.jl [out.h5]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF
using .FRMF.PeakPatch: _collect_candidates, _claim_or_discard!
using .FRMF.GridField: make_k_grid, smooth_field_into!, _make_irfft_plan

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "p1_anatomy.h5")
mkpath(dirname(outfile))

const N_RUN = parse(Int, get(ENV, "FRMF_AN_N", "512"))
const L_RUN = parse(Float64, get(ENV, "FRMF_AN_L", "100.0"))
const SEED  = parse(Int, get(ENV, "FRMF_AN_SEED", "1"))
const NRS   = [15, 30, 60]
const ZS    = [4.99898, 2.99992, 1.49935, 0.0]
const F_MIN = 0.2

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo); rho_m = rho_bar_m(cosmo)
cell = L_RUN/N_RUN; cellvol = cell^3

# compute_pp's _pp_pass, with per-halo bookkeeping kept instead of discarded.
function p1_pass(delta_hat, norm, z, n_R)
    R_arr = exp.(range(log(3cell), log(L_RUN/4), length=n_R))
    Dzi = Float32(1/growth_factor(z, cosmo))
    k_cpu, _ = make_k_grid(N_RUN, L_RUN)
    work = Array{ComplexF32}(undef, N_RUN÷2+1, N_RUN, N_RUN)
    dR   = Array{Float32}(undef, N_RUN, N_RUN, N_RUN)
    plan = _make_irfft_plan(work, N_RUN)
    claimed = fill(false, N_RUN, N_RUN, N_RUN)
    prev = [i == 1 ? N_RUN : i-1 for i in 1:N_RUN]
    next = [i == N_RUN ? 1 : i+1 for i in 1:N_RUN]
    newly = Int[]
    M = Float64[]; MG = Float64[]; Rh = Float64[]
    px = Float64[]; py = Float64[]; pz = Float64[]
    ncand = zeros(Int, n_R); nacc = zeros(Int, n_R)
    for i in n_R:-1:1
        R = R_arr[i]
        smooth_field_into!(dR, work, delta_hat, k_cpu, R, N_RUN, norm, plan)
        thr = Float32(1.686) * Dzi
        cands = _collect_candidates(dR, claimed, thr, N_RUN, prev, next)
        Vnom = (4pi/3)*R^3/cellvol               # nominal cell count of the filter sphere
        ncand[i] = length(cands)
        for (cx, cy, cz, _) in cands
            claimed[cx, cy, cz] && continue
            acc, nnew = _claim_or_discard!(claimed, cx, cy, cz, R, cell, N_RUN, Vnom, F_MIN, newly)
            acc || continue
            nacc[i] += 1
            push!(M, rho_m*nnew*cellvol); push!(MG, rho_m*Vnom*cellvol); push!(Rh, R)
            push!(px, (cx-0.5)*cell); push!(py, (cy-0.5)*cell); push!(pz, (cz-0.5)*cell)
        end
    end
    (M=M, MG=MG, R=Rh, x=px, y=py, z=pz, R_arr=R_arr, ncand=ncand, nacc=nacc)
end

# nearest-neighbour separation in units of R, periodic
function nn_over_R(x, y, z, R, L)
    n = length(x); n < 2 && return Float64[]
    nb = clamp(floor(Int, L/max(maximum(R), L/64)), 1, 64); bs = L/nb
    bin(v) = clamp(floor(Int, v/bs), 0, nb-1)
    grid = Dict{NTuple{3,Int},Vector{Int}}()
    for i in 1:n; push!(get!(grid, (bin(x[i]),bin(y[i]),bin(z[i])), Int[]), i); end
    wrap(d) = (d > L/2 ? d-L : (d < -L/2 ? d+L : d))
    out = fill(Inf, n)
    for i in 1:n
        for ddz in -1:1, ddy in -1:1, ddx in -1:1
            lst = get(grid, (mod(bin(x[i])+ddx,nb),mod(bin(y[i])+ddy,nb),mod(bin(z[i])+ddz,nb)), nothing)
            lst === nothing && continue
            for j in lst
                j == i && continue
                d = sqrt(wrap(x[i]-x[j])^2 + wrap(y[i]-y[j])^2 + wrap(z[i]-z[j])^2)
                d < out[i] && (out[i] = d)
            end
        end
    end
    [out[i]/R[i] for i in 1:n if isfinite(out[i])]
end

@printf("P1 exclusion anatomy: N=%d L=%.0f seed=%d, n_R=%s, CPU threads=%d\n\n",
        N_RUN, L_RUN, SEED, join(NRS,","), Threads.nthreads()); flush(stdout)
dh, norm, _ = generate_field(N_RUN, L_RUN, A, cosmo; seed=SEED)

res = Dict{Tuple{Int,Int},Any}()
for (iz,z) in enumerate(ZS), (ii,nr) in enumerate(NRS)
    t = @elapsed r = p1_pass(dh, norm, z, nr)
    res[(iz,ii)] = r
    @printf("  z=%.3f n_R=%-3d %5.0f s  halos=%-7d <M/M_G>=%.3f\n",
            z, nr, t, length(r.M), isempty(r.M) ? NaN : mean(r.M ./ r.MG)); flush(stdout)
end

println("\n=== (1) M/M_G : fraction of its own filter sphere each surviving peak claims ===")
println("    (f_min = 0.2 is a hard floor; 1.0 would mean no truncation at all)\n")
@printf("%-9s %-9s %-9s %-11s %-11s %-11s %-13s\n",
        "z","n_R","halos","<M/M_G>","median","frac<0.3","<NN sep / R>")
for (iz,z) in enumerate(ZS), (ii,nr) in enumerate(NRS)
    r = res[(iz,ii)]; isempty(r.M) && continue
    ratio = r.M ./ r.MG
    nn = nn_over_R(r.x, r.y, r.z, r.R, L_RUN)
    @printf("%-9.3f %-9d %-9d %-11.3f %-11.3f %-11.3f %-13s\n", z, nr, length(r.M),
            mean(ratio), median(ratio), count(<(0.3), ratio)/length(ratio),
            isempty(nn) ? "-" : @sprintf("%.3f", median(nn)))
end

println("\n=== M/M_G vs halo mass (n_R=30) ===")
@printf("%-9s %-13s %-9s %-11s\n","z","M","halos","<M/M_G>")
for (iz,z) in enumerate(ZS)
    r = res[(iz,2)]; isempty(r.M) && continue
    ratio = r.M ./ r.MG
    edges = exp.(range(log(minimum(r.M)), log(maximum(r.M)), length=9))
    for b in 1:length(edges)-1
        sel = [q for q in eachindex(r.M) if edges[b] <= r.M[q] < edges[b+1]]
        length(sel) < 20 && continue
        @printf("%-9.3f %-13.3e %-9d %-11.3f\n", z, sqrt(edges[b]*edges[b+1]), length(sel),
                mean(ratio[sel]))
    end
end

h5open(outfile, "w") do f
    f["z"] = ZS; f["nR_values"] = NRS
    HDF5.attributes(f)["N"]=N_RUN; HDF5.attributes(f)["L"]=L_RUN
    HDF5.attributes(f)["seed"]=SEED; HDF5.attributes(f)["f_min"]=F_MIN
    for (iz,z) in enumerate(ZS), (ii,nr) in enumerate(NRS)
        r = res[(iz,ii)]
        g = create_group(f, "z$(iz)_nR$(nr)")
        g["M"]=r.M; g["MG"]=r.MG; g["R"]=r.R
        g["x"]=r.x; g["y"]=r.y; g["zpos"]=r.z
        g["R_arr"]=r.R_arr; g["n_candidates"]=r.ncand; g["n_accepted"]=r.nacc
        HDF5.attributes(g)["z"]=z; HDF5.attributes(g)["n_R"]=nr
    end
end
println("\nwrote $outfile"); println("ANATOMY_DONE")
