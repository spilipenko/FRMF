# scripts/claiming_analysis.jl
# Instrument peak-patch claiming directly: how much Lagrangian volume is consumed at each
# smoothing step, as a function of redshift and of n_R.
#
# Motivation. Bond & Myers (1996) do NOT claim volume during the filter scan. There the
# filter hierarchy only produces candidate POINTS; each candidate's Lagrangian radius R_pk
# is then root-found on the (nearly unfiltered) field, and exclusion happens once,
# afterwards, on those physical radii, rank-ordered by mass (BM96 S3.1, S3.2, S4 step VI,
# Appendix E). Our compute_pp instead claims a sphere of the *smoothing* radius R at every
# step of a fixed grid -- so the volume removed per step is set by the grid spacing, and
# where the claiming starts depends on the threshold and hence on redshift.
#
# This script measures that directly by re-running compute_pp's loop with the claiming
# bookkeeping exposed: per R step, the number of candidates, the number accepted, and the
# cumulative fraction of the box claimed.
#
# Usage: JULIA_NUM_THREADS=8 julia --project=. scripts/claiming_analysis.jl [out.h5]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF
using .FRMF.PeakPatch: _collect_candidates, _claim_or_discard!
using .FRMF.GridField: make_k_grid, smooth_field_into!, _make_irfft_plan
using .FRMF.Barrier: setup!, reset!, compute_step!

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "claiming.h5")
mkpath(dirname(outfile))

const N_RUN = parse(Int, get(ENV, "FRMF_DIAG_N", "256"))
const L_RUN = parse(Float64, get(ENV, "FRMF_DIAG_L", "50.0"))
const NREAL = parse(Int, get(ENV, "FRMF_DIAG_NREAL", "3"))
const ZS    = [4.99898, 2.99992, 1.49935, 0.0]
const NRS   = [30, 59, 117]
const F_MIN = 0.2

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)
rho_m = rho_bar_m(cosmo)

# A transcription of compute_pp's _pp_pass with the per-step bookkeeping kept.
# ConstantBarrier only, so the barrier plays no role in what is measured.
function claim_trace(delta_hat, norm, N, L, z, n_R)
    cell = L/N; cellvol = cell^3
    R_arr = exp.(range(log(3cell), log(L/4), length=n_R))
    dc = delta_c(z, cosmo); Dz = growth_factor(z, cosmo); Dzi = Float32(1/Dz)
    k_cpu, _ = make_k_grid(N, L)
    work = Array{ComplexF32}(undef, N÷2+1, N, N)
    dR   = Array{Float32}(undef, N, N, N)
    plan = _make_irfft_plan(work, N)
    claimed = fill(false, N, N, N)
    prev = [i == 1 ? N : i-1 for i in 1:N]; next = [i == N ? 1 : i+1 for i in 1:N]
    newly = Int[]
    ncand = zeros(Int, n_R); nacc = zeros(Int, n_R)
    claimed_frac = zeros(n_R); mass_frac = zeros(n_R)
    for i in n_R:-1:1
        R = R_arr[i]
        smooth_field_into!(dR, work, delta_hat, k_cpu, R, N, norm, plan)
        thr = Float32(1.686) * Dzi
        cands = _collect_candidates(dR, claimed, thr, N, prev, next)
        Vnom = (4pi/3)*R^3/cellvol
        na = 0; newcells = 0
        for (cx,cy,cz,_) in cands
            claimed[cx,cy,cz] && continue
            acc, nnew = _claim_or_discard!(claimed, cx, cy, cz, R, cell, N, Vnom, F_MIN, newly)
            if acc; na += 1; newcells += nnew; end
        end
        ncand[i] = length(cands); nacc[i] = na
        claimed_frac[i] = count(claimed)/N^3
        mass_frac[i] = newcells/N^3
    end
    (R_arr, ncand, nacc, claimed_frac, mass_frac)
end

@printf("claiming analysis: N=%d L=%.0f, %d realizations\n\n", N_RUN, L_RUN, NREAL)
res = Dict{String,Any}()
for nr in NRS
    cf = zeros(NREAL, length(ZS), nr); mf = similar(cf)
    nc = zeros(Int, NREAL, length(ZS), nr); na = similar(nc)
    Rs = Float64[]
    for r in 1:NREAL
        dh, nf, _ = generate_field(N_RUN, L_RUN, A, cosmo; seed=r)
        for (iz,z) in enumerate(ZS)
            R, c, a, cfr, mfr = claim_trace(dh, nf, N_RUN, L_RUN, z, nr)
            Rs = R; nc[r,iz,:] = c; na[r,iz,:] = a; cf[r,iz,:] = cfr; mf[r,iz,:] = mfr
        end
        print("."); flush(stdout)
    end
    println(" n_R=$nr done")
    res["R_$nr"]=Rs; res["cf_$nr"]=cf; res["mf_$nr"]=mf; res["nc_$nr"]=nc; res["na_$nr"]=na
end

println("\nTotal Lagrangian volume claimed by the end of the walk (mean over realizations):")
@printf("%-10s", "z"); for nr in NRS; @printf(" n_R=%-10d", nr); end; println()
for (iz,z) in enumerate(ZS)
    @printf("%-10.3f", z)
    for nr in NRS; @printf(" %-15.4f", mean(res["cf_$nr"][:,iz,1])); end
    println()
end
println("\nFraction of the claimed volume taken at the FIRST (largest-R) third of the steps:")
@printf("%-10s", "z"); for nr in NRS; @printf(" n_R=%-10d", nr); end; println()
for (iz,z) in enumerate(ZS)
    @printf("%-10.3f", z)
    for nr in NRS
        mf = res["mf_$nr"]; n = size(mf,3); k = n ÷ 3
        tot = sum(mean(mf[:,iz,:], dims=1)); top = sum(mean(mf[:,iz,n-k+1:n], dims=1))
        @printf(" %-15s", tot > 0 ? @sprintf("%.4f", top/tot) : "-")
    end
    println()
end

h5open(outfile, "w") do f
    f["z"] = ZS; f["nR_values"] = NRS
    for nr in NRS
        g = create_group(f, "nR_$nr")
        g["R"]=res["R_$nr"]; g["claimed_frac"]=res["cf_$nr"]; g["mass_frac"]=res["mf_$nr"]
        g["n_candidates"]=res["nc_$nr"]; g["n_accepted"]=res["na_$nr"]
    end
    at = HDF5.attributes(f); at["N"]=N_RUN; at["L"]=L_RUN; at["f_min"]=F_MIN
    at["dim_order"]="[realization, redshift, R step]; R step 1 = smallest R"
end
println("\nwrote $outfile"); println("CLAIM_DONE")
