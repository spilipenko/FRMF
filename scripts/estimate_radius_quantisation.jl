# scripts/estimate_radius_quantisation.jl
# How much would interpolating R_pk between n_R grid points change the mass function?
#
# Method PR assigns Rmax = the largest GRID radius at which a cell cleared the barrier, i.e. it
# floors the true continuous R* to the filter grid. Interpolating would recover R* somewhere
# between that grid point and the next. This script bounds the effect before implementing it.
#
# The bound is exact and needs no interpolation, because the two grids are locked together:
# M ~ R^3 and both are log-uniform, so dlnM = 3*dlnR and ONE R-grid step is exactly ONE mass
# bin. Rounding every radius up one step therefore maps n_new(M_i) = n_old(M_{i-1}) -- a rigid
# shift of the measured mass function by one bin, with halo number conserved.
#
# Validity: the rescaling M -> M*f^3 assumes patches are isolated (no overlap feedback). The
# claimed volume fraction is 0.6% at z=5, so this is excellent there; it is 39% at z=0, where
# bigger radii overlap more, masses grow by less than f^3 and candidates are lost to f_min --
# so the z=0 numbers below are upper bounds the real implementation will not reach.
#
# Usage: julia --project=. scripts/estimate_radius_quantisation.jl

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
L, N, NR = 100.0, 512, 30
cell = L/N
R = exp.(range(log(3cell), log(L/4), length=NR))
M = mass_from_R.(R, Ref(cosmo))
dlnR = log(R[end]/R[1])/(NR-1)
dlnM = log(M[end]/M[1])/(NR-1)

@printf("Filter grid: n_R=%d -> dlnR=%.5f, R step f=%.4f\n", NR, dlnR, exp(dlnR))
@printf("Mass grid:   dlnM=%.5f, and 3*dlnR=%.5f -> identical, mass step f^3=%.4f\n",
        dlnM, 3dlnR, exp(dlnM))
@printf("=> rounding every radius up one grid step shifts the MF up exactly one mass bin.\n\n")

R2 = joinpath(@__DIR__, "..", "results", "comparison")
nPR, modes = h5open(joinpath(R2,"pr4_vs_sim.h5"),"r") do f
    (read(f["n"]), read(f["mode_tags"]))
end
nrm = nPR[findfirst(==("rmax"), modes),1,:,:]
nq, tg = h5open(joinpath(R2,"p1234_vs_sim.h5"),"r") do f
    (read(f["n"]), read(f["method_tags"]))
end
nP1 = nq[findfirst(==("P1"), tg),:,:]
nsg, csg = h5open(joinpath(R2,"gaussian_audit.h5"),"r") do f
    (read(f["n_sim"]), read(f["counts_sim"]))
end
ok(x) = isfinite(x) && x > 0
med(v) = (w = filter(isfinite, v); isempty(w) ? NaN : median(w))

# Shift by `s` bins in log-mass. s=1 is exact; fractional s interpolates the measured curve
# log-log, which is why only the s=1 column is assumption-free.
function shift(v, s)
    out = fill(NaN, length(v)); lv = [ok(x) ? log(x) : NaN for x in v]
    for i in eachindex(v)
        x = i - s; j = floor(Int, x); t = x - j
        (1 <= j && j+1 <= length(v)) || continue
        (isfinite(lv[j]) && isfinite(lv[j+1])) || continue
        out[i] = exp((1-t)*lv[j] + t*lv[j+1])
    end
    out
end

for (iz, jg, zl, vol) in ((1,1,"z=5",0.0064), (2,4,"z=0",0.3904))
    sm  = [ (v=filter(ok, nsg[:,jg,i]); isempty(v) ? NaN : mean(v)) for i in eachindex(M) ]
    tot = [ sum(csg[:,jg,i]) for i in eachindex(M) ]
    good = [i for i in eachindex(M) if ok(sm[i]) && tot[i] >= 50]
    @printf("=== %s, %d bins with >=50 simulated halos; claimed volume fraction %.4f ===\n",
            zl, length(good), vol)
    @printf("%-7s %-12s %-12s %-12s %-10s\n",
            "method", "as computed", "half bin", "full bin (max)", "slope a")
    for (nm, v) in (("PR4", nrm[iz,:]), ("P1", nP1[iz,:]))
        rr(w) = med([ (ok(w[i]) && ok(sm[i])) ? w[i]/sm[i] : NaN for i in good ])
        a = med([ (ok(v[i]) && ok(v[i-1])) ? log(v[i-1]/v[i])/dlnM : NaN for i in good if i > 1 ])
        @printf("%-7s %-12.3f %-12.3f %-12.3f %-10.2f\n",
                nm, rr(v), rr(shift(v,0.5)), rr(shift(v,1.0)), a)
    end
    println()
end

println("Ratios are to the 8-box simulation mean. 'as computed' floors R to the grid (current")
println("behaviour); 'full bin' rounds every R up one step (the most interpolation could do);")
println("'half bin' is the mean if R* falls uniformly in log inside its bin.\n")

println("How the bound scales with the filter grid (slope a=1.96, the z=5 value):")
@printf("%-8s %-10s %-12s %-14s\n", "n_R", "dlnR", "mass step", "max MF factor")
for nr in (15, 30, 60, 120)
    dl = log((L/4)/(3cell))/(nr-1)
    @printf("%-8d %-10.5f %-12.4f %-14.2f\n", nr, dl, exp(3dl), exp(3dl)^1.96)
end
println("\nThe quantisation bias is an n_R artifact that dies as 1/n_R in the exponent, so it is")
println("a candidate contributor to the documented n_R non-convergence of the peak-patch family.")
