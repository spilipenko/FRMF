# scripts/plot_m1e4.jl
# Baldi tanh -1e4 mass function at z=5 and z=0: simulation against Methods P1, P4 and PR4.
#
# The m1e4 simulation suite has ONE finished box (s1), so the shaded band is Poisson on the
# counts, not box-to-box scatter -- it understates the true uncertainty.
#
# Usage: julia --project=. scripts/plot_m1e4.jl [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot

R = joinpath(@__DIR__, "..", "results", "comparison")
outdir = length(ARGS) >= 1 ? ARGS[1] : R
mkpath(outdir)

M, ZS, nF, mtags, Nn, Ll, nR = h5open(joinpath(R,"m1e4_methods.h5"),"r") do f
    (read(f["M"]), read(f["z"]), read(f["n"]), read(f["method_tags"]),
     read(HDF5.attributes(f)["N"]), read(HDF5.attributes(f)["L"]),
     read(HDF5.attributes(f)["n_R"]))
end
Ms, zs, nsim, csim, Lsim = h5open(joinpath(R,"sim_mf_m1e4.h5"),"r") do f
    (read(f["M"]), read(f["z"]), read(f["n_sim"]), read(f["counts_sim"]),
     read(HDF5.attributes(f)["L"]))
end
@assert maximum(abs.(Ms .- M)) < 1e-6*maximum(M) "simulation grid differs from FRMF grid"
nbox = size(nsim, 1)

ok(x) = isfinite(x) && x > 0
mask(v) = [ok(x) ? x : NaN for x in v]
izsim(z) = argmin(abs.(zs .- z))
cols = Dict("P1"=>"#2a7f3f", "P4"=>"#c2381f", "PR4"=>"#1f77b4")
# PR4 coincides with P4 exactly at z=5 (identical catalogue), so dash it to keep both visible
sty  = Dict("P1"=>"-", "P4"=>"-", "PR4"=>"--")
mrk  = Dict("P1"=>"o", "P4"=>"^", "PR4"=>"v")

fig = plt.figure(figsize=(11.5, 8.4))
for (iz, z) in enumerate(ZS)
    js = izsim(z)
    sm = [ (v=filter(ok, nsim[:,js,i]); isempty(v) ? NaN : mean(v)) for i in eachindex(M) ]
    tot = [ sum(csim[:,js,i]) for i in eachindex(M) ]           # counts summed over boxes
    se  = [ ok(sm[i]) && tot[i] > 0 ? sm[i]/sqrt(tot[i]) : NaN for i in eachindex(M) ]
    ax = fig.add_subplot(2, 2, iz)
    ax.errorbar(M, mask(sm), yerr=se, color="black", lw=1.8, ls="--", marker="s", ms=4,
                capsize=2, zorder=10, label="simulation ($nbox box, Poisson)")
    for (im, mt) in enumerate(mtags)
        ax.plot(M, mask(nF[im,iz,:]), color=cols[mt], lw=2.0, ls=sty[mt], marker=mrk[mt],
                ms=3.5, label=mt)
    end
    ax.set_xscale("log"); ax.set_yscale("log")
    dat = vcat(filter(ok, sm), [x for im in eachindex(mtags) for x in filter(ok, nF[im,iz,:])])
    if !isempty(dat)
        ax.set_ylim(minimum(dat)/3, maximum(dat)*3)
        xs = [M[i] for i in eachindex(M) if ok(sm[i]) ||
              any(ok(nF[im,iz,i]) for im in eachindex(mtags))]
        isempty(xs) || ax.set_xlim(minimum(xs)/1.6, maximum(xs)*1.6)
    end
    ax.set_title(@sprintf("Baldi \$-10^4\$, \$z=%.0f\$  (sim \$z=%.3f\$)", z, zs[js]), fontsize=11)
    ax.grid(true, which="major", alpha=0.25)
    ax.set_ylabel("\$n(M)\\ [h^3{\\rm Mpc}^{-3}{\\rm dln}M^{-1}]\$")
    iz == 1 && ax.legend(fontsize=8)

    ax2 = fig.add_subplot(2, 2, iz+2)
    ax2.axhline(1.0, color="black", lw=1.2, ls="--")
    ax2.fill_between(M, mask(1 .- se./sm), mask(1 .+ se./sm), color="black", alpha=0.15, lw=0)
    for (im, mt) in enumerate(mtags)
        r = [ (ok(nF[im,iz,i]) && ok(sm[i])) ? nF[im,iz,i]/sm[i] : NaN for i in eachindex(M) ]
        ax2.plot(M, r, color=cols[mt], lw=2.0, ls=sty[mt], marker=mrk[mt], ms=3.5, label=mt)
    end
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_ylim(0.2, 8.0)
    let xs = [M[i] for i in eachindex(M) if ok(sm[i])]
        isempty(xs) || ax2.set_xlim(minimum(xs)/1.6, maximum(xs)*1.6)
    end
    ax2.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$"); ax2.set_ylabel("\$n / n_{\\rm sim}\$")
    ax2.grid(true, which="major", alpha=0.25)
    iz == 1 && ax2.legend(fontsize=8)
end
fig.suptitle("Baldi \$f_{\\rm NL}\$ tanh \$-10^4\$: simulation vs Methods P1, P4, PR4 " *
             "(N=$Nn, L=$(Int(Ll)), \$n_R\$=$nR, one realization)", fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "m1e4_methods.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))

med(v) = (w = filter(isfinite, v); isempty(w) ? NaN : median(w))
println("\nMedian ratio to the simulation (bins where both are finite):")
@printf("%-9s %-7s", "z", "bins"); for mt in mtags; @printf(" %-10s", mt); end; println()
for (iz, z) in enumerate(ZS)
    js = izsim(z)
    sm = [ (v=filter(ok, nsim[:,js,i]); isempty(v) ? NaN : mean(v)) for i in eachindex(M) ]
    @printf("%-9.1f", z)
    nb = count(i -> ok(sm[i]) && ok(nF[1,iz,i]), eachindex(M))
    @printf(" %-7d", nb)
    for im in eachindex(mtags)
        @printf(" %-10.4f", med([ (ok(nF[im,iz,i]) && ok(sm[i])) ? nF[im,iz,i]/sm[i] : NaN
                                  for i in eachindex(M) ]))
    end
    println()
end

# Counts must be compared ON THE MASS GRID for both sides. The simulation catalog reaches far
# below M_grid[1] (113 particles) -- at z=5 only 217 of its 23315 isolated halos land in the
# grid at all -- and FRMF likewise records patches whose claimed mass falls below the first bin.
# Recover in-grid counts from the binned densities: counts = n * V * dlnM.
dlnM = log(M[end]/M[1])/(length(M)-1)
println("\nHalo counts INSIDE the mass grid (one FRMF realization / one simulation box):")
@printf("%-9s", "z"); for mt in mtags; @printf(" %-10s", mt); end
@printf(" %-12s %-16s\n","simulation","sim all masses")
for (iz, z) in enumerate(ZS)
    js = izsim(z)
    @printf("%-9.1f", z)
    for im in eachindex(mtags)
        @printf(" %-10.0f", sum(x for x in nF[im,iz,:] if ok(x)) * Lsim^3 * dlnM)
    end
    @printf(" %-12d %-16s\n", sum(csim[:,js,:]),
            z > 1 ? "23315" : "345086")
end

# Non-Gaussian response n(-1e4)/n(gaussian). The +1e4 model showed every method overpredicting
# this badly at z=5, so the -1e4 sign is the obvious cross-check: a suppression rather than an
# enhancement, driven by the same bispectrum with the opposite sign.
# Gaussian counterparts come from the existing same-seed runs: P1 from p1234_vs_sim.h5, P4 from
# the p4_us.h5 catalogues, PR4 from pr4_vs_sim.h5.
dlnM2 = log(M[end]/M[1])/(length(M)-1)
edges = vcat(M ./ exp(dlnM2/2), M[end]*exp(dlnM2/2))
function binmass(ms)
    c = zeros(Int, length(M))
    for m in ms; i = searchsortedlast(edges, m); 1 <= i <= length(M) && (c[i] += 1); end
    n = c ./ (Ll^3 * dlnM2); n[c .== 0] .= NaN; n
end
nq, tg = h5open(joinpath(R,"p1234_vs_sim.h5"),"r") do f
    (read(f["n"]), read(f["method_tags"]))
end
gP1 = nq[findfirst(==("P1"), tg),:,:]
gP4 = h5open(joinpath(R,"p4_us.h5"),"r") do f
    [binmass(read(f["gaussian_z5"]["M"])), binmass(read(f["gaussian_z0"]["M"]))]
end
nPR, modes, itp = h5open(joinpath(R,"pr4_vs_sim.h5"),"r") do f
    (read(f["n"]), read(f["mode_tags"]), read(f["interp"]))
end
# m1e4_methods.h5 was produced before sub-grid interpolation of Rmax existed, so pair it with
# the FLOORED Gaussian run -- mixing an interpolated denominator with a floored numerator would
# put a spurious ~30% into the non-Gaussian response at z=5.
gPR4 = nPR[findfirst(!, itp), findfirst(==("rmax"), modes), 1, :, :]
nsg, csg, zg = h5open(joinpath(R,"gaussian_audit.h5"),"r") do f
    (read(f["n_sim"]), read(f["counts_sim"]), read(f["z"]))
end
println("\nNon-Gaussian response n(-1e4)/n(gaussian), median over mass bins:")
@printf("%-7s %-7s %-10s %-10s %-10s %-12s\n","z","bins","P1","P4","PR4","simulation")
for (iz, z) in enumerate(ZS)
    js = izsim(z); jg = argmin(abs.(zg .- z))
    smM = [ (v=filter(ok, nsim[:,js,i]); isempty(v) ? NaN : mean(v)) for i in eachindex(M) ]
    smG = [ (v=filter(ok, nsg[:,jg,i]); isempty(v) ? NaN : mean(v)) for i in eachindex(M) ]
    gauss = [gP1[iz,:], gP4[iz], gPR4[iz,:]]
    rr(a,b) = med([ (ok(a[i]) && ok(b[i])) ? a[i]/b[i] : NaN for i in eachindex(M) ])
    nb = count(i -> ok(smM[i]) && ok(smG[i]), eachindex(M))
    @printf("%-7.1f %-7d %-10.4f %-10.4f %-10.4f %-12.4f\n", z, nb,
            rr(nF[1,iz,:], gauss[1]), rr(nF[2,iz,:], gauss[2]), rr(nF[3,iz,:], gauss[3]),
            rr(smM, smG))
end
println("  (one m1e4 box; at z=5 only 5 mass bins are occupied, so these are indicative only)")
println("PLOT_DONE")
