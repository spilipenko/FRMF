# scripts/plot_e2_vs_sim.jl
# Method E2 (shoreline + ODETableBarrier) vs the tabulated-P(k) simulations, Gaussian and Baldi
# tanh +1e4 ICs, at z=5 and z=0. Method P4 is overlaid because it uses the SAME collapse
# criterion through different machinery (peak-patch + exclusion instead of the shoreline), so
# the E2-P4 gap isolates the machinery and their common offset isolates the criterion.
#
# P4's curves are binned from the per-halo catalogs in p4_us.h5 (same field, seed and n_R), so
# no extra P4 run is needed. The Gaussian one is cross-checked against p1234_vs_sim.h5.
#
# Method B (shoreline + spherical barrier) and P1 (peak-patch + spherical barrier) are the two
# controls, so the four curves form a 2x2: {shoreline, peak-patch} x {spherical, ellipsoidal}.
# B vs P1 is machinery at fixed criterion; E2/B and P4/P1 are criterion at fixed machinery.
#
# Usage: julia --project=. scripts/plot_e2_vs_sim.jl [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot

R = joinpath(@__DIR__, "..", "results", "comparison")
outdir = length(ARGS) >= 1 ? ARGS[1] : R
mkpath(outdir)

M, ZS, nSH, ictags, mtags, Nn, Ll, nR = h5open(joinpath(R,"e2_vs_sim.h5"),"r") do f
    (read(f["M"]), read(f["z"]), read(f["n"]), read(f["ic_tags"]), read(f["method_tags"]),
     read(HDF5.attributes(f)["N"]), read(HDF5.attributes(f)["L"]),
     read(HDF5.attributes(f)["n_R"]))
end
iE2 = findfirst(==("E2"), mtags); iB = findfirst(==("B"), mtags)
nE2 = nSH[iE2,:,:,:]; nB = nSH[iB,:,:,:]
# Gaussian sims: 8 boxes, plus SMT on the same grid
Mg, zg, nsim_g, smt_g = h5open(joinpath(R,"gaussian_audit.h5"),"r") do f
    (read(f["M"]), read(f["z"]), read(f["n_sim"]), read(f["n_smt"]))
end
# p1e4 sims: 5 boxes
Mp, zp, nsim_p = h5open(joinpath(R,"sim_mf_p1e4.h5"),"r") do f
    (read(f["M"]), read(f["z"]), read(f["n_sim"]))
end
@assert maximum(abs.(Mg .- M)) < 1e-6*maximum(M) "gaussian sim grid differs from E2 grid"
@assert maximum(abs.(Mp .- M)) < 1e-6*maximum(M) "p1e4 sim grid differs from E2 grid"
# HDF5 dataset axes are reversed on read, so both files arrive as n_sim[box, z, M] and
# smt[z, M] in Julia regardless of how the writers declared them. Assert rather than trust.
@assert size(nsim_g) == (8, length(zg), length(M)) "unexpected gaussian n_sim layout $(size(nsim_g))"
@assert size(nsim_p) == (5, length(zp), length(M)) "unexpected p1e4 n_sim layout $(size(nsim_p))"
@assert size(smt_g)  == (length(zg), length(M))   "unexpected SMT layout $(size(smt_g))"

# P4 from the per-halo (u,s) catalogs, binned on the same grid
dlnM = log(M[end]/M[1])/(length(M)-1)
edges = vcat(M ./ exp(dlnM/2), M[end]*exp(dlnM/2))
function binmass(ms)
    cnt = zeros(Int, length(M))
    for m in ms; i = searchsortedlast(edges, m); 1 <= i <= length(M) && (cnt[i] += 1); end
    n = cnt ./ (Ll^3 * dlnM); n[cnt .== 0] .= NaN; n
end
nP4 = h5open(joinpath(R,"p4_us.h5"),"r") do f
    Dict((ic,iz) => binmass(read(f["$(ic)_z$(iz == 1 ? 5 : 0)"]["M"]))
         for ic in ictags, iz in 1:2)
end
# P1 (peak-patch, spherical) from the p1234 run -- Gaussian only, the machinery control
nq, tg = h5open(joinpath(R,"p1234_vs_sim.h5"),"r") do f
    (read(f["n"]), read(f["method_tags"]))
end
nP1_g = nq[findfirst(==("P1"), tg),:,:]
# consistency: P4 Gaussian binned here must match the p1234 run's P4 row
let
    ip4 = findfirst(==("P4"), tg)
    for iz in 1:2
        a = nP4[("gaussian",iz)]; b = nq[ip4,iz,:]
        d = maximum(filter(isfinite, abs.((a .- b)./b)); init=0.0)
        @printf("  check: P4 gaussian z=%.1f rebinned vs p1234 run, max rel diff %.2e\n",
                ZS[iz], d)
    end
end

ok(x) = isfinite(x) && x > 0
mask(v) = [ok(x) ? x : NaN for x in v]
izsim(zr, z) = argmin(abs.(zr .- z))
boxstat(ns, iz) = ([ (v=filter(ok, ns[:,iz,i]); isempty(v) ? NaN : mean(v)) for i in eachindex(M) ],
                   [ (v=filter(ok, ns[:,iz,i]); length(v)>1 ? std(v)/sqrt(length(v)) : NaN) for i in eachindex(M) ])

CASES = [(1,1,"Gaussian",      "\$z=5\$"), (1,2,"Gaussian",      "\$z=0\$"),
         (2,1,"Baldi \$+10^4\$","\$z=5\$"), (2,2,"Baldi \$+10^4\$","\$z=0\$")]
simfor(ic) = ic == 1 ? (nsim_g, zg, 8) : (nsim_p, zp, 5)

fig = plt.figure(figsize=(16.5, 8.2))
for (p,(ic,iz,icnm,znm)) in enumerate(CASES)
    ns, zr, nbox = simfor(ic); js = izsim(zr, ZS[iz])
    sm, se = boxstat(ns, js)
    e2 = nE2[ic,iz,:]; p4 = nP4[(ictags[ic],iz)]; b = nB[ic,iz,:]
    p1 = ic == 1 ? nP1_g[iz,:] : fill(NaN, length(M))
    # --- top: n(M) ---
    ax = fig.add_subplot(2, 4, p)
    ax.errorbar(M, mask(sm), yerr=se, color="black", lw=1.8, ls="--", marker="s", ms=4,
                capsize=2, zorder=10, label="simulation ($nbox boxes)")
    ic == 1 && ax.plot(M, mask(smt_g[js,:]), color="grey", lw=1.4, ls=":", label="SMT")
    ic == 1 && ax.plot(M, mask(p1), color="#c2381f", lw=1.3, ls="--", alpha=0.75,
                       label="P1 = peak-patch, spherical")
    ax.plot(M, mask(b), color="#1f77b4", lw=1.3, ls="--", alpha=0.75,
            label="B = shoreline, spherical")
    ax.plot(M, mask(p4), color="#c2381f", lw=1.9, marker="^", ms=3.5,
            label="P4 = peak-patch, \$T(u,s)\$")
    ax.plot(M, mask(e2), color="#1f77b4", lw=2.2, marker="o", ms=3.5,
            label="E2 = shoreline, \$T(u,s)\$")
    ax.set_xscale("log"); ax.set_yscale("log")
    dat = vcat(filter(ok, sm), filter(ok, e2), filter(ok, p4), filter(ok, b))
    if !isempty(dat)
        ax.set_ylim(minimum(dat)/3, maximum(dat)*3)
        xs = [M[i] for i in eachindex(M) if ok(sm[i])]
        isempty(xs) || ax.set_xlim(minimum(xs)/1.6, maximum(xs)*1.6)
    end
    ax.set_title("$icnm, $znm", fontsize=11); ax.grid(true, which="major", alpha=0.25)
    p == 1 && ax.set_ylabel("\$n(M)\\ [h^3{\\rm Mpc}^{-3}{\\rm dln}M^{-1}]\$")
    p == 1 && ax.legend(fontsize=7.5)
    # --- bottom: ratio to simulations ---
    ax2 = fig.add_subplot(2, 4, p+4)
    ax2.axhline(1.0, color="black", lw=1.2, ls="--")
    ax2.fill_between(M, mask(1 .- se./sm), mask(1 .+ se./sm), color="black", alpha=0.15, lw=0)
    rat(v) = [ (ok(v[i]) && ok(sm[i])) ? v[i]/sm[i] : NaN for i in eachindex(M) ]
    ic == 1 && ax2.plot(M, rat(smt_g[js,:]), color="grey", lw=1.4, ls=":", label="SMT")
    ic == 1 && ax2.plot(M, rat(p1), color="#c2381f", lw=1.3, ls="--", alpha=0.75, label="P1")
    ax2.plot(M, rat(b), color="#1f77b4", lw=1.3, ls="--", alpha=0.75, label="B")
    ax2.plot(M, rat(p4), color="#c2381f", lw=1.9, marker="^", ms=3.5, label="P4")
    ax2.plot(M, rat(e2), color="#1f77b4", lw=2.2, marker="o", ms=3.5, label="E2")
    ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_ylim(0.03, 8.0)
    let xs = [M[i] for i in eachindex(M) if ok(sm[i])]
        isempty(xs) || ax2.set_xlim(minimum(xs)/1.6, maximum(xs)*1.6)
    end
    ax2.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
    p == 1 && ax2.set_ylabel("\$n / n_{\\rm sim}\$")
    p == 1 && ax2.legend(fontsize=7.5)
    ax2.grid(true, which="major", alpha=0.25)
end
fig.suptitle("Collapse criterion vs machinery: {shoreline, peak-patch} x {spherical, \$T(u,s)\$} " *
             "vs simulations (N=$Nn, L=$(Int(Ll)), \$n_R\$=$nR, one realization)", fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "e2_vs_sim.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))

med(v) = (w = filter(isfinite, v); isempty(w) ? NaN : median(w))
println("\nMedian ratio to the simulation mean (bins where both are finite):")
@printf("%-10s %-9s %-9s %-9s %-9s %-9s %-9s\n", "case","z","E2","P4","B","P1","SMT")
for (ic,iz,_,_) in CASES
    ns, zr, _ = simfor(ic); js = izsim(zr, ZS[iz]); sm, _ = boxstat(ns, js)
    rr(v) = med([ (ok(v[i]) && ok(sm[i])) ? v[i]/sm[i] : NaN for i in eachindex(M) ])
    g = ic == 1
    @printf("%-10s %-9.3f %-9.3f %-9.3f %-9.3f %-9s %-9s\n", ictags[ic], ZS[iz],
            rr(nE2[ic,iz,:]), rr(nP4[(ictags[ic],iz)]), rr(nB[ic,iz,:]),
            g ? @sprintf("%.3f", rr(nP1_g[iz,:])) : "-",
            g ? @sprintf("%.3f", rr(smt_g[js,:])) : "-")
end

println("\nDecomposition. Machinery at fixed criterion, and criterion at fixed machinery:")
@printf("%-10s %-9s %-11s %-11s %-11s %-11s\n",
        "case","z","E2/P4","B/P1","E2/B","P4/P1")
for (ic,iz,_,_) in CASES
    e2 = nE2[ic,iz,:]; p4 = nP4[(ictags[ic],iz)]; b = nB[ic,iz,:]
    p1 = ic == 1 ? nP1_g[iz,:] : fill(NaN, length(M))
    rr(a,c) = med([ (ok(a[i]) && ok(c[i])) ? a[i]/c[i] : NaN for i in eachindex(M) ])
    f(x) = isfinite(x) ? @sprintf("%.3f", x) : "-"
    @printf("%-10s %-9.3f %-11s %-11s %-11s %-11s\n", ictags[ic], ZS[iz],
            f(rr(e2,p4)), f(rr(b,p1)), f(rr(e2,b)), f(rr(p4,p1)))
end
println("\nNon-Gaussian response n(+1e4)/n(gaussian), same seed:")
@printf("%-9s %-12s %-12s %-12s %-12s\n", "z","E2","P4","B","simulation")
for iz in 1:2
    smg, _ = boxstat(nsim_g, izsim(zg, ZS[iz])); smp, _ = boxstat(nsim_p, izsim(zp, ZS[iz]))
    r(a,b) = med([ (ok(a[i]) && ok(b[i])) ? a[i]/b[i] : NaN for i in eachindex(M) ])
    @printf("%-9.3f %-12.3f %-12.3f %-12.3f %-12.3f\n", ZS[iz],
            r(nE2[2,iz,:], nE2[1,iz,:]),
            r(nP4[("p1e4",iz)], nP4[("gaussian",iz)]),
            r(nB[2,iz,:], nB[1,iz,:]), r(smp, smg))
end
println("PLOT_DONE")
