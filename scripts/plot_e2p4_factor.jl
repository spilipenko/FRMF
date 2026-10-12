# scripts/plot_e2p4_factor.jl
# Effect of the 0.84 barrier rescale on E2 and P4, against the simulations, at z=5 and z=0 for
# Gaussian and Baldi tanh +1e4 ICs. The spherical-barrier controls (B for the shoreline, P1 for
# peak-patch) are drawn as thin dashed lines: T(u,s) >= 1 always, so the rescale can only move a
# method toward -- or past -- its own spherical control, and the controls say where that is.
#
# Usage: julia --project=. scripts/plot_e2p4_factor.jl [outdir]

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
nE2_10 = nSH[findfirst(==("E2"), mtags),:,:,:]
nB     = nSH[findfirst(==("B"),  mtags),:,:,:]
nF, mt084, FAC = h5open(joinpath(R,"e2p4_factor084.h5"),"r") do f
    (read(f["n"]), read(f["method_tags"]), read(HDF5.attributes(f)["factor"]))
end
nE2_084 = nF[findfirst(==("E2"), mt084),:,:,:]
nP4_084 = nF[findfirst(==("P4"), mt084),:,:,:]

Mg, zg, nsim_g, smt_g, cnt_g = h5open(joinpath(R,"gaussian_audit.h5"),"r") do f
    (read(f["M"]), read(f["z"]), read(f["n_sim"]), read(f["n_smt"]), read(f["counts_sim"]))
end
Mp, zp, nsim_p, cnt_p = h5open(joinpath(R,"sim_mf_p1e4.h5"),"r") do f
    (read(f["M"]), read(f["z"]), read(f["n_sim"]), read(f["counts_sim"]))
end
@assert maximum(abs.(Mg .- M)) < 1e-6*maximum(M) && maximum(abs.(Mp .- M)) < 1e-6*maximum(M)

# P4(factor=1.0) rebinned from the per-halo catalogs, and P1 from the p1234 run
dlnM = log(M[end]/M[1])/(length(M)-1)
edges = vcat(M ./ exp(dlnM/2), M[end]*exp(dlnM/2))
function binmass(ms)
    cnt = zeros(Int, length(M))
    for m in ms; i = searchsortedlast(edges, m); 1 <= i <= length(M) && (cnt[i] += 1); end
    n = cnt ./ (Ll^3 * dlnM); n[cnt .== 0] .= NaN; n
end
nP4_10 = h5open(joinpath(R,"p4_us.h5"),"r") do f
    Dict((ic,iz) => binmass(read(f["$(ic)_z$(iz == 1 ? 5 : 0)"]["M"]))
         for ic in ictags, iz in 1:2)
end
nq, tg = h5open(joinpath(R,"p1234_vs_sim.h5"),"r") do f
    (read(f["n"]), read(f["method_tags"]))
end
nP1_g = nq[findfirst(==("P1"), tg),:,:]

ok(x) = isfinite(x) && x > 0
mask(v) = [ok(x) ? x : NaN for x in v]
izsim(zr, z) = argmin(abs.(zr .- z))
boxstat(ns, iz) = ([ (v=filter(ok, ns[:,iz,i]); isempty(v) ? NaN : mean(v)) for i in eachindex(M) ],
                   [ (v=filter(ok, ns[:,iz,i]); length(v)>1 ? std(v)/sqrt(length(v)) : NaN) for i in eachindex(M) ])
simfor(ic) = ic == 1 ? (nsim_g, zg, 8) : (nsim_p, zp, 5)
CASES = [(1,1,"Gaussian"), (1,2,"Gaussian"), (2,1,"Baldi \$+10^4\$"), (2,2,"Baldi \$+10^4\$")]

fig = plt.figure(figsize=(16.5, 8.2))
for (p,(ic,iz,icnm)) in enumerate(CASES)
    ns, zr, nbox = simfor(ic); js = izsim(zr, ZS[iz]); sm, se = boxstat(ns, js)
    curves = [("E2 \$f\$=1.00", nE2_10[ic,iz,:],  "#1f77b4", "-",  2.2, "o"),
              ("E2 \$f\$=0.84", nE2_084[ic,iz,:], "#6fb3e0", "-",  2.2, "o"),
              ("P4 \$f\$=1.00", nP4_10[(ictags[ic],iz)], "#c2381f", "-", 1.9, "^"),
              ("P4 \$f\$=0.84", nP4_084[ic,iz,:], "#e8956f", "-",  1.9, "^")]
    ctrl = [("B (spherical)", nB[ic,iz,:], "#1f77b4"),
            ("P1 (spherical)", ic == 1 ? nP1_g[iz,:] : fill(NaN, length(M)), "#c2381f")]
    ax = fig.add_subplot(2, 4, p)
    ax.errorbar(M, mask(sm), yerr=se, color="black", lw=1.8, ls="--", marker="s", ms=4,
                capsize=2, zorder=10, label="simulation ($nbox boxes)")
    for (lb,v,c) in ctrl; ax.plot(M, mask(v), color=c, lw=1.2, ls=":", alpha=0.8, label=lb); end
    for (lb,v,c,st,lw,mk) in curves
        ax.plot(M, mask(v), color=c, lw=lw, ls=st, marker=mk, ms=3.2, label=lb)
    end
    ax.set_xscale("log"); ax.set_yscale("log")
    dat = vcat(filter(ok, sm), [x for (_,v,_,_,_,_) in curves for x in filter(ok, v)])
    if !isempty(dat)
        ax.set_ylim(minimum(dat)/3, maximum(dat)*3)
        xs = [M[i] for i in eachindex(M) if ok(sm[i])]
        isempty(xs) || ax.set_xlim(minimum(xs)/1.6, maximum(xs)*1.6)
    end
    ax.set_title(@sprintf("%s, \$z=%.0f\$", icnm, ZS[iz]), fontsize=11)
    ax.grid(true, which="major", alpha=0.25)
    p == 1 && ax.set_ylabel("\$n(M)\\ [h^3{\\rm Mpc}^{-3}{\\rm dln}M^{-1}]\$")
    p == 1 && ax.legend(fontsize=7)
    ax2 = fig.add_subplot(2, 4, p+4)
    ax2.axhline(1.0, color="black", lw=1.2, ls="--")
    ax2.fill_between(M, mask(1 .- se./sm), mask(1 .+ se./sm), color="black", alpha=0.15, lw=0)
    rat(v) = [ (ok(v[i]) && ok(sm[i])) ? v[i]/sm[i] : NaN for i in eachindex(M) ]
    for (lb,v,c) in ctrl; ax2.plot(M, rat(v), color=c, lw=1.2, ls=":", alpha=0.8); end
    for (lb,v,c,st,lw,mk) in curves
        ax2.plot(M, rat(v), color=c, lw=lw, ls=st, marker=mk, ms=3.2, label=lb)
    end
    ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_ylim(0.03, 8.0)
    let xs = [M[i] for i in eachindex(M) if ok(sm[i])]
        isempty(xs) || ax2.set_xlim(minimum(xs)/1.6, maximum(xs)*1.6)
    end
    ax2.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
    p == 1 && ax2.set_ylabel("\$n / n_{\\rm sim}\$")
    ax2.grid(true, which="major", alpha=0.25)
end
fig.suptitle("Effect of the barrier rescale \$f\$ on E2 and P4 (\$f\$=1.00 vs \$f\$=$(FAC)), " *
             "with each method's spherical control (N=$Nn, L=$(Int(Ll)), \$n_R\$=$nR, one realization)",
             fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "e2p4_factor.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))

med(v) = (w = filter(isfinite, v); isempty(w) ? NaN : median(w))
println("\nMedian ratio to the simulation mean:")
@printf("%-10s %-7s %-10s %-10s %-10s %-10s %-10s %-10s\n",
        "case","z","E2 f=1.0","E2 f=.84","P4 f=1.0","P4 f=.84","B sph","P1 sph")
for (ic,iz,_) in CASES
    ns, zr, _ = simfor(ic); js = izsim(zr, ZS[iz]); sm, _ = boxstat(ns, js)
    rr(v) = med([ (ok(v[i]) && ok(sm[i])) ? v[i]/sm[i] : NaN for i in eachindex(M) ])
    g = ic == 1
    @printf("%-10s %-7.1f %-10.3f %-10.3f %-10.3f %-10.3f %-10.3f %-10s\n",
            ictags[ic], ZS[iz], rr(nE2_10[ic,iz,:]), rr(nE2_084[ic,iz,:]),
            rr(nP4_10[(ictags[ic],iz)]), rr(nP4_084[ic,iz,:]), rr(nB[ic,iz,:]),
            g ? @sprintf("%.3f", rr(nP1_g[iz,:])) : "-")
end
println("\nWhat the rescale bought, and where it lands relative to the spherical control:")
@printf("%-10s %-7s %-14s %-14s %-14s %-14s\n",
        "case","z","E2 .84/1.0","P4 .84/1.0","E2(.84)/B","P4(.84)/P1")
for (ic,iz,_) in CASES
    rr(a,b) = med([ (ok(a[i]) && ok(b[i])) ? a[i]/b[i] : NaN for i in eachindex(M) ])
    f(x) = isfinite(x) ? @sprintf("%.3f", x) : "-"
    p1 = ic == 1 ? nP1_g[iz,:] : fill(NaN, length(M))
    @printf("%-10s %-7.1f %-14s %-14s %-14s %-14s\n", ictags[ic], ZS[iz],
            f(rr(nE2_084[ic,iz,:], nE2_10[ic,iz,:])),
            f(rr(nP4_084[ic,iz,:], nP4_10[(ictags[ic],iz)])),
            f(rr(nE2_084[ic,iz,:], nB[ic,iz,:])), f(rr(nP4_084[ic,iz,:], p1)))
end
# Non-Gaussian response. Report the agreement BIN BY BIN, not as a ratio of two medians over
# mass: the response is strongly mass-dependent (1.7 to 6.0 across bins at z=5), so two medians
# can land on different bins and agree by coincidence. Restricted to bins holding >=100
# simulated halos summed over boxes in BOTH variants, which drops the few-halo tail where the
# ratio is meaningless.
println("\nNon-Gaussian response n(+1e4)/n(gaussian), median over mass bins:")
@printf("%-10s %-11s %-11s %-11s %-11s %-11s\n",
        "z","E2 f=1.0","E2 f=.84","P4 f=1.0","P4 f=.84","simulation")
for iz in 1:2
    smg,_ = boxstat(nsim_g, izsim(zg, ZS[iz])); smp,_ = boxstat(nsim_p, izsim(zp, ZS[iz]))
    r(a,b) = med([ (ok(a[i]) && ok(b[i])) ? a[i]/b[i] : NaN for i in eachindex(M) ])
    @printf("%-10.1f %-11.3f %-11.3f %-11.3f %-11.3f %-11.3f\n", ZS[iz],
            r(nE2_10[2,iz,:], nE2_10[1,iz,:]), r(nE2_084[2,iz,:], nE2_084[1,iz,:]),
            r(nP4_10[("p1e4",iz)], nP4_10[("gaussian",iz)]),
            r(nP4_084[2,iz,:], nP4_084[1,iz,:]), r(smp, smg))
end

println("\nHow well each method reproduces that response, BIN BY BIN (1.0 = perfect).")
println("Median over well-sampled bins, [min, max] in brackets:")
@printf("%-6s %-6s %-21s %-21s %-21s %-21s\n",
        "z","bins","P4 f=0.84","P4 f=1.0","E2 f=0.84","E2 f=1.0")
for iz in 1:2
    jg = izsim(zg, ZS[iz]); jp = izsim(zp, ZS[iz])
    smg,_ = boxstat(nsim_g, jg); smp,_ = boxstat(nsim_p, jp)
    tg = [sum(cnt_g[:,jg,i]) for i in eachindex(M)]
    tp = [sum(cnt_p[:,jp,i]) for i in eachindex(M)]
    good = [i for i in eachindex(M) if ok(smg[i]) && ok(smp[i]) && tg[i] >= 100 && tp[i] >= 100]
    simr = [smp[i]/smg[i] for i in good]
    function stat(a, b)
        v = Float64[]
        for (q,i) in enumerate(good)
            (ok(a[i]) && ok(b[i])) && push!(v, (a[i]/b[i])/simr[q])
        end
        isempty(v) ? "-" : @sprintf("%.3f  [%.2f, %.2f]", median(v), minimum(v), maximum(v))
    end
    @printf("%-6.1f %-6d %-21s %-21s %-21s %-21s\n", ZS[iz], length(good),
            stat(nP4_084[2,iz,:], nP4_084[1,iz,:]),
            stat(nP4_10[("p1e4",iz)], nP4_10[("gaussian",iz)]),
            stat(nE2_084[2,iz,:], nE2_084[1,iz,:]), stat(nE2_10[2,iz,:], nE2_10[1,iz,:]))
end
println("PLOT_DONE")
