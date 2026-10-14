# scripts/plot_pr4_vs_sim.jl
# Method PR4 (peak-radius, FRMF_PR.md) against the simulations and against P4, which differs
# from it only in that P4 accepts a peak at the filter scale it was found at while PR4 uses the
# largest radius at which the cell cleared the barrier. The :current control (claim at the
# filter scale, keep PR's enlarged candidate set) separates PR's two effects.
#
# Usage: julia --project=. scripts/plot_pr4_vs_sim.jl [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot

R = joinpath(@__DIR__, "..", "results", "comparison")
outdir = length(ARGS) >= 1 ? ARGS[1] : R
mkpath(outdir)

M, ZS, nPR, ictags, modes, itp, Nn, Ll, nR = h5open(joinpath(R,"pr4_vs_sim.h5"),"r") do f
    (read(f["M"]), read(f["z"]), read(f["n"]), read(f["ic_tags"]), read(f["mode_tags"]),
     read(f["interp"]), read(HDF5.attributes(f)["N"]), read(HDF5.attributes(f)["L"]),
     read(HDF5.attributes(f)["n_R"]))
end
iT = findfirst(identity, itp); iF = findfirst(!, itp); irm = findfirst(==("rmax"), modes)
nPR_rmax = nPR[iT,irm,:,:,:]                       # the method: interpolated Rmax
nPR_flr  = nPR[iF,irm,:,:,:]                       # same, Rmax floored to the filter grid
nPR_cur  = nPR[iT,findfirst(==("current"), modes),:,:,:]

Mg, zg, nsim_g, smt_g, cnt_g = h5open(joinpath(R,"gaussian_audit.h5"),"r") do f
    (read(f["M"]), read(f["z"]), read(f["n_sim"]), read(f["n_smt"]), read(f["counts_sim"]))
end
Mp, zp, nsim_p, cnt_p = h5open(joinpath(R,"sim_mf_p1e4.h5"),"r") do f
    (read(f["M"]), read(f["z"]), read(f["n_sim"]), read(f["counts_sim"]))
end
@assert maximum(abs.(Mg .- M)) < 1e-6*maximum(M) && maximum(abs.(Mp .- M)) < 1e-6*maximum(M)

dlnM = log(M[end]/M[1])/(length(M)-1); edges = vcat(M ./ exp(dlnM/2), M[end]*exp(dlnM/2))
function binmass(ms)
    cnt = zeros(Int, length(M))
    for m in ms; i = searchsortedlast(edges, m); 1 <= i <= length(M) && (cnt[i] += 1); end
    n = cnt ./ (Ll^3 * dlnM); n[cnt .== 0] .= NaN; n
end
nP4 = h5open(joinpath(R,"p4_us.h5"),"r") do f
    Dict((ic,iz) => binmass(read(f["$(ic)_z$(iz == 1 ? 5 : 0)"]["M"])) for ic in ictags, iz in 1:2)
end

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
    curves = [("P4 (filter scale)",       nP4[(ictags[ic],iz)], "#c2381f", "-",  1.9, "^"),
              ("PR4 (\$R_{\\max}\$ floored)", nPR_flr[ic,iz,:],  "#6fb3e0", "--", 1.5, ""),
              ("PR4 (\$R_{\\max}\$ interp.)", nPR_rmax[ic,iz,:], "#1f77b4", "-",  2.2, "o")]
    ax = fig.add_subplot(2, 4, p)
    ax.errorbar(M, mask(sm), yerr=se, color="black", lw=1.8, ls="--", marker="s", ms=4,
                capsize=2, zorder=10, label="simulation ($nbox boxes)")
    ic == 1 && ax.plot(M, mask(smt_g[js,:]), color="grey", lw=1.3, ls=":", label="SMT")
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
    p == 1 && ax.legend(fontsize=7.5)
    ax2 = fig.add_subplot(2, 4, p+4)
    ax2.axhline(1.0, color="black", lw=1.2, ls="--")
    ax2.fill_between(M, mask(1 .- se./sm), mask(1 .+ se./sm), color="black", alpha=0.15, lw=0)
    rat(v) = [ (ok(v[i]) && ok(sm[i])) ? v[i]/sm[i] : NaN for i in eachindex(M) ]
    ic == 1 && ax2.plot(M, rat(smt_g[js,:]), color="grey", lw=1.3, ls=":")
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
fig.suptitle("Method PR4 (each peak claims its maximal barrier-clearing radius), with and " *
             "without sub-grid interpolation of \$R_{\\max}\$ " *
             "(N=$Nn, L=$(Int(Ll)), \$n_R\$=$nR, one realization)", fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "pr4_vs_sim.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))

med(v) = (w = filter(isfinite, v); isempty(w) ? NaN : median(w))
println("\nMedian ratio to the simulation mean:")
@printf("%-10s %-7s %-13s %-13s %-8s %-10s %-10s\n","case","z","PR4 interp","PR4 floored",
        "gain","P4","SMT")
for (ic,iz,_) in CASES
    ns, zr, _ = simfor(ic); js = izsim(zr, ZS[iz]); sm, _ = boxstat(ns, js)
    rr(v) = med([ (ok(v[i]) && ok(sm[i])) ? v[i]/sm[i] : NaN for i in eachindex(M) ])
    a = rr(nPR_flr[ic,iz,:]); b = rr(nPR_rmax[ic,iz,:])
    @printf("%-10s %-7.1f %-13.3f %-13.3f %-8.3f %-10.3f %-10s\n", ictags[ic], ZS[iz],
            b, a, b/a, rr(nP4[(ictags[ic],iz)]),
            ic == 1 ? @sprintf("%.3f", rr(smt_g[js,:])) : "-")
end

println("\nPR4 relative to P4, and the two effects separated:")
@printf("%-10s %-7s %-14s %-16s %-16s\n","case","z","PR4/P4","candidate set","radius effect")
@printf("%-10s %-7s %-14s %-16s %-16s\n","","","","(:current/P4)","(Rmax/:current)")
for (ic,iz,_) in CASES
    rr(a,b) = med([ (ok(a[i]) && ok(b[i])) ? a[i]/b[i] : NaN for i in eachindex(M) ])
    p4 = nP4[(ictags[ic],iz)]
    @printf("%-10s %-7.1f %-14.3f %-16.3f %-16.3f\n", ictags[ic], ZS[iz],
            rr(nPR_rmax[ic,iz,:], p4), rr(nPR_cur[ic,iz,:], p4),
            rr(nPR_rmax[ic,iz,:], nPR_cur[ic,iz,:]))
end

println("\nNon-Gaussian response, per mass bin (1.0 = matches simulation).")
println("Median over bins with >=100 simulated halos in both variants, [min, max]:")
@printf("%-6s %-6s %-22s %-22s\n","z","bins","PR4 (Rmax)","P4")
for iz in 1:2
    jg = izsim(zg, ZS[iz]); jp = izsim(zp, ZS[iz])
    smg,_ = boxstat(nsim_g, jg); smp,_ = boxstat(nsim_p, jp)
    tg = [sum(cnt_g[:,jg,i]) for i in eachindex(M)]; tp = [sum(cnt_p[:,jp,i]) for i in eachindex(M)]
    good = [i for i in eachindex(M) if ok(smg[i]) && ok(smp[i]) && tg[i] >= 100 && tp[i] >= 100]
    simr = [smp[i]/smg[i] for i in good]
    function stat(a,b)
        v = Float64[]
        for (q,i) in enumerate(good); (ok(a[i]) && ok(b[i])) && push!(v, (a[i]/b[i])/simr[q]); end
        isempty(v) ? "-" : @sprintf("%.3f  [%.2f, %.2f]", median(v), minimum(v), maximum(v))
    end
    @printf("%-6.1f %-6d %-22s %-22s\n", ZS[iz], length(good),
            stat(nPR_rmax[2,iz,:], nPR_rmax[1,iz,:]),
            stat(nP4[("p1e4",iz)], nP4[("gaussian",iz)]))
end
println("PLOT_DONE")
