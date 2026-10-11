# scripts/plot_p1234_vs_sim.jl
# Methods P1-P4 against the simulated Gaussian mass functions at z=5 and z=0.
# Top row: n(M). Bottom row: ratio to the 8-box simulation mean, which is where the
# barrier differences actually show.
#
# Usage: julia --project=. scripts/plot_p1234_vs_sim.jl [p1234.h5] [audit.h5] [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot

src   = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__,"..","results","comparison","p1234_vs_sim.h5")
audit = length(ARGS) >= 2 ? ARGS[2] : joinpath(@__DIR__,"..","results","comparison","gaussian_audit.h5")
outdir= length(ARGS) >= 3 ? ARGS[3] : joinpath(@__DIR__,"..","results","comparison")
mkpath(outdir)

M, ZS, n, tags, Nn, Ll, nR = h5open(src,"r") do f
    (read(f["M"]), read(f["z"]), read(f["n"]), read(f["method_tags"]),
     read(attributes(f)["N"]), read(attributes(f)["L"]), read(attributes(f)["n_R"]))
end
Msim, zsim, nsim, smt = h5open(audit,"r") do f
    (read(f["M"]), read(f["z"]), read(f["n_sim"]), read(f["n_smt"]))
end
ok(x) = isfinite(x) && x > 0
mask(v) = [ok(x) ? x : NaN for x in v]
# map our two redshifts onto the audit's four
izsim(z) = argmin(abs.(zsim .- z))
simmean(iz) = [ (v=filter(ok, nsim[:,iz,i]); isempty(v) ? NaN : mean(v)) for i in eachindex(Msim) ]
simsem(iz)  = [ (v=filter(ok, nsim[:,iz,i]); length(v)>1 ? std(v)/sqrt(length(v)) : NaN) for i in eachindex(Msim) ]

cols = Dict("P1"=>"#1f77b4","P2"=>"#2a7f3f","P3"=>"#e08214","P4"=>"#c2381f")
fig = plt.figure(figsize=(11.5, 8.4))
for (iz, z) in enumerate(ZS)
    js = izsim(z); sm = simmean(js); se = simsem(js)
    # --- top: the mass functions ---
    ax = fig.add_subplot(2, 2, iz)
    ax.plot(Msim, mask(smt[js,:]), color="grey", lw=1.4, ls=":", label="SMT")
    ax.errorbar(Msim, mask(sm), yerr=se, color="black", lw=1.8, ls="--", marker="s", ms=4,
                capsize=2, label="simulation (8 boxes)", zorder=10)
    for (im, tg) in enumerate(tags)
        ax.plot(M, mask(n[im,iz,:]), color=cols[tg], lw=1.9, marker="o", ms=3, label=tg)
    end
    ax.set_xscale("log"); ax.set_yscale("log")
    # SMT falls to ~1e-96 at z=5 in the high-mass tail, which would destroy the log axis;
    # bound the view to where the simulations and methods actually have data.
    dat = vcat(filter(ok, sm), [n[im,iz,i] for im in eachindex(tags) for i in eachindex(M) if ok(n[im,iz,i])])
    if !isempty(dat)
        ax.set_ylim(minimum(dat)/3, maximum(dat)*3)
        xs = [Msim[i] for i in eachindex(Msim) if ok(sm[i])]
        isempty(xs) || ax.set_xlim(minimum(xs)/1.5, maximum(xs)*1.5)
    end
    ax.set_title(@sprintf("\$z=%.2f\$", z), fontsize=11); ax.grid(true, which="major", alpha=0.25)
    ax.set_ylabel("\$n(M)\\ [h^3{\\rm Mpc}^{-3}{\\rm dln}M^{-1}]\$")
    iz == 1 && ax.legend(fontsize=8)
    # --- bottom: ratio to the simulations ---
    ax2 = fig.add_subplot(2, 2, iz+2)
    ax2.axhline(1.0, color="black", lw=1.2, ls="--")
    ax2.fill_between(Msim, mask(1 .- se./sm), mask(1 .+ se./sm), color="black", alpha=0.15, lw=0)
    for (im, tg) in enumerate(tags)
        r = [ (ok(n[im,iz,i]) && ok(sm[i])) ? n[im,iz,i]/sm[i] : NaN for i in eachindex(Msim) ]
        ax2.plot(Msim, r, color=cols[tg], lw=1.9, marker="o", ms=3, label=tg)
    end
    ax2.plot(Msim, [ok(smt[js,i]) && ok(sm[i]) ? smt[js,i]/sm[i] : NaN for i in eachindex(Msim)],
             color="grey", lw=1.4, ls=":", label="SMT")
    ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_ylim(0.15, 3.0)
    let xs = [Msim[i] for i in eachindex(Msim) if ok(sm[i])]
        isempty(xs) || ax2.set_xlim(minimum(xs)/1.5, maximum(xs)*1.5)
    end
    ax2.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$"); ax2.set_ylabel("\$n / n_{\\rm sim}\$")
    ax2.grid(true, which="major", alpha=0.25)
end
fig.suptitle("Methods P1-P4 vs simulations (N=$Nn, L=$(Int(Ll)), \$n_R\$=$nR, one realization)",
             fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "p1234_vs_sim.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))

println("\nMedian ratio to the simulation mean (bins where both are finite):")
@printf("%-9s", "z"); for tg in tags; @printf(" %-10s", tg); end; @printf(" %-10s\n", "SMT")
for (iz, z) in enumerate(ZS)
    js = izsim(z); sm = simmean(js)
    @printf("%-9.3f", z)
    for (im, tg) in enumerate(tags)
        r = [n[im,iz,i]/sm[i] for i in eachindex(Msim) if ok(n[im,iz,i]) && ok(sm[i])]
        @printf(" %-10s", isempty(r) ? "-" : @sprintf("%.3f", median(r)))
    end
    rs = [smt[js,i]/sm[i] for i in eachindex(Msim) if ok(smt[js,i]) && ok(sm[i])]
    @printf(" %-10s\n", isempty(rs) ? "-" : @sprintf("%.3f", median(rs)))
end
println("PLOT_DONE")
