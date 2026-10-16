# scripts/plot_stahl_sim_mf.jl
# Simulated mass functions for the Stahl-type run: Gaussian vs f_NL step model (f_NL_0 = -600),
# N=512, L=500 h-1 Mpc, 4 boxes each, snapshots 0-3.
#
# The two variants share seeds 1-4, so the non-Gaussian response is formed PER SEED and then
# averaged. That is the shared-mode cancellation CLAUDE.md requires: large-scale fluctuations
# are common to the numerator and denominator of each pair and cancel, which a ratio of
# separately-averaged mass functions would not achieve.
#
# Usage: julia --project=. scripts/plot_stahl_sim_mf.jl [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot

R = joinpath(@__DIR__, "..", "results", "comparison")
outdir = length(ARGS) >= 1 ? ARGS[1] : R
mkpath(outdir)

rd(f) = h5open(joinpath(R,f),"r") do h
    (M=read(h["M"]), z=read(h["z"]), n=read(h["n_sim"]), c=read(h["counts_sim"]),
     seeds=read(h["seeds"]), L=read(HDF5.attributes(h)["L"]))
end
G = rd("sim_mf_stahl_gaussian.h5")
F = rd("sim_mf_stahl_fnl.h5")
@assert maximum(abs.(G.M .- F.M)) < 1e-6*maximum(G.M) "mass grids differ"
@assert G.seeds == F.seeds "seed sets differ: pairing would be meaningless"
M, ZS, seeds = G.M, G.z, G.seeds
nz = length(ZS)

ok(x) = isfinite(x) && x > 0
mask(v) = [ok(x) ? x : NaN for x in v]
bm(d, iz) = [ (v=filter(ok, d.n[:,iz,i]); isempty(v) ? NaN : mean(v)) for i in eachindex(M) ]
bs(d, iz) = [ (v=filter(ok, d.n[:,iz,i]); length(v)>1 ? std(v)/sqrt(length(v)) : NaN)
              for i in eachindex(M) ]
tot(d, iz) = [ sum(d.c[:,iz,i]) for i in eachindex(M) ]

# Per-seed ratio, then mean over seeds: shared modes cancel inside each pair.
function paired_ratio(iz)
    r = fill(NaN, length(M)); e = fill(NaN, length(M))
    for i in eachindex(M)
        v = [ (ok(G.n[b,iz,i]) && ok(F.n[b,iz,i])) ? F.n[b,iz,i]/G.n[b,iz,i] : NaN
              for b in eachindex(seeds) ]
        w = filter(isfinite, v)
        isempty(w) && continue
        r[i] = mean(w); length(w) > 1 && (e[i] = std(w)/sqrt(length(w)))
    end
    (r, e)
end

usable = [iz for iz in 1:nz if any(ok, bm(G,iz)) && any(ok, bm(F,iz))]
fig = plt.figure(figsize=(5.0*length(usable), 8.4))
for (p, iz) in enumerate(usable)
    gm, ge = bm(G,iz), bs(G,iz); fm, fe = bm(F,iz), bs(F,iz)
    ax = fig.add_subplot(2, length(usable), p)
    ax.errorbar(M, mask(gm), yerr=ge, color="black", lw=1.8, marker="s", ms=4, capsize=2,
                label="Gaussian (4 boxes)")
    ax.errorbar(M, mask(fm), yerr=fe, color="#c2381f", lw=1.8, marker="o", ms=4, capsize=2,
                label="\$f_{\\rm NL,0}=-600\$ (4 boxes)")
    ax.set_xscale("log"); ax.set_yscale("log")
    dat = vcat(filter(ok,gm), filter(ok,fm))
    isempty(dat) || ax.set_ylim(minimum(dat)/3, maximum(dat)*3)
    xs = [M[i] for i in eachindex(M) if ok(gm[i]) || ok(fm[i])]
    isempty(xs) || ax.set_xlim(minimum(xs)/1.6, maximum(xs)*1.6)
    ax.set_title(@sprintf("\$z=%.2f\$", ZS[iz]), fontsize=11)
    ax.grid(true, which="major", alpha=0.25)
    p == 1 && ax.set_ylabel("\$n(M)\\ [h^3{\\rm Mpc}^{-3}{\\rm dln}M^{-1}]\$")
    p == 1 && ax.legend(fontsize=8)

    ax2 = fig.add_subplot(2, length(usable), p + length(usable))
    r, e = paired_ratio(iz)
    ax2.axhline(1.0, color="black", lw=1.0, ls=":")
    ax2.errorbar(M, mask(r), yerr=e, color="#1f77b4", lw=2.0, marker="o", ms=4, capsize=2)
    ax2.set_xscale("log"); ax2.set_ylim(0.0, 1.35)
    isempty(xs) || ax2.set_xlim(minimum(xs)/1.6, maximum(xs)*1.6)
    ax2.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
    p == 1 && ax2.set_ylabel("\$n_{\\rm NG}/n_{\\rm G}\$ (per-seed)")
    ax2.grid(true, which="major", alpha=0.25)
end
fig.suptitle("Stahl-type simulations: Gaussian vs \$f_{\\rm NL}\$ step model " *
             "(N=512, \$L\$=$(Int(G.L)) \$h^{-1}\$Mpc, 4 boxes each)", fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "stahl_sim_mf.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))

println("\nSimulated mass functions, N=512, L=$(Int(G.L)) h-1 Mpc, 4 boxes per variant.")
println("Snapshot redshifts: ", join([@sprintf("%.4f", z) for z in ZS], ", "))
println("\nOccupied mass bins and total halos in-grid (summed over the 4 boxes):")
@printf("%-9s %-10s %-12s %-10s %-12s\n", "z", "G bins", "G halos", "NG bins", "NG halos")
for iz in 1:nz
    @printf("%-9.4f %-10d %-12d %-10d %-12d\n", ZS[iz],
            count(>(0), tot(G,iz)), sum(tot(G,iz)), count(>(0), tot(F,iz)), sum(tot(F,iz)))
end

println("\nNon-Gaussian response n(NG)/n(G), paired per seed then averaged:")
@printf("%-9s %-13s %-9s %-26s\n", "z", "median", "range", "well-sampled bins (>=100 halos both)")
for iz in usable
    r, _ = paired_ratio(iz)
    tg, tf = tot(G,iz), tot(F,iz)
    good = [i for i in eachindex(M) if isfinite(r[i]) && tg[i] >= 100 && tf[i] >= 100]
    isempty(good) && (@printf("%-9.4f %-13s %-9s %-26d\n", ZS[iz], "-", "-", 0); continue)
    v = r[good]
    @printf("%-9.4f %-13.4f %-9s %-26d\n", ZS[iz], median(v),
            @sprintf("%.2f-%.2f", minimum(v), maximum(v)), length(good))
end
println("PLOT_DONE")
