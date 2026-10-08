# exploration/plot_rerun_s1.jl
# Plots for the tabulated-P(k) re-run preliminary check (exploration/compare_rerun_s1.jl).
# Writes into results/comparison/ alongside the data.
#
# Usage: julia --project=. exploration/plot_rerun_s1.jl [data.h5] [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot

src    = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "..", "results", "comparison", "rerun_s1_N512.h5")
outdir = length(ARGS) >= 2 ? ARGS[2] : joinpath(@__DIR__, "..", "results", "comparison")
mkpath(outdir)

M, zs, n_sim, n_frmf, cnt, tags, mpart = h5open(src, "r") do f
    (read(f["M"]), read(f["z"]), read(f["n_sim"]), read(f["n_frmf"]),
     read(f["counts_sim"]), read(f["case_tags"]), read(attributes(f)["particle_mass"]))
end
nz = length(zs); nreal = size(n_frmf, 2)
ig = findfirst(==("gaussian"), tags); ip = findfirst(==("p1e4"), tags)

ok(x) = isfinite(x) && x > 0
mask(v) = [ok(x) ? x : NaN for x in v]

# FRMF: form the ratio PER REALIZATION (seeds are shared between variants, so large-scale
# mode fluctuations cancel in the ratio -- see CLAUDE.md "Comparing n_NG/n_G with FRMF"),
# then average. Spread across realizations is the error on a single box, /sqrt(N) on the mean.
function frmf_ratio(iz)
    mu = fill(NaN, length(M)); sd = fill(NaN, length(M)); se = fill(NaN, length(M))
    for i in eachindex(M)
        v = [n_frmf[ip,r,iz,i]/n_frmf[ig,r,iz,i] for r in 1:nreal
             if ok(n_frmf[ig,r,iz,i]) && ok(n_frmf[ip,r,iz,i])]
        isempty(v) && continue
        mu[i] = mean(v)
        length(v) > 1 && (sd[i] = std(v); se[i] = sd[i]/sqrt(length(v)))
    end
    (mu, sd, se)
end
frmf_mean(ic, iz) = [ (v = [n_frmf[ic,r,iz,i] for r in 1:nreal if ok(n_frmf[ic,r,iz,i])];
                       isempty(v) ? NaN : mean(v)) for i in eachindex(M) ]
# Poisson error on the simulation ratio from the raw counts in each bin.
function sim_ratio(iz)
    r = fill(NaN, length(M)); e = fill(NaN, length(M))
    for i in eachindex(M)
        g, p = n_sim[ig,iz,i], n_sim[ip,iz,i]
        cg, cp = cnt[ig,iz,i], cnt[ip,iz,i]
        (ok(g) && ok(p) && cg > 0 && cp > 0) || continue
        r[i] = p/g; e[i] = r[i]*sqrt(1/cp + 1/cg)
    end
    (r, e)
end

zlab(z) = @sprintf("\$z=%.2f\$", z)
Mlim = (M[1]*0.7, M[findlast(i -> any(ok, n_sim[:,:,i]), eachindex(M))]*1.5)

# ---- Figure 1: the ratio, one panel per redshift ----------------------------------------
fig = plt.figure(figsize=(11.5, 8.2))
for iz in 1:nz
    ax = fig.add_subplot(2, 2, iz)
    ax.axhline(1.0, color="black", lw=1.0, ls=":")
    rs, es = sim_ratio(iz)
    mu, sd, se = frmf_ratio(iz)
    ax.fill_between(M, mask(mu .- sd), mask(mu .+ sd), color="#c2381f", alpha=0.18, lw=0,
                    label="FRMF P4 spread (1 box)")
    ax.errorbar(M, mask(mu), yerr=mask(se), color="#c2381f", lw=2.0, marker="o", ms=3.5,
                capsize=2, label="FRMF P4 ($nreal real., err on mean)")
    ax.errorbar(M, mask(rs), yerr=es, color="black", lw=1.8, marker="s", ms=4,
                capsize=2, ls="--", label="simulation (1 box, Poisson)")
    ax.set_xscale("log"); ax.set_xlim(Mlim)
    vals = [v for v in vcat(mu, rs) if ok(v)]
    !isempty(vals) && maximum(vals)/minimum(vals) >= 10 && ax.set_yscale("log")
    ax.set_title(zlab(zs[iz]), fontsize=11)
    ax.grid(true, which="major", alpha=0.25)
    iz > 2 && ax.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
    isodd(iz) && ax.set_ylabel("\$n_{\\rm NG}/n_{\\rm G}\$")
    iz == 1 && ax.legend(fontsize=8)
end
fig.suptitle("Baldi tanh \$f_{\\rm NL}^{\\rm max}=+10^4\$ / Gaussian - tabulated P(k) re-run, N=512, L=100",
             fontsize=12)
fig.tight_layout()
d1 = joinpath(outdir, "rerun_s1_ratio_by_z.pdf"); fig.savefig(d1, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d1))

# ---- Figure 2: the mass functions themselves --------------------------------------------
fig = plt.figure(figsize=(11.5, 8.2))
for iz in 1:nz
    ax = fig.add_subplot(2, 2, iz)
    for (ic, col, lab) in ((ig, "#1f77b4", "Gaussian"), (ip, "#c2381f", "\$+10^4\$"))
        ax.plot(M, mask(frmf_mean(ic, iz)), color=col, lw=2.0, label="FRMF $lab")
        ax.plot(M, mask(n_sim[ic,iz,:]), color=col, lw=1.6, ls="--", marker="s", ms=3.5,
                label="sim $lab")
    end
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(Mlim)
    ax.set_title(zlab(zs[iz]), fontsize=11); ax.grid(true, which="major", alpha=0.25)
    iz > 2 && ax.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
    isodd(iz) && ax.set_ylabel("\$n(M)\\ [h^3{\\rm Mpc}^{-3}{\\rm dln}M^{-1}]\$")
    iz == 1 && ax.legend(fontsize=8)
end
fig.suptitle("Mass functions: FRMF P4 (solid, $nreal real.) vs simulation (dashed, 1 box)", fontsize=12)
fig.tight_layout()
d2 = joinpath(outdir, "rerun_s1_mf_by_z.pdf"); fig.savefig(d2, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d2))

# ---- numeric summary ---------------------------------------------------------------------
open(joinpath(outdir, "rerun_s1_summary.txt"), "w") do io
    println(io, "Tabulated-P(k) re-run, preliminary check (seed 1 simulations, $nreal FRMF realizations)")
    println(io, "N=512, L=100 h-1 Mpc, Method P4, particle mass $(mpart) h-1 Msun\n")
    for iz in 1:nz
        rs, es = sim_ratio(iz); mu, sd, se = frmf_ratio(iz)
        @printf(io, "z = %.5f\n", zs[iz])
        @printf(io, "  %-12s %-10s %-10s %-10s %-10s %-8s\n",
                "M", "sim", "+-", "FRMF", "+-", "FRMF/sim")
        dev = Float64[]
        for i in eachindex(M)
            (ok(rs[i]) && ok(mu[i])) || continue
            @printf(io, "  %-12.3e %-10.3f %-10.3f %-10.3f %-10.3f %-8.3f\n",
                    M[i], rs[i], es[i], mu[i], isfinite(se[i]) ? se[i] : NaN, mu[i]/rs[i])
            push!(dev, abs(mu[i]-rs[i])/rs[i])
        end
        isempty(dev) || @printf(io, "  median |FRMF-sim|/sim = %.1f%% over %d bins\n\n",
                                100*median(dev), length(dev))
    end
end
println("  wrote rerun_s1_summary.txt")
println("PLOT_DONE")
