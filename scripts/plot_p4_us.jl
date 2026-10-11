# scripts/plot_p4_us.jl
# 2D distributions of Method P4's shape coordinates (u,s) -- scatter plus contours -- with the
# T(u,s) boost overlaid, for Gaussian and Baldi p1e4 ICs at z=5 and z=0.
#
# Usage: julia --project=. scripts/plot_p4_us.jl [p4_us.h5] [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF
const EC = FRMF.EllipsoidalCollapse

src    = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__,"..","results","comparison","p4_us.h5")
outdir = length(ARGS) >= 2 ? ARGS[2] : joinpath(@__DIR__,"..","results","comparison")
mkpath(outdir)

CASES = [("gaussian_z5","Gaussian, \$z=5\$"), ("gaussian_z0","Gaussian, \$z=0\$"),
         ("p1e4_z5","Baldi \$+10^4\$, \$z=5\$"), ("p1e4_z0","Baldi \$+10^4\$, \$z=0\$")]
dat = h5open(src,"r") do f
    Dict(k => (read(f[k]["u"]), read(f[k]["s"]), read(f[k]["M"])) for (k,_) in CASES)
end

# common axes so the four panels are directly comparable
umax = maximum(maximum(dat[k][1]) for (k,_) in CASES)*1.05
smax = maximum(maximum(dat[k][2]) for (k,_) in CASES)*1.05

# T(u,s) background
ug = range(0, umax, length=120); sg = range(0, smax, length=120)
Tg = [EC.t_e2_fit(u, s) for s in sg, u in ug]

fig = plt.figure(figsize=(11.5, 9.0))
for (i,(key,lab)) in enumerate(CASES)
    u, s, M = dat[key]
    ax = fig.add_subplot(2, 2, i)
    cs = ax.contourf(ug, sg, Tg, levels=[1.0,1.1,1.25,1.5,2.0,2.5,3.0,4.0,6.0],
                     cmap="Greys", alpha=0.45)
    cl = ax.contour(ug, sg, Tg, levels=[1.1,1.25,1.5,2.0,3.0], colors="k", linewidths=0.7)
    ax.clabel(cl, inline=true, fontsize=7, fmt="%.2f")
    # subsample the scatter so the panel stays readable
    n = length(u); step = max(1, n ÷ 6000)
    ax.scatter(u[1:step:end], s[1:step:end], s=2.5, alpha=0.30, color="#c2381f", lw=0,
               label="halos (every $(step))")
    ax.scatter([mean(u)], [mean(s)], s=90, marker="*", color="yellow",
               edgecolor="black", lw=0.8, zorder=10,
               label=@sprintf("mean: T=%.2f", EC.t_e2_fit(mean(u), mean(s))))
    ax.set_xlim(0, umax); ax.set_ylim(0, smax)
    ax.set_title(lab, fontsize=11)
    i > 2 && ax.set_xlabel("\$u = D(z)(\\lambda_2-\\lambda_1)/\\Delta_c\$")
    isodd(i) && ax.set_ylabel("\$s = D(z)(2\\lambda_3-\\lambda_2-\\lambda_1)/\\Delta_c\$")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(true, alpha=0.2)
end
fig.suptitle("Method P4 shape coordinates; greyscale and contours are the barrier boost \$T(u,s)\$",
             fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "p4_us_scatter.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))

# marginal distributions, all four cases overlaid
fig = plt.figure(figsize=(11.0, 4.2))
cols = ["#1f77b4","#c2381f","#2a7f3f","#e08214"]
for (j,(var,nm,xmax)) in enumerate(((1,"u",umax),(2,"s",smax),(0,"T",0.0)))
    ax = fig.add_subplot(1, 3, j)
    for (i,(key,lab)) in enumerate(CASES)
        u, s, _ = dat[key]
        v = var == 1 ? u : (var == 2 ? s : [EC.t_e2_fit(u[q], s[q]) for q in eachindex(u)])
        ax.hist(v, bins=60, histtype="step", lw=1.8, color=cols[i], density=true, label=lab)
    end
    ax.set_xlabel(var == 0 ? "\$T(u,s)\$" : "\$$nm\$")
    j == 1 && ax.set_ylabel("probability density")
    ax.grid(true, alpha=0.2); j == 1 && ax.legend(fontsize=7)
end
fig.suptitle("Marginals of \$u\$, \$s\$ and the resulting barrier boost \$T(u,s)\$", fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "p4_us_marginals.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))

println("\nBarrier boost T(u,s) actually applied, per halo:")
@printf("%-16s %-9s %-11s %-11s %-11s\n","case","halos","<T>","median T","90th pct")
for (key,_) in CASES
    u, s, _ = dat[key]
    T = [EC.t_e2_fit(u[q], s[q]) for q in eachindex(u)]
    @printf("%-16s %-9d %-11.4f %-11.4f %-11.4f\n", key, length(T), mean(T), median(T),
            sort(T)[max(1, round(Int, 0.9*length(T)))])
end
println("PLOT_DONE")
