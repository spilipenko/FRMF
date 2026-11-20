# scripts/plot_fit_fc.jl
# chi2(f_c) curves for pp x odetable and shoreline x odetable, per simulation subset, from
# scripts/fit_fc.jl. Left: chi2/dof vs f_c, one curve per (set, variant, z). Right: best-fit f_c
# against redshift, which is where the two methods part company -- pp x odetable's requirement is
# nearly z-independent and close to 1, shoreline x odetable's runs in opposite directions with z
# and so cannot be met by any single value.
#
# Usage: julia --project=. scripts/plot_fit_fc.jl [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot

F = joinpath(@__DIR__, "..", "results", "comparison", "fc_scan")
outdir = length(ARGS) >= 1 ? ARGS[1] : F
mkpath(outdir)

rows = Any[]
h5open(joinpath(F, "fit_fc.h5"), "r") do h
    for k in keys(h)
        g = h[k]; p = split(k, "_")
        push!(rows, (set=p[1], ic=p[2], m=String(read(HDF5.attributes(g)["method"])),
                     iz=parse(Int,p[3]),
                     fg=read(g["f_grid"]), c2=read(g["chi2"]),
                     fb=read(HDF5.attributes(g)["f_best"]),
                     dof=read(HDF5.attributes(g)["dof"]),
                     z=read(HDF5.attributes(g)["z"])))
    end
end
COL = Dict("gaussian"=>"#1f77b4", "p1e4"=>"#c2381f", "m1e4"=>"#2a7f3f", "m600"=>"#e08214")
MK  = Dict("baldi"=>"o", "stahl"=>"s")

fig = plt.figure(figsize=(13.5, 5.6))
for (j, m) in enumerate(("pp_odetable", "shoreline_odetable"))
    ax = fig.add_subplot(1, 3, j)
    for r in rows
        r.m == m || continue
        ax.plot(r.fg, r.c2 ./ max(r.dof,1), lw=1.4, color=COL[r.ic], alpha=0.85,
                ls = r.set == "baldi" ? "-" : "--")
        ax.plot([r.fb], [minimum(r.c2)/max(r.dof,1)], marker=MK[r.set], ms=6,
                color=COL[r.ic], mec="black", mew=0.6)
    end
    ax.axvline(1.0, color="black", lw=1.0, ls=":")
    ax.axvline(0.8408, color="grey", lw=1.2, ls="-.")
    ax.text(0.8408, 0.97, " SMT \$\\sqrt{a}\$", transform=ax.get_xaxis_transform(),
            fontsize=7, color="grey", rotation=90, va="top")
    ax.set_yscale("log"); ax.set_xlim(0.60, 1.25)
    ax.set_xlabel("\$f_c\$"); j == 1 && ax.set_ylabel("\$\\chi^2/\\mathrm{dof}\$")
    ax.set_title(replace(m, "_"=>" x "), fontsize=12); ax.grid(true, alpha=0.25)
end
ax = fig.add_subplot(1, 3, 3)
for m in ("pp_odetable","shoreline_odetable")
    for r in rows
        r.m == m || continue
        ax.plot([r.z], [r.fb], marker = m=="pp_odetable" ? MK[r.set] : "x", ms = m=="pp_odetable" ? 7 : 8,
                color=COL[r.ic], mec = m=="pp_odetable" ? "black" : COL[r.ic], mew=0.6,
                ls="none", alpha = m=="pp_odetable" ? 1.0 : 0.8)
    end
end
ax.axhline(1.0, color="black", lw=1.0, ls=":")
ax.axhline(0.8408, color="grey", lw=1.2, ls="-.")
ax.set_xlabel("\$z\$"); ax.set_ylabel("best-fit \$f_c\$")
ax.set_title("filled = pp,  x = shoreline", fontsize=11)
ax.set_ylim(0.55, 1.25); ax.grid(true, alpha=0.25)
hs = [plt.Line2D([0],[0], color=c, lw=2) for c in ("#1f77b4","#c2381f","#2a7f3f","#e08214")]
ax.legend(hs, ["gaussian","+1e4","-1e4","-600"], fontsize=7, loc="lower right")
fig.suptitle("Best barrier height factor \$f_c\$ from the mass-function amplitude " *
             "(solid/filled = Baldi, dashed/square = Stahl)", fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "fit_fc.pdf"); fig.savefig(d, bbox_inches="tight")
fig.savefig(joinpath(outdir, "fit_fc.png"), bbox_inches="tight", dpi=110); plt.close(fig)
println("  wrote ", basename(d))

for m in ("pp_odetable","shoreline_odetable")
    sub = [r.fb for r in rows if r.m == m]
    hiz = [r.fb for r in rows if r.m == m && r.z > 1.0]
    loz = [r.fb for r in rows if r.m == m && r.z <= 1.0]
    @printf("%-18s  all: median %.3f (%.3f-%.3f)   z>1: %.3f   z<=1: %.3f\n",
            m, median(sub), minimum(sub), maximum(sub),
            isempty(hiz) ? NaN : median(hiz), isempty(loz) ? NaN : median(loz))
end
println("PLOT_DONE")
