# scripts/plot_fc_bestfit.jl
# Standalone paper-style panel: best-fit f_c against redshift for the two ODE-table methods
# (the third panel of the full fit_fc.pdf). pp x odetable is drawn with filled markers and
# shoreline x odetable with the SAME marker symbols but hollow, so the two methods share a
# symbol/colour language while remaining distinguishable in black-and-white.
#
# Usage: julia --project=. scripts/plot_fc_bestfit.jl [outdir]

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
                     fb=read(HDF5.attributes(g)["f_best"]),
                     z=read(HDF5.attributes(g)["z"])))
    end
end
COL = Dict("gaussian"=>"#1f77b4", "p1e4"=>"#c2381f", "m1e4"=>"#2a7f3f", "m600"=>"#e08214")
MK  = Dict("baldi"=>"o", "stahl"=>"s")

fig = plt.figure(figsize=(6.0, 4.4))
ax = fig.add_subplot(1, 1, 1)
for m in ("pp_odetable", "shoreline_odetable")
    for r in rows
        r.m == m || continue
        if m == "pp_odetable"
            ax.plot([r.z], [r.fb], marker=MK[r.set], ms=7, color=COL[r.ic],
                    mec="black", mew=0.6, ls="none")
        else
            ax.plot([r.z], [r.fb], marker=MK[r.set], ms=7, color=COL[r.ic],
                    markerfacecolor="none", mew=0.6, ls="none")
        end
    end
end
ax.axhline(1.0, color="black", lw=1.0, ls=":")
ax.axhline(0.8408, color="grey", lw=1.2, ls="-.")
ax.set_xlabel("\$z\$")
ax.set_ylabel("best-fit \$f_c\$")
ax.set_ylim(0.4, 1.2)
ax.grid(true, alpha=0.25)

# legend: variants by colour, methods by fill (filled = pp, hollow = shoreline)
hs = [plt.Line2D([0],[0], color=c, lw=2) for c in ("#1f77b4","#c2381f","#2a7f3f","#e08214")]
hs2 = [plt.Line2D([0],[0], color="black", marker="o", ms=7, lw=0),
       plt.Line2D([0],[0], color="black", marker="o", ms=7, lw=0, markerfacecolor="none")]
ax.legend(vcat(hs, hs2), ["gaussian","+1e4","-1e4","-600","pp","shoreline"],
          fontsize=7, ncol=2, loc="lower right", frameon=false)

fig.tight_layout()
d = joinpath(outdir, "fc_bestfit.pdf")
fig.savefig(d, bbox_inches="tight")
fig.savefig(joinpath(outdir, "fc_bestfit.png"), bbox_inches="tight", dpi=110)
plt.close(fig)
println("wrote ", basename(d))
println("PLOT_DONE")
