# scripts/plot_fc_bestfit.jl
# Paper-style best-fit f_c against redshift, as a TWO-panel figure:
#   left  = mass-function amplitude objective  (scripts/fit_fc.jl,       fit_fc.h5)
#   right = ratio n_NG/n_G objective            (scripts/fit_fc_ratio.jl, fit_fc_ratio.h5)
# No panel titles: the caption carries which panel is which.
#
# Styling (shared by both panels): pp x odetable is drawn with filled markers and shoreline x
# odetable with the SAME marker symbols but hollow, so the two methods share a symbol/colour
# language while remaining distinguishable in black-and-white. Baldi = circles, Stahl = squares;
# colour encodes the variant. The grey dash-dot line is the SMT calibration sqrt(0.707) = 0.84.
#
# Usage: julia --project=. scripts/plot_fc_bestfit.jl [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot

F = joinpath(@__DIR__, "..", "results", "comparison", "fc_scan")
outdir = length(ARGS) >= 1 ? ARGS[1] : F
mkpath(outdir)

function load_rows(file)
    rows = Any[]
    h5open(joinpath(F, file), "r") do h
        for k in keys(h)
            g = h[k]; p = split(k, "_")
            push!(rows, (set=p[1], ic=p[2], m=String(read(HDF5.attributes(g)["method"])),
                         iz=parse(Int,p[3]),
                         fb=read(HDF5.attributes(g)["f_best"]),
                         z=read(HDF5.attributes(g)["z"])))
        end
    end
    rows
end

rows_mf    = load_rows("fit_fc.h5")
rows_ratio = load_rows("fit_fc_ratio.h5")

COL = Dict("gaussian"=>"#1f77b4", "p1e4"=>"#c2381f", "m1e4"=>"#2a7f3f", "m600"=>"#e08214")
MK  = Dict("baldi"=>"o", "stahl"=>"s")

fig = plt.figure(figsize=(9.8, 4.1))

function draw_panel(ax, rows)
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
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(0.4, 1.2)
    ax.set_xlabel("\$z\$")
    ax.grid(true, alpha=0.25)
end

ax1 = fig.add_subplot(1, 2, 1)
draw_panel(ax1, rows_mf)
ax1.set_ylabel("best-fit \$f_c\$")

ax2 = fig.add_subplot(1, 2, 2)
draw_panel(ax2, rows_ratio)
plt.setp(ax2.get_yticklabels(), visible=false)

# legend: variants by colour, methods by fill (filled = pp, hollow = shoreline)
hs  = [plt.Line2D([0],[0], color=c, lw=2) for c in ("#1f77b4","#c2381f","#2a7f3f","#e08214")]
hs2 = [plt.Line2D([0],[0], color="black", marker="o", ms=7, lw=0),
       plt.Line2D([0],[0], color="black", marker="o", ms=7, lw=0, markerfacecolor="none")]
ax2.legend(vcat(hs, hs2), ["gaussian","+1e4","-1e4","-600","pp","shoreline"],
           fontsize=7, ncol=2, loc="lower right", frameon=false)

fig.tight_layout()
d = joinpath(outdir, "fc_bestfit.pdf")
fig.savefig(d, bbox_inches="tight")
fig.savefig(joinpath(outdir, "fc_bestfit.png"), bbox_inches="tight", dpi=110)
plt.close(fig)
println("wrote ", basename(d))
println("PLOT_DONE")
