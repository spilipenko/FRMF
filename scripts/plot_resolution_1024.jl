# scripts/plot_resolution_1024.jl
# Resolution check: peak-radius mass functions at N=1024 vs N=512, Gaussian ICs,
# L=100 h^-1 Mpc, z=5 and z=0, for two peak-radius barriers: constant and ODE table.
#
# Each N keeps its OWN mass grid (R_min = 3L/N sets the lowest mass; the N=1024 grid
# extends 8x lower than the N=512 one). The comparison uses the "matched" N=512 run,
# which shares the N=1024 modes so sample variance cancels. n_1024 is interpolated
# (log-log linear) onto the N=512 mass grid, and the ratio
#     ratio = n_512_matched / n_1024_interp
# is plotted against M / M_min (M_min = first N=512 grid mass ~ 7.42e10 h^-1 M_sun).
#
# The vertical line marks M/M_min = 3.0, the MCUT=3.0 resolution floor: below it the
# N=512 field is under-resolved and the ratio drops below unity.
#
# Usage: julia --project=. scripts/plot_resolution_1024.jl

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot

const R  = joinpath(@__DIR__, "..", "results", "comparison")
const H5 = joinpath(R, "resolution_1024.h5")

# ---- read the data -----------------------------------------------------------
zs, mtags = h5open(H5, "r") do f
    (read(f["z"]), read(f["method_tags"]))
end
Mhi = h5open(H5, "r") do f; read(f["M_N1024"]["M"]); end
Mlo = h5open(H5, "r") do f; read(f["M_N512"]["M"]);  end
nhi = h5open(H5, "r") do f
    Dict(mt => Dict(iz => read(f["hi_N1024"]["n_$(mt)_z$(iz)"]) for iz in 1:2) for mt in mtags)
end
nlo = h5open(H5, "r") do f
    Dict(mt => Dict(iz => read(f["matched_N512"]["n_$(mt)_z$(iz)"]) for iz in 1:2) for mt in mtags)
end

ok(x) = isfinite(x) && x > 0

# log-log linear interpolation of n_1024 (on Mhi) onto a query mass xq
function interp_loglog(xs, ys, xq)
    i = searchsortedlast(xs, xq)
    (i < 1 || i >= length(xs)) && return NaN
    y1, y2 = ys[i], ys[i + 1]
    (ok(y1) && ok(y2)) || return NaN
    lx, lx1, lx2 = log(xq), log(xs[i]), log(xs[i + 1])
    exp(log(y1) + (log(y2) - log(y1)) * (lx - lx1) / (lx2 - lx1))
end

Mmin = Mlo[1]
ratio(mt, iz) = [ (ok(nlo[mt][iz][i]) && ok(nhi[mt][iz][i])) ?
                  nlo[mt][iz][i] / interp_loglog(Mhi, nhi[mt][iz], Mlo[i]) : NaN
                  for i in eachindex(Mlo) ]
x = Mlo ./ Mmin

# ---- figure ------------------------------------------------------------------
STY = Dict("pp_constant" => ("#1f77b4", "pp constant"),
           "pp_odetable" => ("#8c564b", "pp ODE table"))

fig = plt.figure(figsize=(8.0, 7.0))
for (im, mt) in enumerate(mtags), (iz, z) in enumerate(zs)
    ax = fig.add_subplot(2, 2, (im - 1) * 2 + iz)
    col, _ = STY[mt]
    r = ratio(mt, iz)
    ax.plot(x, r, color=col, lw=1.3, ls="-", marker="o", ms=4.0, zorder=2)
    ax.axhline(1.0, color="gray", lw=0.8, ls=":")
    ax.axvline(3.0, color="black", lw=0.9, ls="--", alpha=0.75)
    ax.set_xscale("log")
    ax.set_xlim(0.7, 1e4)
    ax.set_ylim(0.0, 1.6)
    ax.set_title(@sprintf("%s,  z = %.0f", mt, z), fontsize=11)
    ax.grid(true, which="major", alpha=0.25)
    ax.tick_params(axis="both", labelsize=8)
    iz == 1 && ax.set_ylabel("\$n_{512}^{\\rm matched}\\,/\\,n_{1024}\$", fontsize=10)
    im == 2 && ax.set_xlabel("\$M\\,/\\,M_{\\rm min}\$", fontsize=10)
end

fig.tight_layout()
pdf = joinpath(R, "resolution_1024.pdf")
png = joinpath(R, "resolution_1024.png")
fig.savefig(pdf, bbox_inches="tight")
fig.savefig(png, bbox_inches="tight", dpi=110)
plt.close(fig)
println("  wrote ", basename(pdf))
println("  wrote ", basename(png))

# ---- key values (report) -----------------------------------------------------
println("\nRatio n_512_matched / n_1024 at selected M/M_min:")
@printf("%-5s %-4s %-10s %-10s\n", "", "", "M/Mmin=1.0", "M/Mmin=3.2")
for mt in mtags, iz in 1:2
    r = ratio(mt, iz)
    r1 = r[1]                                          # M/Mmin = 1.0 exactly (first grid point)
    r3 = r[argmin(abs.(x .- 3.2))]                     # nearest grid point to 3.2
    @printf("%-5s %-4.0f %-10.3f %-10.3f\n", mt, iz == 1 ? 5 : 0, r1, r3)
end
println("PLOT_DONE")
