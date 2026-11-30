# scripts/plot_nr_convergence_pp_odetable.jl
# Does sub-grid interpolation of Rmax remove peak-radius (ODE table)'s n_R dependence?
# Left column: mass functions at each n_R. Right: integrated abundance above fixed cuts vs n_R,
# which is binning-independent and so the honest way to compare different filter grids.
#
# Usage: julia --project=. scripts/plot_nr_convergence_pp_odetable.jl [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot

R = joinpath(@__DIR__, "..", "results", "comparison")
outdir = length(ARGS) >= 1 ? ARGS[1] : R
mkpath(outdir)

ZS, NRS, ITP, Nn, Ll = h5open(joinpath(R,"nr_convergence_pp_odetable.h5"),"r") do f
    (read(f["z"]), read(f["n_R_list"]), read(f["interp"]),
     read(HDF5.attributes(f)["N"]), read(HDF5.attributes(f)["L"]))
end
key(itp, nr, iz) = "$(itp ? "interp" : "floor")_nR$(nr)_z$(iz)"
dat = h5open(joinpath(R,"nr_convergence_pp_odetable.h5"),"r") do f
    Dict((itp,nr,iz) => (M=read(f[key(itp,nr,iz)]["M"]), n=read(f[key(itp,nr,iz)]["n"]),
                         halos=read(HDF5.attributes(f[key(itp,nr,iz)])["halos"]))
         for itp in ITP, nr in NRS, iz in 1:length(ZS))
end
ok(x) = isfinite(x) && x > 0
mask(v) = [ok(x) ? x : NaN for x in v]

# Integrated abundance above a fixed cut. Bins are weighted by the fraction of their ln M width
# that lies above the cut: without this the cut lands at a different place inside the bin for
# each n_R, and that alone injects jitter comparable to the effect being measured.
function cum(itp, nr, iz, Mc)
    d = dat[(itp,nr,iz)]; M = d.M; v = d.n
    dl = log(M[end]/M[1])/(length(M)-1)
    s = 0.0
    for i in eachindex(M)
        ok(v[i]) || continue
        lo = log(M[i]) - dl/2; hi = log(M[i]) + dl/2
        w = (hi - max(lo, log(Mc))) / dl         # fraction of this bin above the cut
        w > 0 && (s += v[i] * dl * min(w, 1.0))
    end
    s
end
CUTS = Dict(1 => [1e11, 3e11, 1e12], 2 => [1e11, 1e12, 1e13, 1e14])

cols = Dict(NRS[i] => c for (i,c) in enumerate(["#d7191c","#fdae61","#5aa3d0","#1f3f8f"]))
fig = plt.figure(figsize=(16.0, 8.6))
for (iz, z) in enumerate(ZS)
    # --- left: the mass functions themselves ---
    ax = fig.add_subplot(2, 3, (iz-1)*3 + 1)
    for itp in ITP, nr in NRS
        d = dat[(itp,nr,iz)]
        ax.plot(d.M, mask(d.n), color=cols[nr], lw = itp ? 2.0 : 1.2,
                ls = itp ? "-" : "--", alpha = itp ? 1.0 : 0.8,
                label = itp ? "\$n_R\$=$nr interp" : "\$n_R\$=$nr floored")
    end
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(@sprintf("peak-radius (ODE table) mass function, \$z=%.0f\$", z), fontsize=11)
    ax.grid(true, which="major", alpha=0.25)
    ax.set_ylabel("\$n(M)\\ [h^3{\\rm Mpc}^{-3}{\\rm dln}M^{-1}]\$")
    iz == 2 && ax.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
    iz == 1 && ax.legend(fontsize=6.5, ncol=2)

    # --- right: drift of n(>M) with n_R, normalised to the finest grid ---
    ax2 = fig.add_subplot(2, 3, (iz-1)*3 + 2)
    nrf = NRS[end]
    for (ic, Mc) in enumerate(CUTS[iz])
        for itp in ITP
            ref = cum(itp, nrf, iz, Mc)
            ys = [ref > 0 ? cum(itp, nr, iz, Mc)/ref : NaN for nr in NRS]
            ax2.plot(NRS, ys, marker = itp ? "o" : "^", ms=5,
                     ls = itp ? "-" : "--", lw = itp ? 2.0 : 1.2,
                     color = ["#1f77b4","#c2381f","#2a7f3f","#e08214"][ic],
                     alpha = itp ? 1.0 : 0.6,
                     label = @sprintf("\$M>%.0e\$ %s", Mc, itp ? "interp" : "floored"))
        end
    end
    ax2.axhline(1.0, color="black", lw=1.0, ls=":")
    ax2.set_xticks(NRS); ax2.set_xticklabels(string.(NRS)); ax2.set_ylim(0.4, 1.5)
    ax2.set_xlabel("\$n_R\$"); ax2.set_ylabel("\$n(>M)\$ / value at \$n_R=$nrf\$")
    ax2.set_title(@sprintf("Drift with \$n_R\$, \$z=%.0f\$ (flat = converged)", z), fontsize=11)
    ax2.grid(true, which="both", alpha=0.25); ax2.legend(fontsize=6.5, ncol=2)

    # --- right: the two metrics that need no binning at all ---
    ax3 = fig.add_subplot(2, 3, (iz-1)*3 + 3)
    h5open(joinpath(R,"nr_convergence_pp_odetable.h5"),"r") do f
        mf(itp,nr) = read(HDF5.attributes(f[key(itp,nr,iz)])["massfrac"])
        for (nm, g, col) in (("claimed mass", (itp,nr)->mf(itp,nr), "#c2381f"),
                             ("halo count", (itp,nr)->dat[(itp,nr,iz)].halos, "#1f77b4"))
            for itp in ITP
                v = [g(itp,nr) for nr in NRS]
                ax3.plot(NRS, v ./ v[end], marker = itp ? "o" : "^", ms=5,
                         ls = itp ? "-" : "--", lw = itp ? 2.2 : 1.3, color=col,
                         alpha = itp ? 1.0 : 0.6,
                         label = "$nm " * (itp ? "interp" : "floored"))
            end
        end
    end
    ax3.axhline(1.0, color="black", lw=1.0, ls=":")
    ax3.set_xticks(NRS); ax3.set_xticklabels(string.(NRS)); ax3.set_ylim(0.70, 1.25)
    ax3.set_xlabel("\$n_R\$"); ax3.set_ylabel("value / value at \$n_R=$(NRS[end])\$")
    ax3.set_title(@sprintf("Binning-free metrics, \$z=%.0f\$", z), fontsize=11)
    ax3.grid(true, alpha=0.25); ax3.legend(fontsize=7)
end
fig.suptitle("Does interpolating \$R_{\\max}\$ remove peak-radius (ODE table)'s \$n_R\$ dependence? " *
             "(N=$Nn, L=$(Int(Ll)), Gaussian, one realization)", fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "nr_convergence_pp_odetable.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))

# The two numbers below need no binning at all: the total claimed mass and the catalogue size.
# They are the cleanest statement of whether the method's answer depends on n_R.
println("\nBINNING-FREE METRICS -- ratio to the finest grid (n_R=$(NRS[end])):")
h5open(joinpath(R,"nr_convergence_pp_odetable.h5"),"r") do f
    mf(itp,nr,iz) = read(HDF5.attributes(f[key(itp,nr,iz)])["massfrac"])
    for (nm, g) in (("claimed mass fraction", mf),
                    ("halo count", (itp,nr,iz) -> dat[(itp,nr,iz)].halos))
        println("  ", nm, ":")
        @printf("    %-7s %-9s", "z", "mode"); for nr in NRS; @printf(" nR=%-7d", nr); end
        @printf(" %-8s\n", "spread")
        for (iz, z) in enumerate(ZS), itp in ITP
            vals = [g(itp,nr,iz) for nr in NRS]
            @printf("    %-7.1f %-9s", z, itp ? "interp" : "floored")
            for v in vals; @printf(" %-9.4f", v/vals[end]); end
            @printf(" %-8.3f\n", maximum(vals)/minimum(vals))
        end
    end
end

println("\nIntegrated abundance n(>M), ratio to the finest grid (n_R=$(NRS[end])).")
println("Flat down the column = converged in n_R.\n")
for (iz, z) in enumerate(ZS)
    @printf("z = %.1f\n", z)
    for Mc in CUTS[iz]
        @printf("  M > %-8.0e  %-9s", Mc, "")
        for nr in NRS; @printf(" nR=%-5d", nr); end; println()
        for itp in ITP
            ref = cum(itp, NRS[end], iz, Mc)
            @printf("  %-22s %-9s", "", itp ? "interp" : "floored")
            for nr in NRS
                @printf(" %-8.3f", ref > 0 ? cum(itp, nr, iz, Mc)/ref : NaN)
            end
            println()
        end
    end
    println()
end
println("Spread across n_R (max/min of the ratios above), smaller is better:")
@printf("%-7s %-11s %-11s %-11s\n", "z", "cut", "interp", "floored")
for (iz, z) in enumerate(ZS), Mc in CUTS[iz]
    sp = Dict{Bool,Float64}()
    for itp in ITP
        v = [cum(itp, nr, iz, Mc) for nr in NRS]
        v = filter(>(0), v)
        sp[itp] = isempty(v) ? NaN : maximum(v)/minimum(v)
    end
    @printf("%-7.1f %-11.0e %-11.3f %-11.3f\n", z, Mc, sp[true], sp[false])
end

println("\nClaimed mass fraction of the box vs n_R (a single number per run):")
@printf("%-7s %-9s", "z", "mode"); for nr in NRS; @printf(" nR=%-7d", nr); end; println()
h5open(joinpath(R,"nr_convergence_pp_odetable.h5"),"r") do f
    for (iz, z) in enumerate(ZS), itp in ITP
        @printf("%-7.1f %-9s", z, itp ? "interp" : "floored")
        for nr in NRS
            @printf(" %-9.4f", read(HDF5.attributes(f[key(itp,nr,iz)])["massfrac"]))
        end
        println()
    end
end
println("PLOT_DONE")
