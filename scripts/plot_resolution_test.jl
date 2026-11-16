# scripts/plot_resolution_test.jl
# PR4 at N=256 vs N=512, same box and seed, Gaussian ICs, z=5 and z=0.
# Each resolution is drawn on its OWN mass grid -- no interpolation, no re-binning. The vertical
# line marks N=256's smallest mass (its first filter radius, R_min = 3L/N); below it N=256 simply
# has no grid, and just above it the first few bins are where a resolution bias would show.
#
# Usage: julia --project=. scripts/plot_resolution_test.jl [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot

R = joinpath(@__DIR__, "..", "results", "comparison")
outdir = length(ARGS) >= 1 ? ARGS[1] : R
mkpath(outdir)

ZS, mtags, cfgN, cfgT, Ll = h5open(joinpath(R,"resolution_test.h5"),"r") do f
    (read(f["z"]), read(f["method_tags"]), read(f["cfg_N"]), read(f["cfg_tag"]),
     read(HDF5.attributes(f)["L"]))
end
CFGS = collect(zip(cfgN, cfgT))
dat = h5open(joinpath(R,"resolution_test.h5"),"r") do f
    d = Dict{Any,Any}()
    for N in unique(cfgN); d[(N,:M)] = read(f["M_N$N"]["M"]); end
    for (N,cfg) in CFGS, mt in mtags, iz in 1:length(ZS)
        d[(N,cfg,mt,iz)] = read(f["$(cfg)_N$(N)"]["n_$(mt)_z$(iz)"])
    end
    d
end
# simulation, for context only (seed 1 — the same seed PR4 uses; tabulated P(k), binned on the N=512 grid)
Msim, zsim, nsim = h5open(joinpath(R,"total","sim_baldi_tab_gaussian.h5"),"r") do f
    (read(f["M"]), read(f["z"]), read(f["n_sim"])[1, :, :])
end

ok(x) = isfinite(x) && x > 0
mask(v) = [ok(x) ? x : NaN for x in v]
# matched is the controlled comparison; seeded is the same-seed independent draw, kept faint
STY = Dict(("256","seeded")  => ("#bbbbbb", "--", "^", 1.4, "\$N{=}256\$ (indep. seed)"),
           ("256","matched") => ("#e08214", "--", "^", 2.0, "\$N{=}256\$ (mode-matched)"),
           ("512","ref")     => ("#1f77b4", "-",  "o", 2.0, "\$N{=}512\$"))

fig = plt.figure(figsize=(12.0, 8.6))
for (im, mt) in enumerate(mtags), (iz, z) in enumerate(ZS)
    p = (im-1)*2 + iz
    ax = fig.add_subplot(2, 2, p)
    js = argmin(abs.(zsim .- z))
    sm = [ ok(nsim[js,i]) ? nsim[js,i] : NaN for i in eachindex(Msim) ]
    ax.plot(Msim, mask(sm), color="black", lw=1.5, ls="--", marker="s", ms=3.5,
            alpha=0.75, label="simulation (seed 1)")
    for (N,cfg) in CFGS
        M = dat[(N,:M)]
        v = dat[(N,cfg,mt,iz)]
        col, ls, mk, lw, lab = STY[(string(N),cfg)]
        # Poisson error bars from the implied counts (counts = n * V * dlnM). At z=5 the N=256
        # box holds only ~100-200 halos in total, so without these the eye reads shot noise as
        # a resolution trend.
        dl = log(M[end]/M[1])/(length(M)-1)
        err = [ ok(v[i]) ? v[i]/sqrt(max(v[i]*Ll^3*dl, 1.0)) : NaN for i in eachindex(M) ]
        ax.errorbar(M, mask(v), yerr=err, color=col, lw=lw, marker=mk, ms=4.0, ls=ls,
                    capsize=2, elinewidth=1.0, label=lab,
                    alpha = cfg == "seeded" ? 0.75 : 1.0)
    end
    mmin256 = dat[(256,:M)][1]
    ax.axvline(mmin256, color="#e08214", lw=1.2, ls=":", alpha=0.9)
    ax.text(mmin256*1.08, 0.5, "\$N{=}256\$ \$M_{\\min}\$", rotation=90, fontsize=7,
            color="#e08214", transform=ax.get_xaxis_transform(), va="center")
    ax.set_xscale("log"); ax.set_yscale("log")
    allv = vcat(filter(ok, sm), [x for (N,cfg) in CFGS for x in filter(ok, dat[(N,cfg,mt,iz)])])
    if !isempty(allv)
        ax.set_ylim(minimum(allv)/3, maximum(allv)*3)
        xs = vcat([dat[(N,:M)][i] for (N,cfg) in CFGS for i in eachindex(dat[(N,:M)])
                   if ok(dat[(N,cfg,mt,iz)][i])],
                  [Msim[i] for i in eachindex(Msim) if ok(sm[i])])
        isempty(xs) || ax.set_xlim(minimum(xs)/1.6, maximum(xs)*1.6)
    end
    ax.set_title(@sprintf("%s, \$z=%.0f\$", mt, z), fontsize=11)
    ax.grid(true, which="major", alpha=0.25)
    iz == 1 && ax.set_ylabel("\$n(M)\\ [h^3{\\rm Mpc}^{-3}{\\rm dln}M^{-1}]\$")
    im == 2 && ax.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
    p == 1 && ax.legend(fontsize=8)
end
fig.suptitle("Resolution check: \$N\$=256 vs \$N\$=512 at fixed \$L\$=$(Int(Ll)) h\$^{-1}\$Mpc, " *
             "Gaussian ICs (each \$N\$ on its own mass grid; mode-matched shares the \$N{=}512\$ modes)",
             fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "resolution_test.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))

println("\nMass grids (R_min = 3L/N sets the lowest mass):")
for N in unique(cfgN)
    @printf("  N=%-4d  M_min=%.3e  M_max=%.3e  h-1 Msun\n", N, dat[(N,:M)][1], dat[(N,:M)][end])
end
h = h5open(joinpath(R,"resolution_test.h5"),"r") do f
    Dict((N,cfg,mt,iz) => read(HDF5.attributes(f["$(cfg)_N$(N)"])["halos_$(mt)_z$(iz)"])
         for (N,cfg) in CFGS, mt in mtags, iz in 1:length(ZS))
end
println("\nHalo counts (one realization):")
@printf("%-5s %-7s %-16s %-16s %-12s\n","","z","256 indep. seed","256 mode-matched","512")
for mt in mtags, (iz,z) in enumerate(ZS)
    @printf("%-5s %-7.1f %-16.0f %-16.0f %-12.0f\n", mt, z,
            h[(256,"seeded",mt,iz)], h[(256,"matched",mt,iz)], h[(512,"ref",mt,iz)])
end
println("PLOT_DONE")
