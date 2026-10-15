# scripts/plot_resolution_1024.jl
# N=1024 vs N=512 for P1 and PR4, Gaussian ICs, z=5 and z=0, L=100 fixed.
#
# Each N on its own mass grid (R_min = 3L/N), no interpolation between them. The N=512
# "mode-matched" curve is the N=1024 field low-passed to N=512's Nyquist, so the 1024-vs-512
# difference is resolution alone; the "independent" N=512 curve is a separate draw and the gap
# between the two N=512 curves measures the sample-variance confound directly.
#
# Usage: julia --project=. scripts/plot_resolution_1024.jl [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot

R = joinpath(@__DIR__, "..", "results", "comparison")
outdir = length(ARGS) >= 1 ? ARGS[1] : R
mkpath(outdir)

ZS, mtags, cfgN, cfgT, Ll, nR = h5open(joinpath(R,"resolution_1024.h5"),"r") do f
    (read(f["z"]), read(f["method_tags"]), read(f["cfg_N"]), read(f["cfg_tag"]),
     read(HDF5.attributes(f)["L"]), read(HDF5.attributes(f)["n_R"]))
end
CFGS = collect(zip(cfgN, cfgT))
dat = h5open(joinpath(R,"resolution_1024.h5"),"r") do f
    d = Dict{Any,Any}()
    for N in unique(cfgN); d[(N,:M)] = read(f["M_N$N"]["M"]); end
    for (N,cfg) in CFGS, mt in mtags, iz in 1:length(ZS)
        d[(N,cfg,mt,iz)] = read(f["$(cfg)_N$(N)"]["n_$(mt)_z$(iz)"])
    end
    d
end
Msim, zsim, nsim = h5open(joinpath(R,"gaussian_audit.h5"),"r") do f
    (read(f["M"]), read(f["z"]), read(f["n_sim"]))
end

ok(x) = isfinite(x) && x > 0
mask(v) = [ok(x) ? x : NaN for x in v]
STY = Dict((512,"indep")   => ("#bbbbbb","--","^",1.4,"\$N{=}512\$ (indep. seed)"),
           (512,"matched") => ("#e08214","--","^",2.0,"\$N{=}512\$ (mode-matched)"),
           (1024,"hi")     => ("#1f77b4","-", "o",2.2,"\$N{=}1024\$"))

fig = plt.figure(figsize=(12.0, 8.6))
for (im, mt) in enumerate(mtags), (iz, z) in enumerate(ZS)
    p = (im-1)*2 + iz
    ax = fig.add_subplot(2, 2, p)
    js = argmin(abs.(zsim .- z))
    sm = [ (v=filter(ok, nsim[:,js,i]); isempty(v) ? NaN : mean(v)) for i in eachindex(Msim) ]
    ax.plot(Msim, mask(sm), color="black", lw=1.5, ls="--", marker="s", ms=3.5, alpha=0.75,
            label="simulation (8 boxes)")
    for (N,cfg) in CFGS
        M = dat[(N,:M)]; v = dat[(N,cfg,mt,iz)]
        col, ls, mk, lw, lab = STY[(N,cfg)]
        dl = log(M[end]/M[1])/(length(M)-1)
        err = [ ok(v[i]) ? v[i]/sqrt(max(v[i]*Ll^3*dl, 1.0)) : NaN for i in eachindex(M) ]
        ax.errorbar(M, mask(v), yerr=err, color=col, lw=lw, ls=ls, marker=mk, ms=4.0,
                    capsize=2, elinewidth=1.0, label=lab, alpha = cfg=="indep" ? 0.75 : 1.0)
    end
    mmin512 = dat[(512,:M)][1]
    ax.axvline(mmin512, color="#e08214", lw=1.2, ls=":", alpha=0.9)
    ax.text(mmin512*1.08, 0.5, "\$N{=}512\$ \$M_{\\min}\$", rotation=90, fontsize=7,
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
fig.suptitle("Resolution check: \$N\$=1024 vs \$N\$=512 at fixed \$L\$=$(Int(Ll)) h\$^{-1}\$Mpc, " *
             "Gaussian ICs (each \$N\$ on its own mass grid)", fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "resolution_1024.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))

# Integrated abundance above common cuts: grid-independent to the extent n(M) is smooth, so it
# compares two different mass grids without interpolating between them.
function cum(N,cfg,mt,iz,Mc)
    M = dat[(N,:M)]; v = dat[(N,cfg,mt,iz)]; dl = log(M[end]/M[1])/(length(M)-1)
    s = 0.0; for i in eachindex(M); (M[i] > Mc && ok(v[i])) && (s += v[i]*dl); end; s
end
println("\nIntegrated abundance n(>M): ratio of N=512 to N=1024.")
println("'matched' shares the N=1024 modes (sample variance cancels); 'indep' is a separate")
println("draw, and its departure from 'matched' is the size of that confound.")
println("N=512's own resolution limit is M_min = ", @sprintf("%.2e", dat[(512,:M)][1]), ".\n")
for (iz,z) in enumerate(ZS)
    cuts = z > 1 ? [7e11, 2e12, 5e12] : [7e11, 5e12, 5e13, 2e14]
    @printf("z = %.1f\n  %-5s %-9s %-12s %-12s %-11s %-11s\n", z,
            "meth","M>","N=1024","512 matched","match/1024","indep/1024")
    for mt in mtags, Mc in cuts
        b = cum(1024,"hi",mt,iz,Mc); a = cum(512,"matched",mt,iz,Mc); g = cum(512,"indep",mt,iz,Mc)
        @printf("  %-5s %-9.0e %-12.4e %-12.4e %-11.3f %-11.3f\n",
                mt, Mc, b, a, b>0 ? a/b : NaN, b>0 ? g/b : NaN)
    end
    println()
end
h = h5open(joinpath(R,"resolution_1024.h5"),"r") do f
    Dict((N,cfg,mt,iz) => read(HDF5.attributes(f["$(cfg)_N$(N)"])["halos_$(mt)_z$(iz)"])
         for (N,cfg) in CFGS, mt in mtags, iz in 1:length(ZS))
end
println("Halo counts (one realization):")
@printf("%-5s %-6s %-14s %-16s %-12s\n","","z","512 indep","512 matched","1024")
for mt in mtags, (iz,z) in enumerate(ZS)
    @printf("%-5s %-6.1f %-14.0f %-16.0f %-12.0f\n", mt, z,
            h[(512,"indep",mt,iz)], h[(512,"matched",mt,iz)], h[(1024,"hi",mt,iz)])
end
println("PLOT_DONE")
