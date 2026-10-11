# scripts/plot_p1_anatomy.jl
# Figures for scripts/p1_exclusion_anatomy.jl. Writes into results/comparison/.
#   p1_nR_vs_sim.pdf   n(M) at three n_R values against the simulated mass functions
#   p1_MoverMG.pdf     M/M_G per peak -- how much of its own filter sphere each peak keeps
#
# Usage: julia --project=. scripts/plot_p1_anatomy.jl [anatomy.h5] [audit.h5] [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

anat  = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__,"..","results","comparison","p1_anatomy.h5")
audit = length(ARGS) >= 2 ? ARGS[2] : joinpath(@__DIR__,"..","results","comparison","gaussian_audit.h5")
outdir= length(ARGS) >= 3 ? ARGS[3] : joinpath(@__DIR__,"..","results","comparison")
mkpath(outdir)

ZS, NRS, N, L, fmin = h5open(anat,"r") do f
    (read(f["z"]), read(f["nR_values"]), read(attributes(f)["N"]),
     read(attributes(f)["L"]), read(attributes(f)["f_min"]))
end
Msim, zsim, nsim, csim = h5open(audit,"r") do f
    (read(f["M"]), read(f["z"]), read(f["n_sim"]), read(f["counts_sim"]))
end
cosmo = with_pk_table(planck2015(), load_pk_table(joinpath(@__DIR__,"..","results","Planck_z99.dat")))
A = normalize_amplitude(cosmo); rho = rho_bar_m(cosmo)
ok(x) = isfinite(x) && x > 0
mask(v) = [ok(x) ? x : NaN for x in v]

# Rebin every catalogue onto the SIMULATION's mass grid, so n_R variants and the simulations
# are directly comparable. The catalogue is the primitive here; compute_pp's own per-n_R grid
# is just one choice of binning.
function rebin(M, Mg, V)
    nM = length(Mg); dlnM = log(Mg[end]/Mg[1])/(nM-1)
    edges = vcat(Mg ./ exp(dlnM/2), Mg[end]*exp(dlnM/2))
    c = zeros(Int, nM)
    for m in M; i = searchsortedlast(edges, m); 1 <= i <= nM && (c[i] += 1); end
    n = c ./ (V*dlnM); n[c .== 0] .= NaN; (n, c)
end
cat(iz, nr) = h5open(anat,"r") do f
    g = f["z$(iz)_nR$(nr)"]; (read(g["M"]), read(g["MG"]))
end
simmean(iz) = [ (v = filter(ok, nsim[:,iz,i]); isempty(v) ? NaN : mean(v)) for i in eachindex(Msim) ]
simsem(iz)  = [ (v = filter(ok, nsim[:,iz,i]); length(v)>1 ? std(v)/sqrt(length(v)) : NaN) for i in eachindex(Msim) ]

cols = ["#1f77b4", "#c2381f", "#2a7f3f"]
zlab(z) = @sprintf("\$z=%.2f\$", z)

# ---- Figure 1: n(M) vs n_R, against the simulations ------------------------------------
fig = plt.figure(figsize=(11.5, 8.2))
for (iz, z) in enumerate(ZS)
    ax = fig.add_subplot(2, 2, iz)
    for (k, nr) in enumerate(NRS)
        M, _ = cat(iz, nr); n, _ = rebin(M, Msim, L^3)
        ax.plot(Msim, mask(n), color=cols[k], lw=1.9, marker="o", ms=3, label="P1 \$n_R=$nr\$")
    end
    ax.errorbar(Msim, mask(simmean(iz)), yerr=simsem(iz), color="black", lw=1.8, ls="--",
                marker="s", ms=4, capsize=2, label="simulation (8 boxes)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(zlab(z), fontsize=11); ax.grid(true, which="major", alpha=0.25)
    iz > 2 && ax.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
    isodd(iz) && ax.set_ylabel("\$n(M)\\ [h^3{\\rm Mpc}^{-3}{\\rm dln}M^{-1}]\$")
    iz == 1 && ax.legend(fontsize=8)
end
fig.suptitle("Method P1 vs simulations, three filter counts (N=$N, L=$(Int(L)), one realization)", fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "p1_nR_vs_sim.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))

# ---- Figure 2: M/M_G ---------------------------------------------------------------------
fig = plt.figure(figsize=(11.0, 4.4))
ax = fig.add_subplot(1, 2, 1)
for (iz, z) in enumerate(ZS)
    M, MG = cat(iz, 30); r = M ./ MG
    e = exp.(range(log(minimum(M)), log(maximum(M)), length=11))
    xs = Float64[]; ys = Float64[]
    for b in 1:length(e)-1
        sel = [q for q in eachindex(M) if e[b] <= M[q] < e[b+1]]
        length(sel) < 20 && continue
        push!(xs, sqrt(e[b]*e[b+1])); push!(ys, mean(r[sel]))
    end
    ax.plot(xs, ys, lw=1.9, marker="o", ms=3.5,
            color=plt.cm.viridis(0.08+0.82*(iz-1)/(length(ZS)-1)), label=zlab(z))
end
ax.axhline(1.0, color="black", lw=1.0, ls=":")
ax.axhline(fmin, color="red", lw=1.0, ls="--", label="\$f_{\\rm min}\$ floor")
ax.set_xscale("log"); ax.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
ax.set_ylabel("\$\\langle M/M_G\\rangle\$"); ax.set_ylim(0, 1.25)
ax.set_title("fraction of its filter sphere a peak keeps", fontsize=10)
ax.grid(true, alpha=0.25); ax.legend(fontsize=8)

ax2 = fig.add_subplot(1, 2, 2)
for (k, nr) in enumerate(NRS)
    ys = [ (x = cat(iz, nr); mean(x[1] ./ x[2])) for iz in eachindex(ZS) ]
    ax2.plot(ZS, ys, lw=1.9, marker="o", ms=5, color=cols[k], label="\$n_R=$nr\$")
end
ax2.axhline(1.0, color="black", lw=1.0, ls=":")
ax2.set_xlabel("\$z\$"); ax2.set_ylabel("\$\\langle M/M_G\\rangle\$"); ax2.set_ylim(0.7, 1.1)
ax2.set_title("mean over all peaks, vs redshift", fontsize=10)
ax2.grid(true, alpha=0.25); ax2.legend(fontsize=8)
fig.suptitle("Method P1 exclusion: peaks are barely truncated, least of all at high \$z\$", fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "p1_MoverMG.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))
println("PLOT_DONE")
