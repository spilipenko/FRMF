# scripts/plot_gaussian_audit.jl
# Plots for the Gaussian mass-function audit (scripts/gaussian_mf_audit.jl).
# Writes into results/comparison/.
#
# Usage: julia --project=. scripts/plot_gaussian_audit.jl [audit.h5] [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

src    = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "..", "results", "comparison", "gaussian_audit.h5")
outdir = length(ARGS) >= 2 ? ARGS[2] : joinpath(@__DIR__, "..", "results", "comparison")
mkpath(outdir)

M, zs, sm, fm, smtv, psv, cs, ssem, fsem = h5open(src, "r") do f
    (read(f["M"]), read(f["z"]), read(f["n_sim_mean"]), read(f["n_frmf_mean"]),
     read(f["n_smt"]), read(f["n_ps"]), read(f["counts_sim"]),
     read(f["n_sim_sem"]), read(f["n_frmf_sem"]))
end
nz = length(zs)
cosmo = with_pk_table(planck2015(), load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo); rho = rho_bar_m(cosmo)
ok(x) = isfinite(x) && x > 0
mask(v) = [ok(x) ? x : NaN for x in v]
zc = [plt.cm.viridis(0.08 + 0.82*(i-1)/max(nz-1,1)) for i in 1:nz]
zlab(z) = @sprintf("\$z=%.2f\$", z)

# --- Figure 1: ratio to SMT, one panel per redshift --------------------------------------
fig = plt.figure(figsize=(11.5, 8.0))
for iz in 1:nz
    ax = fig.add_subplot(2, 2, iz)
    ax.axhline(1.0, color="black", lw=1.0, ls=":")
    rs = [ok(sm[iz,i]) && ok(smtv[iz,i]) ? sm[iz,i]/smtv[iz,i] : NaN for i in eachindex(M)]
    rf = [ok(fm[iz,i]) && ok(smtv[iz,i]) ? fm[iz,i]/smtv[iz,i] : NaN for i in eachindex(M)]
    es = [ok(ssem[iz,i]) && ok(smtv[iz,i]) ? ssem[iz,i]/smtv[iz,i] : NaN for i in eachindex(M)]
    ef = [ok(fsem[iz,i]) && ok(smtv[iz,i]) ? fsem[iz,i]/smtv[iz,i] : NaN for i in eachindex(M)]
    ax.errorbar(M, rs, yerr=es, color="black", lw=1.8, marker="s", ms=4, capsize=2,
                label="simulation (8 boxes)")
    ax.errorbar(M, rf, yerr=ef, color="#c2381f", lw=2.0, marker="o", ms=3.5, capsize=2,
                label="FRMF P4 (8 real.)")
    ax.set_xscale("log"); ax.set_ylim(0.0, 1.35)
    ax.set_title(zlab(zs[iz]), fontsize=11); ax.grid(true, which="major", alpha=0.25)
    iz > 2 && ax.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
    isodd(iz) && ax.set_ylabel("\$n / n_{\\rm SMT}\$")
    iz == 1 && ax.legend(fontsize=8, loc="lower left")
end
fig.suptitle("Gaussian mass function relative to Sheth-Mo-Tormen", fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "gaussian_vs_smt.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))

# --- Figure 2: the collapse test ----------------------------------------------------------
# f(nu) = (M/rho) n(M) / |dln sigma/dln M|. A mass function that depends on (M,z) only
# through nu collapses onto a single curve; SMT does so by construction. Only bins with
# >=200 simulation halos are drawn, so nothing here rests on extrapolation.
function fnu(n, iz; mc=200)
    nus = Float64[]; fs = Float64[]
    for i in eachindex(M)
        (ok(n[iz,i]) && sum(cs[:,iz,i]) >= mc) || continue
        R = (3M[i]/(4pi*rho))^(1/3)
        push!(nus, delta_c(zs[iz], cosmo)/sigma_R(R, A, cosmo))
        push!(fs, (M[i]/rho)*n[iz,i]/abs(sigma_R_deriv_lnM(R, A, cosmo)))
    end
    p = sortperm(nus); (nus[p], fs[p])
end
fig = plt.figure(figsize=(12.5, 4.6))
for (k, (lab, n)) in enumerate((("FRMF P4", fm), ("simulation", sm), ("SMT (reference)", smtv)))
    ax = fig.add_subplot(1, 3, k)
    for iz in 1:nz
        nus, fs = fnu(n, iz)
        isempty(nus) && continue
        ax.plot(nus, fs, color=zc[iz], lw=2.0, marker="o", ms=3, label=zlab(zs[iz]))
    end
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.5, 4.2)
    ax.set_xlabel("\$\\nu=\\delta_c(z)/\\sigma(M)\$")
    k == 1 && ax.set_ylabel("\$f(\\nu)\$")
    ax.set_title(lab, fontsize=11); ax.grid(true, which="both", alpha=0.22)
    k == 1 && ax.legend(fontsize=8)
end
fig.suptitle("Collapse test: a redshift-invariant mass function has one \$f(\\nu)\$ curve for all \$z\$",
             fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "gaussian_fnu_collapse.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))

# --- Figure 3: the mass functions themselves ---------------------------------------------
fig = plt.figure(figsize=(11.5, 8.0))
for iz in 1:nz
    ax = fig.add_subplot(2, 2, iz)
    ax.plot(M, mask(smtv[iz,:]), color="#2a7f3f", lw=2.2, ls="-",  label="SMT")
    ax.plot(M, mask(psv[iz,:]),  color="#2a7f3f", lw=1.2, ls=":",  label="Press-Schechter")
    ax.plot(M, mask(sm[iz,:]),   color="black",   lw=1.8, ls="--", marker="s", ms=4, label="simulation")
    ax.plot(M, mask(fm[iz,:]),   color="#c2381f", lw=2.0, marker="o", ms=3.5, label="FRMF P4")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(zlab(zs[iz]), fontsize=11); ax.grid(true, which="major", alpha=0.25)
    iz > 2 && ax.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
    isodd(iz) && ax.set_ylabel("\$n(M)\\ [h^3{\\rm Mpc}^{-3}{\\rm dln}M^{-1}]\$")
    iz == 1 && ax.legend(fontsize=8)
end
fig.suptitle("Gaussian mass functions: FRMF P4, simulations, and analytic references", fontsize=12)
fig.tight_layout()
d = joinpath(outdir, "gaussian_mf_by_z.pdf"); fig.savefig(d, bbox_inches="tight"); plt.close(fig)
println("  wrote ", basename(d))
println("PLOT_DONE")
