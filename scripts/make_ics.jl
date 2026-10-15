# scripts/make_ics.jl
# Generate Ginnungagap white-noise initial conditions for two published setups.
#
# POWER SPECTRUM: tabulated by default (results/Planck_z99.dat), as of 2026-10-15.
#
# This script originally deconvolved with the analytic BBKS spectrum while Ginnungagap
# re-applied the tabulated one, so the simulations evolved
#     delta_sim = delta_hat_NG(BBKS) * sqrt(P_tab / P_BBKS)
# -- a BBKS-imprinted bispectrum wearing a tabulated power spectrum, which is not a
# self-consistent PNG field. The two cancel exactly for the Gaussian variants, so only the NG
# runs were affected. Measured consequence at N=512/L=100/z=1.45: switching FRMF to the
# tabulated spectrum halved the Gaussian mass-function shape error (7.1% -> 2.7% scatter) but
# doubled the n_NG/n_G error (9.3% -> 19.7%), because the field being compared was a hybrid.
#
# Defaulting to the table removes that mismatch: ng_whitenoise now deconvolves with the SAME
# sqrt(P) Ginnungagap re-applies. The Gaussian sigma = 1 check at the end of this script is
# what detects the failure, and it is the check that was missing when the original ICs were
# made.
#
# REPRODUCING THE EXISTING SIMULATIONS. The Stahl and Baldi runs already on disk were made with
# BBKS and are NOT reproduced by the default path. Set FRMF_IC_PK=bbks to get the historical
# behaviour back byte-for-byte; everything else (variants, seeds, pairing) is unchanged.
# The corrected re-runs have their own scripts, which supersede this one for new work:
#   scripts/make_ics_baldi_tab.jl   Baldi, tabulated, 8 unpaired seeds
#   scripts/make_ics_stahl_tab.jl   Stahl, tabulated, 4 unpaired seeds, f_NL_0 = -600
#
# Usage (from repo root):
#   julia --project=. scripts/make_ics.jl [output_dir]
#   JULIA_NUM_THREADS=8 julia --project=. scripts/make_ics.jl results/ics
#   FRMF_IC_PK=bbks julia --project=. scripts/make_ics.jl   # historical BBKS ICs
#
# Case 1 (Stahl et al. 2404.03244): N=512, L=500 h-1 Mpc
#   stahl_gaussian        Gaussian
#   stahl_fnl_step_m300   make_fnl_step(-300.0)
#   stahl_fnl_step_m600   make_fnl_step(-600.0)
#
# Case 2 (Baldi et al. tanh running-fNL model): N=512, L=100 h-1 Mpc
#   baldi_gaussian        Gaussian
#   baldi_fnl_tanh_p1e4   make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05)
#   baldi_fnl_tanh_m1e4   make_fnl_tanh(-1e4, -10.0, cosmo; k0_Mpc=0.05)
#
# Each of the 6 variants above is written as a paired realization (Angulo & Pontzen 2016):
# a "_a" file (seed) and a "_b" file (same seed, anti=true) -- the paired anti-field flips
# the linear Gaussian part only (quadratic/running-fNL correction unchanged, matching
# compute_frmf's paired=true convention). Averaging the halo mass functions from the two
# resulting sims suppresses sample variance without extra realizations.
#
# Each file is an HDF5 dataset "wn" of shape (N,N,N) Float32 (~537 MB for N=512; 12 files
# total, ~6.4 GB). For the Ginnungagap .ini file, set [Grid] dim1D = N and
# [Cosmology] boxsizeInMpch = L to match the case the file was generated for.

using Printf
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outdir = length(ARGS) >= 1 ? ARGS[1] : "results/ics"
mkpath(outdir)

const USE_BBKS = lowercase(get(ENV, "FRMF_IC_PK", "table")) == "bbks"
const PK_FILE  = joinpath(@__DIR__, "..", "results", "Planck_z99.dat")

cosmo = USE_BBKS ? planck2015() : with_pk_table(planck2015(), load_pk_table(PK_FILE))
A     = normalize_amplitude(cosmo)

# Collected so the Gaussian self-consistency check below can run over every Gaussian file.
gauss_sigmas = Float64[]

function make_wn(name, N, L, seed, generator; gaussian::Bool=false)
    for (suffix, anti) in (("a", false), ("b", true))
        println("  $(name)_$suffix: N=$N, L=$L h-1 Mpc, seed=$seed, anti=$anti")
        delta_hat, _, _ = generator(N, L, A, cosmo; seed=seed, anti=anti)
        wn = ng_whitenoise(delta_hat, A, cosmo, N, L)
        path = joinpath(outdir, "$(name)_$suffix.h5")
        write_ginnungagap_wn(path, wn)
        mu = sum(x -> Float64(x), wn) / length(wn)
        sd = sqrt(sum(x -> (Float64(x) - mu)^2, wn) / length(wn))
        gaussian && push!(gauss_sigmas, sd)
        @printf("    -> %s   <wn>=%+.2e  sigma(wn)=%.5f\n", path, mu, sd)
    end
end

println("=" ^ 60)
println("Generating Ginnungagap white-noise ICs")
println("  power spectrum: ", USE_BBKS ? "analytic BBKS (FRMF_IC_PK=bbks)" :
                                         "tabulated, $(basename(PK_FILE))")
USE_BBKS && println("  NOTE: BBKS mode reproduces the historical ICs, whose NG variants carry a")
USE_BBKS && println("        bispectrum inconsistent with the P(k) Ginnungagap applies.")
@printf("  sigma_8 = %.4f  (A = %.6e)\n", cosmo.sigma8, A)
println("  Julia threads: $(Threads.nthreads())")
println("  output dir: $outdir")
println("=" ^ 60)

# --- Case 1: Stahl et al., N=512, L=500 h-1 Mpc -----------------------------
N1, L1, seed1 = 512, 500.0, 1

println("\n--- Case 1: Stahl et al. (N=$N1, L=$L1 h-1 Mpc) ---")
make_wn("stahl_gaussian", N1, L1, seed1, generate_field; gaussian=true)

F1a = make_fnl_step(-300.0)
gen1a = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F1a; seed=seed, anti=anti)
make_wn("stahl_fnl_step_m300", N1, L1, seed1, gen1a)

F1b = make_fnl_step(-600.0)
gen1b = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F1b; seed=seed, anti=anti)
make_wn("stahl_fnl_step_m600", N1, L1, seed1, gen1b)

# --- Case 2: Baldi et al., N=512, L=100 h-1 Mpc -----------------------------
N2, L2, seed2 = 512, 100.0, 1

println("\n--- Case 2: Baldi et al. (N=$N2, L=$L2 h-1 Mpc) ---")
make_wn("baldi_gaussian", N2, L2, seed2, generate_field; gaussian=true)

F2a = make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05)
gen2a = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F2a; seed=seed, anti=anti)
make_wn("baldi_fnl_tanh_p1e4", N2, L2, seed2, gen2a)

F2b = make_fnl_tanh(-1e4, -10.0, cosmo; k0_Mpc=0.05)
gen2b = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F2b; seed=seed, anti=anti)
make_wn("baldi_fnl_tanh_m1e4", N2, L2, seed2, gen2b)

# Gaussian self-consistency: ng_whitenoise divides by exactly the sqrt(P) generate_field
# multiplied in, so for the Gaussian variants it must return the ORIGINAL unit-variance white
# noise. A departure means the deconvolution and the generator disagree about P(k) -- the very
# mismatch that made the historical NG ICs hybrids. This check costs nothing and would have
# caught it.
@printf("\nGaussian white-noise sigma: %s\n",
        join([@sprintf("%.5f", s) for s in gauss_sigmas], ", "))
if all(s -> abs(s - 1.0) < 2e-3, gauss_sigmas)
    println("  OK: unit-variance white noise recovered, so the FRMF amplitude cancels exactly")
    println("      and only Ginnungagap's normalization sets sigma_8.")
else
    println("  WARNING: expected sigma = 1. generate_field and ng_whitenoise disagree about")
    println("           P(k) -- do not run simulations on these files until resolved.")
end

println("\nDone.")
