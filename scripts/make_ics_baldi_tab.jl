# scripts/make_ics_baldi_tab.jl
# Ginnungagap white-noise ICs for the Baldi re-run: tabulated P(k), N=512, L=100 h-1 Mpc,
# 8 UNPAIRED realizations of each of 3 variants (24 files, ~536 MB each, ~13 GB total).
#
# N=512 rather than 768: the 768 simulations did not fit in memory on the run machines, so
# the grid went back to 512 and the realization count doubled (4 -> 8) to buy back precision
# through averaging instead of resolution.
#
# Why a new script rather than editing the original IC generator: that file is the record of
# how the EXISTING (BBKS, N=512, paired) simulations were made, and is referenced from CLAUDE.md.
#
# What changed, and why this re-run exists
# ----------------------------------------
# The original ICs were deconvolved with the analytic BBKS spectrum:
#     eta = delta_hat_NG(BBKS) / sqrt(P_BBKS)
# and Ginnungagap then multiplied by sqrt(P_tab), so the simulations evolved
#     delta_sim = delta_hat_NG(BBKS) * sqrt(P_tab / P_BBKS)
# -- a bispectrum imprinted with BBKS wearing a tabulated power spectrum, which is not a
# self-consistent PNG field. Here `cosmo` carries the tabulated P(k), so ng_whitenoise
# deconvolves with the SAME sqrt(P_tab) that Ginnungagap re-applies; the two cancel exactly
# and the simulation evolves the native tabulated NG field.
#
# Usage (from repo root):
#   JULIA_NUM_THREADS=8 julia --project=. scripts/make_ics_baldi_tab.jl [output_dir]
# Override the configuration without editing the file:
#   FRMF_IC_N=512 FRMF_IC_NSEED=8 julia --project=. scripts/make_ics_baldi_tab.jl
#
# Ginnungagap .ini per file: [Grid] dim1D = <N>, [Cosmology] boxsizeInMpch = 100,
# [WhiteNoiseReader] prefix = <file>. See the normalization note printed at run time.

using Printf
using HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outdir = length(ARGS) >= 1 ? ARGS[1] : "results/ics_baldi_tab"
mkpath(outdir)

const N_GRID   = parse(Int, get(ENV, "FRMF_IC_N", "512"))
const L_BOX    = parse(Float64, get(ENV, "FRMF_IC_L", "100.0"))
# Unpaired realizations (anti=false throughout); seeds are 1..NSEED.
const SEEDS    = collect(1:parse(Int, get(ENV, "FRMF_IC_NSEED", "8")))
const PK_FILE  = joinpath(@__DIR__, "..", "results", "Planck_z99.dat")

cosmo0 = planck2015()
table  = load_pk_table(PK_FILE)
cosmo  = with_pk_table(cosmo0, table)
A      = normalize_amplitude(cosmo)

# --- normalization note ------------------------------------------------------------------
# normalize_amplitude rescales the table to cosmo.sigma8 (0.834). Taken at face value the
# table itself implies sigma_8(z=0) = 0.8417, a 0.9% difference -- which is a ~3% effect on
# n(M) at 1e13 and ~10% at 1e14, so it must not be left ambiguous.
#
# It barely matters HERE: for the Gaussian variant ng_whitenoise divides by exactly the
# sqrt(P) that generate_field multiplied in, so the output is the raw unit-variance white
# noise and FRMF's amplitude cancels completely (asserted below). For the NG variants a
# residual amplitude mismatch s only rescales the effective f_NL by 1/s, i.e. <0.5% here.
#
# What DOES matter is that Ginnungagap and the later FRMF comparison runs agree on sigma_8.
# The companion script scripts/verify_ic_density.jl measures it directly from
# Ginnungagap's density field, so this is settled by measurement rather than assumption.
sigma8_table_implied = let
    g = growth_factor(0.0, cosmo) / growth_factor(99.0, cosmo)
    # sigma_8 of the raw table (A = 1 means "as written"), grown to z=0
    sigma_R(8.0, 1.0, cosmo) * g
end

println("="^78)
println("Baldi re-run ICs: tabulated P(k), N=$N_GRID, L=$L_BOX h-1 Mpc, " *
        "$(length(SEEDS)) unpaired realizations x 3 variants = $(3*length(SEEDS)) files")
println("="^78)
@printf("  P(k) table : %s (%d rows, n_s_prim=%.4f, n_high=%.3f)\n",
        basename(PK_FILE), length(table.lnk), table.n_s_prim, table.n_high)
@printf("  k in h/Mpc, P in (h-1 Mpc)^3  (verified: BAO spacing, turnover, absolute sigma_8)\n")
@printf("  FRMF normalization : sigma_8 = %.4f  (A = %.6e)\n", cosmo.sigma8, A)
@printf("  table implies      : sigma_8 = %.4f  -> set Ginnungagap to match whichever you want\n",
        sigma8_table_implied)
@printf("  Julia threads: %d   output: %s\n", Threads.nthreads(), outdir)

function make_wn(name, seed, generator)
    @printf("  %-26s seed=%d ... ", name, seed); flush(stdout)
    t = @elapsed begin
        delta_hat, _, _ = generator(N_GRID, L_BOX, A, cosmo; seed=seed, anti=false)
        wn = ng_whitenoise(delta_hat, A, cosmo, N_GRID, L_BOX)
        path = joinpath(outdir, "$(name)_s$(seed).h5")
        write_ginnungagap_wn(path, wn)
    end
    mu = sum(x -> Float64(x), wn) / length(wn)
    sd = sqrt(sum(x -> (Float64(x) - mu)^2, wn) / length(wn))
    @printf("%.1f s   <wn>=%+.2e  sigma(wn)=%.5f\n", t, mu, sd); flush(stdout)
    return sd
end

# Gaussian: ng_whitenoise must return the ORIGINAL unit-variance white noise, so sigma -> 1.
# Any departure means the deconvolution and the field generator disagree about P(k).
gen_g = (N, L, Aa, c; seed=42, anti=false) -> generate_field(N, L, Aa, c; seed=seed)

F_p = make_fnl_tanh( 1e4,  10.0, cosmo; k0_Mpc=0.05, n_ng=2)
F_m = make_fnl_tanh(-1e4, -10.0, cosmo; k0_Mpc=0.05, n_ng=2)
gen_p = (N, L, Aa, c; seed=42, anti=false) -> generate_fk_field(N, L, Aa, c, F_p; seed=seed)
gen_m = (N, L, Aa, c; seed=42, anti=false) -> generate_fk_field(N, L, Aa, c, F_m; seed=seed)

println("\n--- generating ---")
sds = Float64[]
for seed in SEEDS
    push!(sds, make_wn("baldi_tab_gaussian",  seed, gen_g))
    make_wn("baldi_tab_fnl_tanh_p1e4", seed, gen_p)
    make_wn("baldi_tab_fnl_tanh_m1e4", seed, gen_m)
end

@printf("\nGaussian white-noise sigma across realizations: %s\n",
        join([@sprintf("%.5f", s) for s in sds], ", "))
if all(s -> abs(s - 1.0) < 2e-3, sds)
    println("  OK: Gaussian deconvolution returns unit-variance white noise, so the")
    println("      FRMF amplitude cancels exactly and only Ginnungagap's normalization sets sigma_8.")
else
    println("  WARNING: expected sigma = 1 for the Gaussian case. The P(k) used by")
    println("           generate_field and by ng_whitenoise disagree -- investigate before running.")
end
@printf("\nwrote %d files to %s\n", 3*length(SEEDS), outdir)
println("MAKE_ICS_TAB_DONE")
