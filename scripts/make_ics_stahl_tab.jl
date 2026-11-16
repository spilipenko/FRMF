# scripts/make_ics_stahl_tab.jl
# Ginnungagap white-noise ICs for the Stahl-type run: tabulated P(k), N=512, L=500 h-1 Mpc,
# 4 UNPAIRED realizations of each of 2 variants (8 files, ~537 MB each, ~4.3 GB total).
#
#   stahl_tab_gaussian            Gaussian
#   stahl_tab_fnl_step_m600       make_fnl_step(-600.0), the Stahl et al. 2404.03244 step model
#
# Why a new script rather than reusing the original IC generator: that file records how the
# EXISTING Stahl simulations were made and is referenced from CLAUDE.md, and it has the flaw
# this script exists to avoid.
#
# The flaw, and the fix
# ---------------------
# The original ICs were deconvolved with the analytic BBKS spectrum,
#     eta = delta_hat_NG(BBKS) / sqrt(P_BBKS)
# and Ginnungagap then multiplied by sqrt(P_tab), so the simulations evolved
#     delta_sim = delta_hat_NG(BBKS) * sqrt(P_tab / P_BBKS)
# -- a BBKS-imprinted bispectrum wearing a tabulated power spectrum, which is not a
# self-consistent PNG field. (Harmless for the Gaussian variant, where the two cancel exactly;
# only the NG runs were hybrids.) Here `cosmo` carries the tabulated P(k), so ng_whitenoise
# deconvolves with the SAME sqrt(P_tab) Ginnungagap re-applies and the simulation evolves the
# native tabulated NG field. This is the same correction made for the Baldi re-run in
# scripts/make_ics_baldi_tab.jl.
#
# Seeds are shared between the two variants (1..NSEED, unpaired), so the Gaussian run is the
# matched denominator for the NG one and large-scale modes cancel in n_NG/n_G -- the comparison
# methodology CLAUDE.md requires.
#
# Zero-padding
# ------------
# generate_fk_field squares phi_G in real space, which aliases. Measured for THIS model at
# L=500 (unpadded vs padded, same seed): the smoothed-field rms differs by <1e-5 and S3 by
# <1.3e-4 for R >= 5 h-1 Mpc, rising to ~1% only at R = 2 h-1 Mpc, which is below the grid's
# own resolution (cell = 0.98 h-1 Mpc, so FRMF's smallest filter is R = 2.93). Padding is
# therefore not strictly needed at f_NL_0 = -600 -- but it costs only time and memory here, so
# it is ON, and the aliasing is removed rather than argued to be small.
#
# Usage (from repo root):
#   JULIA_NUM_THREADS=8 julia --project=. scripts/make_ics_stahl_tab.jl [output_dir]
# Override without editing:
#   FRMF_IC_N=512 FRMF_IC_L=500 FRMF_IC_NSEED=4 FRMF_IC_PAD=1 julia --project=. ...
#
# Ginnungagap .ini per file: [Grid] dim1D = 512, [Cosmology] boxsizeInMpch = 500,
# [WhiteNoiseReader] prefix = <file>. See the normalization note printed at run time.

using Printf
using HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outdir = length(ARGS) >= 1 ? ARGS[1] : "results/ics_stahl_tab"
mkpath(outdir)

const N_GRID  = parse(Int, get(ENV, "FRMF_IC_N", "512"))
const L_BOX   = parse(Float64, get(ENV, "FRMF_IC_L", "500.0"))
const SEEDS   = collect(1:parse(Int, get(ENV, "FRMF_IC_NSEED", "4")))
const ZPAD    = get(ENV, "FRMF_IC_PAD", "1") == "1"
const FNL0    = parse(Float64, get(ENV, "FRMF_IC_FNL", "-600.0"))
const PK_FILE = joinpath(@__DIR__, "..", "results", "Planck_z99.dat")

cosmo0 = planck2015()
table  = load_pk_table(PK_FILE)
cosmo  = with_pk_table(cosmo0, table)
A      = normalize_amplitude(cosmo)

# normalize_amplitude rescales the table to cosmo.sigma8 (0.834); the table taken at face value
# implies 0.8417. That 0.9% gap is ~3% in n(M) at 1e13, so it must not be left ambiguous. It
# barely matters here -- for the Gaussian variant ng_whitenoise divides by exactly the sqrt(P)
# generate_field multiplied in, so the output is raw unit-variance white noise and the FRMF
# amplitude cancels completely (asserted below); for the NG variant a residual mismatch s only
# rescales the effective f_NL by 1/s, <0.5%. What matters is that Ginnungagap and the later FRMF
# comparison runs agree on sigma_8; scripts/verify_ic_density.jl measures it from
# Ginnungagap's own density field, so it is settled by measurement, not assumption.
sigma8_table_implied = let
    g = growth_factor(0.0, cosmo) / growth_factor(99.0, cosmo)
    sigma_R(8.0, 1.0, cosmo) * g
end

F = make_fnl_step(FNL0)
println("="^78)
println("Stahl-type ICs: tabulated P(k), N=$N_GRID, L=$L_BOX h-1 Mpc, " *
        "$(length(SEEDS)) unpaired realizations x 2 variants = $(2*length(SEEDS)) files")
println("="^78)
@printf("  P(k) table : %s (%d rows, n_s_prim=%.4f, n_high=%.3f)\n",
        basename(PK_FILE), length(table.lnk), table.n_s_prim, table.n_high)
@printf("  k in h/Mpc, P in (h-1 Mpc)^3  (verified: BAO spacing, turnover, absolute sigma_8)\n")
@printf("  FRMF normalization : sigma_8 = %.4f  (A = %.6e)\n", cosmo.sigma8, A)
@printf("  table implies      : sigma_8 = %.4f  -> set Ginnungagap to match whichever you want\n",
        sigma8_table_implied)
@printf("  step model f_NL(k) = %.1f/(1+a) * (a + tanh((k-0.15)/0.1)), a=1\n", FNL0)
@printf("     f_NL: k=0.01 -> %+.1f   k=0.15 -> %+.1f   k=1.0 -> %+.1f   (k_Nyq=%.2f h/Mpc)\n",
        F(0.01), F(0.15), F(1.0), pi*N_GRID/L_BOX)
@printf("  zero-padding: %s\n", ZPAD ? "ON (phi_G^2 aliasing removed)" : "OFF")
@printf("  Julia threads: %d   output: %s\n", Threads.nthreads(), outdir)

function make_wn(name, seed, generator)
    @printf("  %-30s seed=%d ... ", name, seed); flush(stdout)
    local wn
    t = @elapsed begin
        delta_hat, _, _ = generator(N_GRID, L_BOX, A, cosmo; seed=seed, anti=false)
        wn = ng_whitenoise(delta_hat, A, cosmo, N_GRID, L_BOX)
        path = joinpath(outdir, "$(name)_s$(seed).h5")
        write_ginnungagap_wn(path, wn)
    end
    mu = sum(x -> Float64(x), wn) / length(wn)
    sd = sqrt(sum(x -> (Float64(x) - mu)^2, wn) / length(wn))
    @printf("%6.1f s   <wn>=%+.2e  sigma(wn)=%.5f\n", t, mu, sd); flush(stdout)
    return sd
end

gen_g = (N, L, Aa, c; seed=42, anti=false) -> generate_field(N, L, Aa, c; seed=seed)
gen_n = (N, L, Aa, c; seed=42, anti=false) ->
            generate_fk_field(N, L, Aa, c, F; seed=seed, zero_pad=ZPAD)

println("\n--- generating ---")
sds = Float64[]
for seed in SEEDS
    push!(sds, make_wn("stahl_tab_gaussian", seed, gen_g))
    make_wn("stahl_tab_fnl_step_m600", seed, gen_n)
end

# Gaussian: ng_whitenoise must return the ORIGINAL unit-variance white noise, so sigma -> 1.
# Any departure means the deconvolution and the field generator disagree about P(k) -- which is
# exactly the failure this script exists to prevent.
@printf("\nGaussian white-noise sigma across realizations: %s\n",
        join([@sprintf("%.5f", s) for s in sds], ", "))
if all(s -> abs(s - 1.0) < 2e-3, sds)
    println("  OK: Gaussian deconvolution returns unit-variance white noise, so the FRMF")
    println("      amplitude cancels exactly and only Ginnungagap's normalization sets sigma_8.")
else
    println("  WARNING: expected sigma = 1 for the Gaussian case. The P(k) used by")
    println("           generate_field and by ng_whitenoise disagree -- investigate before running.")
end
@printf("\nGinnungagap: [Grid] dim1D = %d, [Cosmology] boxsizeInMpch = %.0f\n", N_GRID, L_BOX)
println("ICS_DONE")
