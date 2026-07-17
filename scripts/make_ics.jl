# scripts/make_ics.jl
# Generate Ginnungagap white-noise initial conditions for two published setups.
#
# Usage (from repo root):
#   julia --project=. scripts/make_ics.jl [output_dir]
#   JULIA_NUM_THREADS=8 julia --project=. scripts/make_ics.jl results/ics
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

include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outdir = length(ARGS) >= 1 ? ARGS[1] : "results/ics"
mkpath(outdir)

cosmo = planck2015()
A     = normalize_amplitude(cosmo)

function make_wn(name, N, L, seed, generator)
    for (suffix, anti) in (("a", false), ("b", true))
        println("  $(name)_$suffix: N=$N, L=$L h-1 Mpc, seed=$seed, anti=$anti")
        delta_hat, _, _ = generator(N, L, A, cosmo; seed=seed, anti=anti)
        wn = ng_whitenoise(delta_hat, A, cosmo, N, L)
        path = joinpath(outdir, "$(name)_$suffix.h5")
        write_ginnungagap_wn(path, wn)
        println("    -> $path")
    end
end

println("=" ^ 60)
println("Generating Ginnungagap white-noise ICs")
println("  Julia threads: $(Threads.nthreads())")
println("  output dir: $outdir")
println("=" ^ 60)

# --- Case 1: Stahl et al., N=512, L=500 h-1 Mpc -----------------------------
N1, L1, seed1 = 512, 500.0, 1

println("\n--- Case 1: Stahl et al. (N=$N1, L=$L1 h-1 Mpc) ---")
make_wn("stahl_gaussian", N1, L1, seed1, generate_field)

F1a = make_fnl_step(-300.0)
gen1a = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F1a; seed=seed, anti=anti)
make_wn("stahl_fnl_step_m300", N1, L1, seed1, gen1a)

F1b = make_fnl_step(-600.0)
gen1b = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F1b; seed=seed, anti=anti)
make_wn("stahl_fnl_step_m600", N1, L1, seed1, gen1b)

# --- Case 2: Baldi et al., N=512, L=100 h-1 Mpc -----------------------------
N2, L2, seed2 = 512, 100.0, 1

println("\n--- Case 2: Baldi et al. (N=$N2, L=$L2 h-1 Mpc) ---")
make_wn("baldi_gaussian", N2, L2, seed2, generate_field)

F2a = make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05)
gen2a = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F2a; seed=seed, anti=anti)
make_wn("baldi_fnl_tanh_p1e4", N2, L2, seed2, gen2a)

F2b = make_fnl_tanh(-1e4, -10.0, cosmo; k0_Mpc=0.05)
gen2b = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F2b; seed=seed, anti=anti)
make_wn("baldi_fnl_tanh_m1e4", N2, L2, seed2, gen2b)

println("\nDone.")
