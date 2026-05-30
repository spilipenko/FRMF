# scripts/run_multiz.jl
# Non-interactive multi-z FRMF run: fNL = +/-500, z = 0/3/6/12.
# Saves all arrays to a binary file via Serialization (no plots).
#
# Usage (from repo root):
#   julia --project=. scripts/run_multiz.jl [output.jls]
#   JULIA_NUM_THREADS=8 julia --project=. scripts/run_multiz.jl results/multiz.jls
#   JULIA_NUM_THREADS=8 FFTW_NUM_THREADS=4 julia --project=. scripts/run_multiz.jl results/multiz.jls
#
# Julia threads (JULIA_NUM_THREADS) parallelise per-element loops inside each
# realization.  FFTW threads (FFTW_NUM_THREADS) parallelise the FFT transforms.

using Serialization
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

# -- Parameters --------------------------------------------------------------
const N_run      = 1024
const L_run      = 100.0        # h-1 Mpc
const Nreal_run  = 16
const z_run      = [0.0, 3.0, 6.0, 12.0]
const fNL_list   = [500.0, -500.0]
const seed       = 1
const FFTW_THREADS = parse(Int, get(ENV, "FFTW_NUM_THREADS", "1"))
outfile = length(ARGS) >= 1 ? ARGS[1] : "results/multiz.jls"
# ---------------------------------------------------------------------------

mkpath(dirname(outfile))

cosmo = planck2015()

println("=" ^ 60)
println("FRMF multi-z run")
println("  N=$N_run, L=$L_run h-1 Mpc, Nreal=$Nreal_run (unpaired)")
println("  z = $z_run")
println("  fNL = $fNL_list")
println("  Julia threads: $(Threads.nthreads())   FFTW threads: $FFTW_THREADS")
println("  output: $outfile")
println("=" ^ 60)

ng_results = Dict{Float64, Any}()
for fNL in fNL_list
    println("\n--- fNL = $fNL ---")
    ng_results[fNL] = let fNL_f = fNL
        gen = (N,L,A,c; seed=42, anti=false) ->
            generate_ng_field(N,L,A,c,fNL_f; seed=seed, anti=anti)
        compute_frmf(N_run, L_run, z_run, cosmo;
                     Nreal=Nreal_run, paired=false, seed=seed,
                     generator=gen, fftw_threads=FFTW_THREADS)
    end
end

println("\n--- Gaussian reference ---")
r_ref = compute_frmf(N_run, L_run, z_run, cosmo;
                     Nreal=Nreal_run, paired=false, seed=seed,
                     fftw_threads=FFTW_THREADS)

data = (
    r_pos  = ng_results[ 500.0],
    r_neg  = ng_results[-500.0],
    r_ref  = r_ref,
    params = (N=N_run, L=L_run, Nreal=Nreal_run, z=z_run,
              fNL_pos=500.0, fNL_neg=-500.0, seed=seed)
)

serialize(outfile, data)
println("\nSaved -> $outfile")
