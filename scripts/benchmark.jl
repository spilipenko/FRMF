# scripts/benchmark.jl
# Time compute_frmf at N = 512, 1024, 2048 (1 realization, unpaired, z=0).
# Usage: julia --project=. scripts/benchmark.jl
#        JULIA_NUM_THREADS=4 julia --project=. scripts/benchmark.jl
#
# Approximate peak memory (Float32 field + ComplexF32 rfft buffer):
#   N=512  → ~1.5 GB
#   N=1024 → ~12 GB
#   N=2048 → ~96 GB

using Printf
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

cosmo    = planck2015()
nthreads = Threads.nthreads()
println("Threads: $nthreads")
println()

# Warmup: trigger JIT compilation on a tiny grid before timing.
print("Warmup (N=32) ... ")
flush(stdout)
compute_frmf(32, 30.0, 0.0, cosmo; Nreal=1, n_R=5, nthreads=nthreads)
println("done\n")

println(@sprintf("%-8s  %10s  %10s", "N", "L [h⁻¹Mpc]", "time [s]"))
println("-" ^ 32)

for N in [512, 1024, 2048]
    L = 100.0 * N / 512   # constant cell size across runs
    flush(stdout)
    t = @elapsed compute_frmf(N, L, 0.0, cosmo; Nreal=1, nthreads=nthreads, show_progress=true)
    println(@sprintf("%-8d  %10.1f  %10.1f", N, L, t))
    flush(stdout)
end
