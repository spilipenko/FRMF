# scripts/benchmark.jl
# Time compute_shoreline at N = 512, 1024, 2048 (1 realization, unpaired, z=0).
# Reports wall time and memory (GC live bytes + peak RSS) for each grid size.
#
# Usage (from repo root):
#   julia --project=. scripts/benchmark.jl
#   JULIA_NUM_THREADS=8 julia --project=. scripts/benchmark.jl
#   JULIA_NUM_THREADS=8 FFTW_NUM_THREADS=4 julia --project=. scripts/benchmark.jl
#
# Julia threads (JULIA_NUM_THREADS) parallelise per-element loops inside each
# realization.  FFTW threads (FFTW_NUM_THREADS) parallelise the FFT transforms.
#
# Approximate peak RSS (working set dominated by rfft buffer + real field):
#   N=512  ~  3 GB     (runnable on a workstation)
#   N=1024 ~ 24 GB
#   N=2048 ~ 192 GB

using Printf
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

const FFTW_THREADS = parse(Int, get(ENV, "FFTW_NUM_THREADS", "1"))

cosmo      = planck2015()
jl_threads = Threads.nthreads()

println("benchmark: FRMF wall time + memory, N=[512,1024,2048], Nreal=1")
println("Julia threads: $jl_threads   FFTW threads: $FFTW_THREADS")
println()

# Warmup: trigger JIT on a tiny grid.
print("Warmup (N=32) ... ")
flush(stdout)
compute_shoreline(32, 30.0, 0.0, cosmo; Nreal=1, n_R=5, fftw_threads=FFTW_THREADS)
GC.gc()
println("done")
println()

println(@sprintf("%-8s  %10s  %10s  %10s  %14s",
                 "N", "L [h-1 Mpc]", "time [s]", "live [MiB]", "peak RSS [MiB]"))
println("-" ^ 58)

for N in [512, 1024, 2048]
    L = 100.0
    flush(stdout)
    GC.gc()
    t = @elapsed compute_shoreline(N, L, 0.0, cosmo; Nreal=1, fftw_threads=FFTW_THREADS)
    GC.gc()
    live_mib = round(Base.gc_live_bytes() / 1024^2, digits=0)
    rss_mib  = round(Sys.maxrss()         / 1024^2, digits=0)
    println(@sprintf("%-8d  %10.1f  %10.1f  %10.0f  %14.0f", N, L, t, live_mib, rss_mib))
    flush(stdout)
end
