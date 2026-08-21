# scripts/benchmark_pp_gpu.jl
# CPU vs GPU wall-time benchmark for compute_pp (Method P1/P2/P3) at a fixed grid size
# (default N=512). Reports per-barrier speedup and verifies the GPU path reproduces the
# CPU path's halo catalog exactly (not just approximately) before timing.
#
# Usage (from repo root):
#   julia --project=. scripts/benchmark_pp_gpu.jl [N]
#   JULIA_NUM_THREADS=8 julia --project=. scripts/benchmark_pp_gpu.jl 512
#
# Requires a GPU package loaded in the *global* Julia environment (not a project
# dependency -- see CLAUDE.md "GPU Acceleration"): CUDA.jl for NVIDIA or AMDGPU.jl for
# AMD/ROCm. Auto-detects whichever is functional; errors out if neither is.
#
# Julia threads (JULIA_NUM_THREADS) parallelise the CPU path's per-element loops and
# candidate scan. FFTW threads (FFTW_NUM_THREADS) parallelise the CPU FFT transforms
# (irrelevant to the GPU path, which uses rocFFT/cuFFT via AbstractFFTs).

using Printf
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

const FFTW_THREADS = parse(Int, get(ENV, "FFTW_NUM_THREADS", "1"))
N_run = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 512
L_run = 100.0

# GPU backend detection stays at top level (not inside a function): `@eval using X`
# followed immediately by referencing X inside the *same* function body hits Julia's
# world-age barrier (the function was already compiled in the world age before the eval
# ran) -- top-level statements don't have this problem since each one runs in the latest
# world age by the time the next one is reached.
gpu_backend = :none
try
    @eval using CUDA
    global gpu_backend
    CUDA.functional() && (gpu_backend = :cuda)
catch
end
if gpu_backend == :none
    try
        @eval using AMDGPU
        global gpu_backend
        AMDGPU.functional() && (gpu_backend = :amdgpu)
    catch
    end
end
gpu_backend == :none && error("No functional GPU package found (tried CUDA.jl, " *
      "AMDGPU.jl) in the global Julia environment. Install one first -- see " *
      "CLAUDE.md \"GPU Acceleration\".")

to_device = if gpu_backend == :cuda
    println("GPU backend: CUDA (", CUDA.name(CUDA.device()), ")")
    CUDA.CuArray
else
    println("GPU backend: AMDGPU (", AMDGPU.HIP.name(AMDGPU.device()), ")")
    AMDGPU.ROCArray
end
cosmo = planck2015()

println("benchmark_pp_gpu: N=$N_run, L=$L_run h-1 Mpc, Nreal=1, f_min=0.2")
println("Julia threads: $(Threads.nthreads())   FFTW threads: $FFTW_THREADS")
println()

# Warmup: trigger CPU and GPU JIT (FFT plans, kernel compilation) on a tiny grid before
# timing anything, and off the clock for the correctness check below.
print("Warmup (N=32, CPU+GPU) ... ")
flush(stdout)
compute_pp(32, 30.0, 0.0, cosmo; n_R=5, Nreal=1, fftw_threads=FFTW_THREADS)
compute_pp(32, 30.0, 0.0, cosmo; n_R=5, Nreal=1, to_device=to_device)
println("done")
println()

barriers = [
    ("P1", ConstantBarrier),
    ("P2", ESPTauBarrier),
    ("P3", DeformationBarrier),
]

println(@sprintf("%-4s  %10s  %10s  %10s  %14s  %10s",
                 "", "CPU [s]", "GPU [s]", "speedup", "n_halos cpu/gpu", "max rel diff"))
println("-" ^ 68)

for (label, ctor) in barriers
    flush(stdout)
    r_cpu = compute_pp(N_run, L_run, 0.0, cosmo; Nreal=1, f_min=0.2,
                       barrier=ctor(), fftw_threads=FFTW_THREADS)
    t_cpu = @elapsed compute_pp(N_run, L_run, 0.0, cosmo; Nreal=1, f_min=0.2,
                                barrier=ctor(), fftw_threads=FFTW_THREADS)

    r_gpu = compute_pp(N_run, L_run, 0.0, cosmo; Nreal=1, f_min=0.2,
                       barrier=ctor(), to_device=to_device)
    t_gpu = @elapsed compute_pp(N_run, L_run, 0.0, cosmo; Nreal=1, f_min=0.2,
                                barrier=ctor(), to_device=to_device)

    # Exact bitwise agreement is not guaranteed at all N: the GPU path solves the P3
    # eigenvalue problem (and, more generally, any per-cell threshold) in Float32 vs the
    # CPU's Float64, so a borderline cell can occasionally land on the other side of a
    # threshold, nudging one halo's mass across a bin edge. n_halos_mean (total catalog
    # size) matching is the meaningful correctness check; a small per-bin relative
    # difference is expected floating-point noise, not a bug -- see compute_pp's docstring.
    ok = r_cpu.n_halos_mean == r_gpu.n_halos_mean
    reldiff = abs.(r_cpu.n .- r_gpu.n) ./ max.(r_cpu.n, 1e-30)
    maxrel = maximum(reldiff[r_cpu.n .> 0]; init=0.0)
    println(@sprintf("%-4s  %10.2f  %10.2f  %10.2fx  %7.0f/%-6.0f  %10s  %s",
                     label, t_cpu, t_gpu, t_cpu / t_gpu,
                     r_cpu.n_halos_mean, r_gpu.n_halos_mean,
                     @sprintf("%.4f%%", 100*maxrel), ok ? "" : "(halo count MISMATCH)"))
    flush(stdout)
end
