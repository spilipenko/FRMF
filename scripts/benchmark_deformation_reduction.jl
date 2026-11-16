# scripts/benchmark_deformation_reduction.jl
# One-off diagnostic: isolates the cost of (a) the six-FFT Psi_ij tensor computation vs
# (b) the per-cell eigenvalue+polynomial reduction (compute_delta_ell!/compute_delta_ell_e2!),
# each on CPU and GPU, at production scale (N=512). Motivated by two questions:
#   1. compute_shoreline never passes `to_device` to the barrier's `setup!` (unlike compute_pp,
#      which does) -- so DeformationBarrier/ODETableBarrier/ESPTauBarrier's tensor+reduction
#      always run on CPU inside compute_shoreline, regardless of what `to_device` is passed to
#      compute_shoreline itself. Is that CPU cost actually significant at N=512?
#   2. The 2026-08-24 redshift-dependence fix means the reduction (previously computed once
#      per R step and reused for every z) must now be recomputed once per (R,z) pair for
#      DeformationBarrier/ODETableBarrier. sim_compare_e2.jl runs compute_shoreline with an
#      8-element z vector -- how much does that multiply the wall time by?
#
# Usage (remote GPU machine):
#   JULIA_NUM_THREADS=16 julia --project=. scripts/benchmark_deformation_reduction.jl

include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

gpu_backend = :none
try
    @eval using AMDGPU
    global gpu_backend
    AMDGPU.functional() && (gpu_backend = :amdgpu)
catch
end
to_device = gpu_backend == :amdgpu ? AMDGPU.ROCArray : identity
if gpu_backend == :amdgpu
    println("GPU backend: AMDGPU (", AMDGPU.HIP.name(AMDGPU.device()), ")")
else
    println("No GPU backend found -- CPU-only benchmark")
end
println("Julia threads: ", Threads.nthreads())

cosmo = planck2015()
N, L = 512, 500.0
A = normalize_amplitude(cosmo)
dh_cpu, norm, k_cpu = generate_field(N, L, A, cosmo; seed=1)
R = 20.0   # mid-range smoothing scale, typical of the n_R=30 grid used in production
sigma_arr = [sigma_R(R, A, cosmo)]

println("\n=== DeformationBarrier (Method E / Sandvik) ===")
for (label, dev) in (("CPU", identity), gpu_backend == :amdgpu ? ("GPU", to_device) : (nothing, nothing))
    label === nothing && continue
    b = DeformationBarrier()
    setup!(b, N, L, sigma_arr; to_device=dev)
    field = dev(dh_cpu)
    kmag  = dev(k_cpu)
    compute_step!(b, field, kmag, norm, 1, sigma_arr, R)   # warm up / precompile
    compute_threshold!(b, 1, sigma_arr, R, 1.0)
    dev === to_device && gpu_backend == :amdgpu && AMDGPU.synchronize()

    t_tensor = @elapsed begin
        compute_step!(b, field, kmag, norm, 1, sigma_arr, R)
        dev === to_device && gpu_backend == :amdgpu && AMDGPU.synchronize()
    end
    t_reduce = @elapsed begin
        compute_threshold!(b, 1, sigma_arr, R, 0.7)
        dev === to_device && gpu_backend == :amdgpu && AMDGPU.synchronize()
    end
    println("  [$label] tensor (6 FFTs): $(round(t_tensor*1000, digits=1)) ms   " *
            "reduction (eigen+poly): $(round(t_reduce*1000, digits=1)) ms   " *
            "reduction fraction: $(round(100*t_reduce/(t_tensor+t_reduce), digits=1))%")
end

println("\n=== ODETableBarrier (Method E2 / T_fit) ===")
for (label, dev) in (("CPU", identity), gpu_backend == :amdgpu ? ("GPU", to_device) : (nothing, nothing))
    label === nothing && continue
    b = ODETableBarrier()
    setup!(b, N, L, sigma_arr; to_device=dev)
    field = dev(dh_cpu)
    kmag  = dev(k_cpu)
    compute_step!(b, field, kmag, norm, 1, sigma_arr, R)
    compute_threshold!(b, 1, sigma_arr, R, 1.0)
    dev === to_device && gpu_backend == :amdgpu && AMDGPU.synchronize()

    t_tensor = @elapsed begin
        compute_step!(b, field, kmag, norm, 1, sigma_arr, R)
        dev === to_device && gpu_backend == :amdgpu && AMDGPU.synchronize()
    end
    t_reduce = @elapsed begin
        compute_threshold!(b, 1, sigma_arr, R, 0.7)
        dev === to_device && gpu_backend == :amdgpu && AMDGPU.synchronize()
    end
    println("  [$label] tensor (6 FFTs): $(round(t_tensor*1000, digits=1)) ms   " *
            "reduction (eigen+T_fit): $(round(t_reduce*1000, digits=1)) ms   " *
            "reduction fraction: $(round(100*t_reduce/(t_tensor+t_reduce), digits=1))%")
end

println("\n=== Extrapolation to a full sim_compare_e2.jl-style run ===")
println("n_R=30, n_z=8 (as used by scripts/sim_compare_e2.jl), CPU-only (compute_shoreline never")
println("forwards to_device to the barrier -- see docstring note in this script's header).")
println("Reduction now runs once per (R,z) pair instead of once per R after the redshift fix.")
