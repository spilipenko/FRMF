# scripts/benchmark_deformation_reduction.jl
# One-off diagnostic: isolates the cost of (a) the six-FFT Psi_ij tensor computation vs
# (b) the per-cell eigenvalue+polynomial reduction (compute_delta_ell!/compute_delta_ell_e2!),
# each on CPU and GPU, at production scale (N=512). Since the redshift-dependence fix, the
# reduction runs once per (R,z) pair (not once per R), so a multi-redshift run multiplies the
# reduction cost by n_z.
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

println("\n=== DeformationBarrier (Sandvik) ===")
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

println("\n=== ODETableBarrier (BM96 ODE table / T_fit) ===")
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

println("\n=== Extrapolation to a full multi-redshift shoreline run ===")
println("n_R=30, n_z=8 (a typical comparison run), CPU-only:")
println("Reduction runs once per (R,z) pair since the redshift-dependence fix.")
