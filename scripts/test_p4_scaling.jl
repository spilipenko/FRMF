# scripts/test_p4_scaling.jl
# Machine-commissioning test: can this host run Method P4 (compute_pp + ODETableBarrier)
# at a given grid size, on GPU if available and on CPU otherwise?
#
# Usage (from repo root):
#   JULIA_NUM_THREADS=8 julia --project=. scripts/test_p4_scaling.jl [N] [device]
#     N        grid size (default 1024)
#     device   "gpu" (default, falls back to CPU if no functional GPU) or "cpu"
#
# Prints wall time and a few halo-catalog diagnostics; writes nothing but the log.

using Printf
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

N_run  = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 1024
devreq = length(ARGS) >= 2 ? lowercase(ARGS[2]) : "gpu"
L_run  = 500.0
z_run  = 0.0

const FFTW_THREADS = parse(Int, get(ENV, "FFTW_NUM_THREADS", "8"))

to_device = identity
dev_label = "cpu"
if devreq == "gpu"
    gpu_backend = :none
    try
        @eval using AMDGPU
        global gpu_backend
        AMDGPU.functional() && (gpu_backend = :amdgpu)
    catch e
        println("AMDGPU.jl load/probe failed: ", sprint(showerror, e))
    end
    if gpu_backend == :none
        try
            @eval using CUDA
            global gpu_backend
            CUDA.functional() && (gpu_backend = :cuda)
        catch
        end
    end
    if gpu_backend == :amdgpu
        println("GPU backend: AMDGPU (", AMDGPU.HIP.name(AMDGPU.device()), ")")
        AMDGPU.versioninfo()
        global to_device = AMDGPU.ROCArray
        global dev_label = "gpu-amdgpu"
    elseif gpu_backend == :cuda
        println("GPU backend: CUDA (", CUDA.name(CUDA.device()), ")")
        global to_device = CUDA.CuArray
        global dev_label = "gpu-cuda"
    else
        println("No functional GPU found -- falling back to CPU.")
    end
end

cosmo = planck2015()
println("test_p4_scaling: N=$N_run, L=$L_run h-1 Mpc, z=$z_run, device=$dev_label")
println("Julia threads: $(Threads.nthreads())   FFTW threads: $FFTW_THREADS")
flush(stdout)

t0 = time()
r = compute_pp(N_run, L_run, z_run, cosmo;
               barrier=ODETableBarrier(1.0),
               Nreal=1, seed=1,
               fftw_threads=FFTW_THREADS,
               to_device=to_device,
               verbose=true, show_progress=false)
elapsed = time() - t0

@printf("\nP4 N=%d on %s: %.1f s (%.2f min)\n", N_run, dev_label, elapsed, elapsed/60)
@printf("halos found (mean per realization): %.1f\n", r.n_halos_mean)
println("\n   M [h-1 Msun]        n [h^3 Mpc^-3 dlnM^-1]")
for i in eachindex(r.M)
    @printf("  %12.4e   %14.6e\n", r.M[i], r.n[i])
end
println("\nTEST_P4_OK")
