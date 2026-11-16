# scripts/compare_e_e2_p3_p4.jl
# Sanity check: Method E (DeformationBarrier) vs E2 (ODETableBarrier) vs P3
# (compute_pp+DeformationBarrier) vs P4 (compute_pp+ODETableBarrier), Gaussian ICs.
# E2/P4 use the t_e2_fit closed-form fit to the BM96 ODE table instead of the Sandvik
# polynomial used by E/P3 -- this checks the new fit-based barrier reproduces the
# Sandvik-based one closely (both are supposed to approximate the same ellipsoidal-collapse
# physics; see CLAUDE.md's EllipsoidalCollapse row, Sec 12.7).
#
# Usage (from repo root):
#   JULIA_NUM_THREADS=8 julia --project=. scripts/compare_e_e2_p3_p4.jl
#
# Runs Method E/E2 (compute_frmf shoreline) and P3/P4 (compute_pp peak-patch) on GPU via
# AMDGPU/CUDA (see CLAUDE.md "GPU Acceleration"), L=200 h-1 Mpc, N=512, z=0, Nreal=3
# unpaired realizations. Saves results to results/compare_e_e2_p3_p4.h5.

using Printf
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF, HDF5

const FFTW_THREADS = parse(Int, get(ENV, "FFTW_NUM_THREADS", "1"))
N_run = 512
L_run = 200.0
z_run = 0.0
Nreal = 3
seed = 1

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
      "AMDGPU.jl) in the global Julia environment.")

to_device = if gpu_backend == :cuda
    println("GPU backend: CUDA (", CUDA.name(CUDA.device()), ")")
    CUDA.CuArray
else
    println("GPU backend: AMDGPU (", AMDGPU.HIP.name(AMDGPU.device()), ")")
    AMDGPU.ROCArray
end
cosmo = planck2015()

# compute_pp's NamedTuple has a different scalar/array field set than compute_frmf's
# (dc, f_min, barrier_name, n_halos_mean are scalars here), so MassFunction.save_frmf_result's
# fixed field-name whitelist doesn't apply -- classify scalar vs array dynamically instead,
# matching Compare_Simulations_PP.ipynb's convention.
function save_pp_result(dest, r::NamedTuple)
    for k in keys(r)
        v = getfield(r, k)
        if v isa AbstractArray
            dest[String(k)] = v
        else
            HDF5.attributes(dest)[String(k)] = v
        end
    end
end

println("compare_e_e2_p3_p4: N=$N_run, L=$L_run h-1 Mpc, z=$z_run, Nreal=$Nreal (unpaired)")
println("Julia threads: $(Threads.nthreads())   FFTW threads: $FFTW_THREADS")
println()

h5open(joinpath(@__DIR__, "..", "results", "compare_e_e2_p3_p4.h5"), "w") do h5file
    println("--- Method E (compute_frmf, DeformationBarrier) ---")
    flush(stdout)
    t = @elapsed r_e = compute_frmf(N_run, L_run, z_run, cosmo; Nreal=Nreal, seed=seed,
                                     barrier=DeformationBarrier(), to_device=to_device,
                                     fftw_threads=FFTW_THREADS)
    println("  done in $(round(t, digits=1)) s")
    save_frmf_result(create_group(h5file, "E"), r_e)

    println("--- Method E2 (compute_frmf, ODETableBarrier) ---")
    flush(stdout)
    t = @elapsed r_e2 = compute_frmf(N_run, L_run, z_run, cosmo; Nreal=Nreal, seed=seed,
                                      barrier=ODETableBarrier(), to_device=to_device,
                                      fftw_threads=FFTW_THREADS)
    println("  done in $(round(t, digits=1)) s")
    save_frmf_result(create_group(h5file, "E2"), r_e2)

    println("--- Method P3 (compute_pp, DeformationBarrier) ---")
    flush(stdout)
    t = @elapsed r_p3 = compute_pp(N_run, L_run, z_run, cosmo; Nreal=Nreal, seed=seed,
                                    barrier=DeformationBarrier(), to_device=to_device,
                                    fftw_threads=FFTW_THREADS)
    println("  done in $(round(t, digits=1)) s, mean halos/realization = $(round(Int, r_p3.n_halos_mean))")
    save_pp_result(create_group(h5file, "P3"), r_p3)

    println("--- Method P4 (compute_pp, ODETableBarrier) ---")
    flush(stdout)
    t = @elapsed r_p4 = compute_pp(N_run, L_run, z_run, cosmo; Nreal=Nreal, seed=seed,
                                    barrier=ODETableBarrier(), to_device=to_device,
                                    fftw_threads=FFTW_THREADS)
    println("  done in $(round(t, digits=1)) s, mean halos/realization = $(round(Int, r_p4.n_halos_mean))")
    save_pp_result(create_group(h5file, "P4"), r_p4)
end
println("saved -> results/compare_e_e2_p3_p4.h5")
