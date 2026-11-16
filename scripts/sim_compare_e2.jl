# scripts/sim_compare_e2.jl
# Extends results/frmf_stahl_full.h5 and results/frmf_baldi_full.h5 (produced by
# notebooks/Compare_Simulations.ipynb) with two new Method E2 (ODETableBarrier) groups,
# "odetable_orig" (factor=1.0) and "odetable_mod" (factor=0.84), alongside the existing
# constant/ST/diffusing/deformation_orig/deformation_mod groups -- same setup as those
# (N=512, Nreal=3 paired, seed=1, all 8 snapshots' redshifts, GPU).
#
# Usage (from repo root, on the GPU machine):
#   JULIA_NUM_THREADS=16 FFTW_NUM_THREADS=8 julia --project=. scripts/sim_compare_e2.jl
#
# Requires results/frmf_stahl_full.h5, results/frmf_baldi_full.h5 and results/sim_mf.h5
# to already exist (produced by Compare_Simulations.ipynb's precompute cells) -- opens
# the two frmf_*_full.h5 files in read-write mode and only adds the two new groups,
# leaving the existing barrier groups untouched.

include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF, HDF5

const FFTW_THREADS = parse(Int, get(ENV, "FFTW_NUM_THREADS", "1"))
N_run = 512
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
gpu_backend == :none && error("No functional GPU package found (tried CUDA.jl, AMDGPU.jl).")

to_device = if gpu_backend == :cuda
    println("GPU backend: CUDA (", CUDA.name(CUDA.device()), ")")
    CUDA.CuArray
else
    println("GPU backend: AMDGPU (", AMDGPU.HIP.name(AMDGPU.device()), ")")
    AMDGPU.ROCArray
end
cosmo = planck2015()

barrier_constructors = [() -> ODETableBarrier(1.0), () -> ODETableBarrier(0.84)]
barrier_labels = ["odetable_orig", "odetable_mod"]

resultsdir = joinpath(@__DIR__, "..", "results")

z_arr = h5open(joinpath(resultsdir, "sim_mf.h5"), "r") do f
    read(f["stahl_gaussian"]["z"])
end
println("z_arr: ", z_arr)

# --- Stahl et al. (fNL step model) ---
L_stahl = h5open(f -> read(HDF5.attributes(f["stahl_gaussian"])["L"]), joinpath(resultsdir, "sim_mf.h5"), "r")
F_m300 = make_fnl_step(-300.0)
gen_m300 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_m300; seed=seed, anti=anti)
F_m600 = make_fnl_step(-600.0)
gen_m600 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_m600; seed=seed, anti=anti)

h5open(joinpath(resultsdir, "frmf_stahl_full.h5"), "r+") do h5file
    for (ctor, label) in zip(barrier_constructors, barrier_labels)
        println("--- stahl, barrier: $label ---")
        flush(stdout)
        t = @elapsed begin
            r_gauss = compute_frmf(N_run, L_stahl, z_arr, cosmo; n_R=30, Nreal=Nreal, paired=true, seed=seed, barrier=ctor(), to_device=to_device, fftw_threads=FFTW_THREADS)
            r_m300  = compute_frmf(N_run, L_stahl, z_arr, cosmo; n_R=30, Nreal=Nreal, paired=true, seed=seed, barrier=ctor(), generator=gen_m300, to_device=to_device, fftw_threads=FFTW_THREADS)
            r_m600  = compute_frmf(N_run, L_stahl, z_arr, cosmo; n_R=30, Nreal=Nreal, paired=true, seed=seed, barrier=ctor(), generator=gen_m600, to_device=to_device, fftw_threads=FFTW_THREADS)
        end
        save_frmf_result(create_group(h5file, "$label/gaussian"), r_gauss)
        save_frmf_result(create_group(h5file, "$label/m300"),     r_m300)
        save_frmf_result(create_group(h5file, "$label/m600"),     r_m600)
        println("  done in $(round(t, digits=1)) s")
    end
end
println("saved -> results/frmf_stahl_full.h5 (added ", join(barrier_labels, ", "), ")")

# --- Baldi et al. (tanh running-fNL model) ---
L_baldi = h5open(f -> read(HDF5.attributes(f["baldi_gaussian"])["L"]), joinpath(resultsdir, "sim_mf.h5"), "r")
F_p1e4 = make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05)
gen_p1e4 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_p1e4; seed=seed, anti=anti)
F_m1e4 = make_fnl_tanh(-1e4, -10.0, cosmo; k0_Mpc=0.05)
gen_m1e4 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_m1e4; seed=seed, anti=anti)

h5open(joinpath(resultsdir, "frmf_baldi_full.h5"), "r+") do h5file
    for (ctor, label) in zip(barrier_constructors, barrier_labels)
        println("--- baldi, barrier: $label ---")
        flush(stdout)
        t = @elapsed begin
            r_gauss = compute_frmf(N_run, L_baldi, z_arr, cosmo; n_R=30, Nreal=Nreal, paired=true, seed=seed, barrier=ctor(), to_device=to_device, fftw_threads=FFTW_THREADS)
            r_p1e4  = compute_frmf(N_run, L_baldi, z_arr, cosmo; n_R=30, Nreal=Nreal, paired=true, seed=seed, barrier=ctor(), generator=gen_p1e4, to_device=to_device, fftw_threads=FFTW_THREADS)
            r_m1e4  = compute_frmf(N_run, L_baldi, z_arr, cosmo; n_R=30, Nreal=Nreal, paired=true, seed=seed, barrier=ctor(), generator=gen_m1e4, to_device=to_device, fftw_threads=FFTW_THREADS)
        end
        save_frmf_result(create_group(h5file, "$label/gaussian"), r_gauss)
        save_frmf_result(create_group(h5file, "$label/p1e4"),     r_p1e4)
        save_frmf_result(create_group(h5file, "$label/m1e4"),     r_m1e4)
        println("  done in $(round(t, digits=1)) s")
    end
end
println("saved -> results/frmf_baldi_full.h5 (added ", join(barrier_labels, ", "), ")")
