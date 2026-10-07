# scripts/rebuild_frmf_full.jl
# Full rebuild of results/frmf_stahl_full.h5 and results/frmf_baldi_full.h5 with the
# 2026-08-24 fixes: (1) DeformationBarrier/ODETableBarrier's redshift dependence (Dz
# folded into the nonlinear reduction, not applied as a uniform 1/D(z) divisor -- see
# FRMF_project.md Sec 3.4/3.6), and (2) compute_frmf now forwards to_device to the
# barrier's setup!, so this reduction runs on GPU instead of CPU-only.
#
# Supersedes scripts/sim_compare_e2.jl for this rebuild: that script only ever *extended*
# an existing frmf_*_full.h5 with the odetable_orig/odetable_mod groups, assuming
# constant/ST/diffusing/deformation_orig/deformation_mod already existed and were correct.
# They are not (deformation_orig/deformation_mod share the same redshift-dependence bug),
# so this script recomputes all seven barrier groups from scratch, matching
# notebooks/Compare_Simulations.ipynb's cells 15/17/28 exactly (same barrier list, N=512,
# Nreal=3 paired, seed=1, all 8 snapshots) but with to_device=ROCArray/CuArray throughout.
#
# Usage (remote GPU machine):
#   JULIA_NUM_THREADS=16 FFTW_NUM_THREADS=8 julia --project=. scripts/rebuild_frmf_full.jl

include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF, HDF5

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

resultsdir = joinpath(@__DIR__, "..", "results")
N_run = 512
Nreal = 3
seed = 1
FFTW_THREADS = parse(Int, get(ENV, "FFTW_NUM_THREADS", "1"))

barrier_labels = ["constant", "ST", "diffusing", "deformation_orig", "deformation_mod",
                   "odetable_orig", "odetable_mod"]
barrier_constructors = [ConstantBarrier, STBarrier, DiffusingBarrier,
                         () -> DeformationBarrier(1.0), () -> DeformationBarrier(0.84),
                         () -> ODETableBarrier(1.0), () -> ODETableBarrier(0.84)]

# Back up any existing (stale, pre-fix) file rather than silently clobbering it.
function backup_if_exists(path)
    if isfile(path)
        bak = path * ".prefix_bak"
        cp(path, bak; force=true)
        println("backed up existing $(basename(path)) -> $(basename(bak))")
    end
end

function run_box(h5path, z_arr, L_run, gen_gauss, gen_v2, gen_v3, v2_label, v3_label)
    backup_if_exists(h5path)
    h5open(h5path, "w") do h5file
        for (ctor, label) in zip(barrier_constructors, barrier_labels)
            println("--- barrier: $label ---")
            flush(stdout)
            t = @elapsed begin
                r_gauss = compute_frmf(N_run, L_run, z_arr, cosmo; n_R=30, Nreal=Nreal, paired=true,
                                        seed=seed, barrier=ctor(), fftw_threads=FFTW_THREADS, to_device=to_device)
                r_v2 = compute_frmf(N_run, L_run, z_arr, cosmo; n_R=30, Nreal=Nreal, paired=true,
                                     seed=seed, barrier=ctor(), generator=gen_v2, fftw_threads=FFTW_THREADS, to_device=to_device)
                r_v3 = compute_frmf(N_run, L_run, z_arr, cosmo; n_R=30, Nreal=Nreal, paired=true,
                                     seed=seed, barrier=ctor(), generator=gen_v3, fftw_threads=FFTW_THREADS, to_device=to_device)
            end
            println("  done in $(round(t, digits=1)) s")
            save_frmf_result(create_group(h5file, "$label/gaussian"), r_gauss)
            save_frmf_result(create_group(h5file, "$label/$v2_label"), r_v2)
            save_frmf_result(create_group(h5file, "$label/$v3_label"), r_v3)
        end
    end
    println("saved -> $h5path")
end

z_arr, L_stahl = h5open(joinpath(resultsdir, "sim_mf.h5"), "r") do f
    read(f["stahl_gaussian"]["z"]), read(HDF5.attributes(f["stahl_gaussian"])["L"])
end
println("z_arr = ", z_arr, "  L_stahl = ", L_stahl)

F_m300 = make_fnl_step(-300.0)
gen_m300 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_m300; seed=seed, anti=anti)
F_m600 = make_fnl_step(-600.0)
gen_m600 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_m600; seed=seed, anti=anti)

println("\n===== Stahl et al. box (L=$L_stahl) =====")
run_box(joinpath(resultsdir, "frmf_stahl_full.h5"), z_arr, L_stahl,
        generate_field, gen_m300, gen_m600, "m300", "m600")

L_baldi = h5open(f -> read(HDF5.attributes(f["baldi_gaussian"])["L"]), joinpath(resultsdir, "sim_mf.h5"), "r")
F_p1e4 = make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05)
gen_p1e4 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_p1e4; seed=seed, anti=anti)
F_m1e4 = make_fnl_tanh(-1e4, -10.0, cosmo; k0_Mpc=0.05)
gen_m1e4 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_m1e4; seed=seed, anti=anti)

println("\n===== Baldi et al. box (L=$L_baldi) =====")
run_box(joinpath(resultsdir, "frmf_baldi_full.h5"), z_arr, L_baldi,
        generate_field, gen_p1e4, gen_m1e4, "p1e4", "m1e4")

println("\nrebuild_frmf_full.jl: done")
