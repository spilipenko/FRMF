# scripts/rebuild_pp_full.jl
# Full rebuild of results/pp_stahl_full.h5 and results/pp_baldi_full.h5 with the
# 2026-08-24 redshift-dependence fix for ESPTauBarrier/DeformationBarrier/ODETableBarrier
# (P2/P3/P4).
#
# Supersedes scripts/sim_compare_p3_p4.jl for this rebuild: that script only ever
# *extended* an existing pp_*_full.h5 with the P3/P4 groups, assuming P1/P2 already
# existed and were correct. P2 (ESPTauBarrier) shares the same redshift-dependence bug, so
# this script recomputes all four P1-P4 groups from scratch, matching
# notebooks/Compare_Simulations_PP.ipynb's cells 11/13/24 exactly (same barrier list,
# N=512, Nreal=3 unpaired, seed=1, snapnum in [8, 12]) but with to_device=ROCArray/CuArray
# throughout (the original notebook run had no to_device at all for P1/P2 -- CPU-only).
#
# Usage (remote GPU machine):
#   JULIA_NUM_THREADS=16 FFTW_NUM_THREADS=8 julia --project=. scripts/rebuild_pp_full.jl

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
snap_ids = [5, 6, 7, 8, 9, 10, 11, 12]
snapnums = [8, 12]

pp_labels = ["P1", "P2", "P3", "P4"]
pp_barrier_ctors = Dict("P1" => ConstantBarrier, "P2" => ESPTauBarrier,
                         "P3" => DeformationBarrier, "P4" => ODETableBarrier)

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

function backup_if_exists(path)
    if isfile(path)
        bak = path * ".prefix_bak"
        cp(path, bak; force=true)
        println("backed up existing $(basename(path)) -> $(basename(bak))")
    end
end

function run_box(h5path, z_arr, L_run, variant_generators)
    backup_if_exists(h5path)
    h5open(h5path, "w") do h5file
        for plabel in pp_labels, (vlabel, gen) in variant_generators, snapnum in snapnums
            iz = findfirst(==(snapnum), snap_ids)
            z_sel = z_arr[iz]
            println("--- $plabel, $vlabel, snap$snapnum (z=$(round(z_sel, digits=2))) ---")
            flush(stdout)
            t = @elapsed r = compute_pp(N_run, L_run, z_sel, cosmo; Nreal=Nreal, seed=seed,
                                        generator=gen, barrier=pp_barrier_ctors[plabel](),
                                        fftw_threads=FFTW_THREADS, to_device=to_device)
            println("  done in $(round(t, digits=1)) s, mean halos/realization = $(round(Int, r.n_halos_mean))")
            save_pp_result(create_group(h5file, "$plabel/$vlabel/snap$snapnum"), r)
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
variant_generators_stahl = [("gaussian", generate_field), ("m300", gen_m300), ("m600", gen_m600)]

println("\n===== Stahl et al. box (L=$L_stahl) =====")
run_box(joinpath(resultsdir, "pp_stahl_full.h5"), z_arr, L_stahl, variant_generators_stahl)

L_baldi = h5open(f -> read(HDF5.attributes(f["baldi_gaussian"])["L"]), joinpath(resultsdir, "sim_mf.h5"), "r")
F_p1e4 = make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05)
gen_p1e4 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_p1e4; seed=seed, anti=anti)
F_m1e4 = make_fnl_tanh(-1e4, -10.0, cosmo; k0_Mpc=0.05)
gen_m1e4 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_m1e4; seed=seed, anti=anti)
variant_generators_baldi = [("gaussian", generate_field), ("p1e4", gen_p1e4), ("m1e4", gen_m1e4)]

println("\n===== Baldi et al. box (L=$L_baldi) =====")
run_box(joinpath(resultsdir, "pp_baldi_full.h5"), z_arr, L_baldi, variant_generators_baldi)

println("\nrebuild_pp_full.jl: done")
