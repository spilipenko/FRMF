# scripts/sim_compare_p3_p4.jl
# Extends results/pp_stahl_full.h5 and results/pp_baldi_full.h5 (produced by
# notebooks/Compare_Simulations_PP.ipynb) with two new groups, "P3" (peak-patch +
# DeformationBarrier) and "P4" (peak-patch + ODETableBarrier), alongside the existing
# P1/P2 groups -- same setup as those (N=512, Nreal=3 unpaired, seed=1, snapnum in
# [8, 12], GPU).
#
# Usage (from repo root, on the GPU machine):
#   JULIA_NUM_THREADS=16 FFTW_NUM_THREADS=8 julia --project=. scripts/sim_compare_p3_p4.jl
#
# Requires results/pp_stahl_full.h5, results/pp_baldi_full.h5 and results/sim_mf.h5 to
# already exist (produced by Compare_Simulations_PP.ipynb's precompute cells) -- opens
# the two pp_*_full.h5 files in read-write mode and only adds the two new groups,
# leaving the existing P1/P2 groups untouched.

include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF, HDF5

const FFTW_THREADS = parse(Int, get(ENV, "FFTW_NUM_THREADS", "1"))
N_run = 512
Nreal = 3
seed = 1
snap_ids = [5, 6, 7, 8, 9, 10, 11, 12]
snapnums = [8, 12]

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

# compute_pp's NamedTuple has a different scalar/array field set than compute_frmf's
# (dc, f_min, barrier_name, n_halos_mean are scalars here) -- classify dynamically,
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

pp_labels = ["P3", "P4"]
pp_barrier_ctors = Dict("P3" => () -> DeformationBarrier(), "P4" => () -> ODETableBarrier())

resultsdir = joinpath(@__DIR__, "..", "results")

z_arr = h5open(joinpath(resultsdir, "sim_mf.h5"), "r") do f
    read(f["stahl_gaussian"]["z"])
end
println("z_arr (snapshots $snap_ids): ", z_arr)

# --- Stahl et al. (fNL step model) ---
L_stahl = h5open(f -> read(HDF5.attributes(f["stahl_gaussian"])["L"]), joinpath(resultsdir, "sim_mf.h5"), "r")
F_m300 = make_fnl_step(-300.0)
gen_m300 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_m300; seed=seed, anti=anti)
F_m600 = make_fnl_step(-600.0)
gen_m600 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_m600; seed=seed, anti=anti)
variant_generators_stahl = Dict("gaussian" => generate_field, "m300" => gen_m300, "m600" => gen_m600)

h5open(joinpath(resultsdir, "pp_stahl_full.h5"), "r+") do h5file
    for plabel in pp_labels, vlabel in ["gaussian", "m300", "m600"], snapnum in snapnums
        iz = findfirst(==(snapnum), snap_ids)
        z_sel = z_arr[iz]
        println("--- $plabel, $vlabel, snap$snapnum (z=$(round(z_sel, digits=2))) ---")
        flush(stdout)
        t = @elapsed r = compute_pp(N_run, L_stahl, z_sel, cosmo; Nreal=Nreal, seed=seed,
                                    generator=variant_generators_stahl[vlabel],
                                    barrier=pp_barrier_ctors[plabel](), to_device=to_device,
                                    fftw_threads=FFTW_THREADS)
        println("  done in $(round(t, digits=1)) s, mean halos/realization = $(round(Int, r.n_halos_mean))")
        save_pp_result(create_group(h5file, "$plabel/$vlabel/snap$snapnum"), r)
    end
end
println("saved -> results/pp_stahl_full.h5 (added ", join(pp_labels, ", "), ")")

# --- Baldi et al. (tanh running-fNL model) ---
L_baldi = h5open(f -> read(HDF5.attributes(f["baldi_gaussian"])["L"]), joinpath(resultsdir, "sim_mf.h5"), "r")
F_p1e4 = make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05)
gen_p1e4 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_p1e4; seed=seed, anti=anti)
F_m1e4 = make_fnl_tanh(-1e4, -10.0, cosmo; k0_Mpc=0.05)
gen_m1e4 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_m1e4; seed=seed, anti=anti)
variant_generators_baldi = Dict("gaussian" => generate_field, "p1e4" => gen_p1e4, "m1e4" => gen_m1e4)

h5open(joinpath(resultsdir, "pp_baldi_full.h5"), "r+") do h5file
    for plabel in pp_labels, vlabel in ["gaussian", "p1e4", "m1e4"], snapnum in snapnums
        iz = findfirst(==(snapnum), snap_ids)
        z_sel = z_arr[iz]
        println("--- $plabel, $vlabel, snap$snapnum (z=$(round(z_sel, digits=2))) ---")
        flush(stdout)
        t = @elapsed r = compute_pp(N_run, L_baldi, z_sel, cosmo; Nreal=Nreal, seed=seed,
                                    generator=variant_generators_baldi[vlabel],
                                    barrier=pp_barrier_ctors[plabel](), to_device=to_device,
                                    fftw_threads=FFTW_THREADS)
        println("  done in $(round(t, digits=1)) s, mean halos/realization = $(round(Int, r.n_halos_mean))")
        save_pp_result(create_group(h5file, "$plabel/$vlabel/snap$snapnum"), r)
    end
end
println("saved -> results/pp_baldi_full.h5 (added ", join(pp_labels, ", "), ")")
