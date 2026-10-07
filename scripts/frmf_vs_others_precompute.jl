# scripts/frmf_vs_others_precompute.jl
# Precompute for notebooks/FRMF_vs_others.ipynb: Method P4 (peak-patch + ODETableBarrier),
# 3 paired realizations, at snapnum 8 (z~1.45) and snapnum 12 (z=0), for three PNG models:
# Stahl et al. fNL step -600, Baldi et al. tanh +1e4, Baldi et al. tanh -1e4 -- plus the
# matched-seed Gaussian denominator needed for each box/redshift. Saves to
# results/frmf_vs_others.h5.
#
# Usage (remote GPU machine):
#   JULIA_NUM_THREADS=16 FFTW_NUM_THREADS=8 julia --project=. scripts/frmf_vs_others_precompute.jl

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
Nreal = 3   # pairs (paired=true -> 6 field evaluations per (box, variant, snap) call)
seed = 1
FFTW_THREADS = parse(Int, get(ENV, "FFTW_NUM_THREADS", "1"))
snap_ids = [5, 6, 7, 8, 9, 10, 11, 12]
snapnums = [8, 12]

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

z_arr, L_stahl = h5open(joinpath(resultsdir, "sim_mf.h5"), "r") do f
    read(f["stahl_gaussian"]["z"]), read(HDF5.attributes(f["stahl_gaussian"])["L"])
end
L_baldi = h5open(f -> read(HDF5.attributes(f["baldi_gaussian"])["L"]), joinpath(resultsdir, "sim_mf.h5"), "r")
println("z_arr = ", z_arr, "  L_stahl = ", L_stahl, "  L_baldi = ", L_baldi)

F_m600   = make_fnl_step(-600.0)
gen_m600 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_m600; seed=seed, anti=anti)
F_p1e4   = make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05)
gen_p1e4 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_p1e4; seed=seed, anti=anti)
F_m1e4   = make_fnl_tanh(-1e4, -10.0, cosmo; k0_Mpc=0.05)
gen_m1e4 = (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F_m1e4; seed=seed, anti=anti)

# (box label, L, [(variant label, generator), ...]) -- "gaussian" is computed once per
# box/snap and reused as the matched-seed denominator for every NG variant in that box.
boxes = [
    ("stahl", L_stahl, [("gaussian", generate_field), ("m600", gen_m600)]),
    ("baldi", L_baldi, [("gaussian", generate_field), ("p1e4", gen_p1e4), ("m1e4", gen_m1e4)]),
]

outpath = joinpath(resultsdir, "frmf_vs_others.h5")
if isfile(outpath)
    bak = outpath * ".bak"
    cp(outpath, bak; force=true)
    println("backed up existing frmf_vs_others.h5 -> $(basename(bak))")
end

h5open(outpath, "w") do h5file
    for (box, L_run, variants) in boxes
        for (vlabel, gen) in variants, snapnum in snapnums
            iz = findfirst(==(snapnum), snap_ids)
            z_sel = z_arr[iz]
            println("--- $box, $vlabel, snap$snapnum (z=$(round(z_sel, digits=3))) ---")
            flush(stdout)
            t = @elapsed r = compute_pp(N_run, L_run, z_sel, cosmo; Nreal=Nreal, seed=seed,
                                        paired=true, generator=gen, barrier=ODETableBarrier(),
                                        f_min=0.2, fftw_threads=FFTW_THREADS, to_device=to_device)
            println("  done in $(round(t, digits=1)) s, mean halos/realization = $(round(Int, r.n_halos_mean))")
            save_pp_result(create_group(h5file, "$box/$vlabel/snap$snapnum"), r)
        end
    end
end
println("saved -> $outpath")
