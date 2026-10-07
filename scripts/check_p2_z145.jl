# scripts/check_p2_z145.jl
# One-off diagnostic: Method P2 (ESPTauBarrier), single Gaussian-IC realization, at the
# Stahl et al. snap8 redshift (z=1.4518), compared against the Rockstar simulation MF
# already binned in results/sim_mf.h5 ("stahl_gaussian" group). Checks whether the
# 2026-08-24 redshift-dependence fix (Dz folded into the nonlinear barrier reduction
# instead of dividing the whole threshold array) resolves the ~3x undershoot seen at
# z=1.45 for shear-based barriers before the fix.
#
# Usage (remote GPU machine):
#   julia --project=. scripts/check_p2_z145.jl

include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF, HDF5

gpu_backend = :none
try
    @eval using AMDGPU
    global gpu_backend
    AMDGPU.functional() && (gpu_backend = :amdgpu)
catch
end
if gpu_backend == :none
    try
        @eval using CUDA
        global gpu_backend
        CUDA.functional() && (gpu_backend = :cuda)
    catch
    end
end
gpu_backend == :none && error("No functional GPU package found (tried AMDGPU.jl, CUDA.jl).")

to_device = if gpu_backend == :amdgpu
    println("GPU backend: AMDGPU (", AMDGPU.HIP.name(AMDGPU.device()), ")")
    AMDGPU.ROCArray
else
    println("GPU backend: CUDA (", CUDA.name(CUDA.device()), ")")
    CUDA.CuArray
end

cosmo = planck2015()

resultsdir = joinpath(@__DIR__, "..", "results")
z_arr, M_sim, n_sim, L_stahl = h5open(joinpath(resultsdir, "sim_mf.h5"), "r") do f
    g = f["stahl_gaussian"]
    read(g["z"]), read(g["M"]), read(g["n"]), read(HDF5.attributes(g)["L"])
end
iz = 4   # snap8 -> z = 1.4518 (matches scripts/sim_compare_p3_p4.jl's snap_ids/snapnums mapping)
z_run = z_arr[iz]
println("z_run = ", z_run, "  (snap8, Stahl box L=", L_stahl, ")")

N_run = 512
r = compute_pp(N_run, L_stahl, z_run, cosmo; n_R=30, seed=1, Nreal=1, f_min=0.2,
                generator=generate_field, barrier=ESPTauBarrier(), to_device=to_device,
                fftw_threads=parse(Int, get(ENV, "FFTW_NUM_THREADS", "1")))

println("n_halos_mean = ", r.n_halos_mean)
@assert r.M ≈ M_sim "FRMF and sim_mf.h5 mass grids do not match -- cannot compare bin-by-bin"

println()
println(rpad("M [Msun/h]", 14), rpad("n_P2(fixed)", 14), rpad("n_sim(z=1.45)", 16), "ratio P2/sim")
for i in eachindex(r.M)
    nsim = n_sim[i, iz]
    ratio = r.n[i] > 0 && nsim > 0 ? r.n[i] / nsim : NaN
    println(rpad(string(round(r.M[i], sigdigits=3)), 14),
            rpad(string(round(r.n[i], sigdigits=4)), 14),
            rpad(string(round(nsim, sigdigits=4)), 16),
            round(ratio, digits=3))
end

h5open(joinpath(resultsdir, "check_p2_z145.h5"), "w") do f
    f["M"] = r.M
    f["n_P2_fixed"] = r.n
    f["n_sim"] = n_sim[:, iz]
    HDF5.attributes(f)["z"] = z_run
    HDF5.attributes(f)["n_halos_mean"] = r.n_halos_mean
end
println("saved -> results/check_p2_z145.h5")
