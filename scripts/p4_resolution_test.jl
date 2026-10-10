# scripts/p4_resolution_test.jl
# Is Method P4's apparent redshift drift actually a RESOLUTION effect?
#
# At fixed nu, a higher redshift corresponds to a lower halo mass, and the grid is fixed --
# so in the f(nu) collapse test the high-z side always sits near the few-cell floor
# (~110 cells) while the low-z side is resolved by thousands. Redshift and cells-per-halo
# are therefore locked together and cannot be separated at a single N.
#
# This run breaks the degeneracy: the same box and the same redshifts at N=1024 instead of
# N=512, i.e. 8x more cells per halo at fixed mass. If the N=512 deficit at the few-cell end
# vanishes at N=1024, the drift is resolution, not redshift.
#
# Usage: JULIA_NUM_THREADS=8 FFTW_NUM_THREADS=8 julia --project=. scripts/p4_resolution_test.jl [out.h5]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "p4_resolution_N1024.h5")
mkpath(dirname(outfile))

const L_RUN = 100.0
const N_RUN = parse(Int, get(ENV, "FRMF_RES_N", "1024"))
const NREAL = parse(Int, get(ENV, "FRMF_RES_NREAL", "3"))
const N_R   = 30
const ZS    = [4.99898, 2.99992, 1.49935, 0.0]      # the simulation snapshot redshifts

gpu = :none
try; @eval using AMDGPU; global gpu; AMDGPU.functional() && (gpu = :amdgpu); catch; end
to_device = gpu == :amdgpu ? AMDGPU.ROCArray : identity
reclaim!() = gpu == :amdgpu ? AMDGPU.reclaim() : nothing
const FFTW_THREADS = parse(Int, get(ENV, "FFTW_NUM_THREADS", "8"))

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)
cell = L_RUN/N_RUN
M_grid = mass_from_R.(exp.(range(log(3cell), log(L_RUN/4), length=N_R)), Ref(cosmo))
@printf("P4 resolution test: N=%d, L=%.0f, %d realizations, device=%s\n", N_RUN, L_RUN, NREAL, gpu)
@printf("  mass per cell = %.4e; M grid %.3e .. %.3e (M[1] = %.0f cells)\n\n",
        rho_bar_m(cosmo)*cell^3, M_grid[1], M_grid[end], M_grid[1]/(rho_bar_m(cosmo)*cell^3))
flush(stdout)

n_out = fill(NaN, NREAL, length(ZS), N_R)
for r in 1:NREAL
    dh, nf, _ = generate_field(N_RUN, L_RUN, A, cosmo; seed = r)
    cached = (N,L,Aa,c; seed=0, anti=false) -> (dh, nf, nothing)
    for (iz, z) in enumerate(ZS)
        t = @elapsed res = compute_pp(N_RUN, L_RUN, z, cosmo; n_R=N_R,
                barrier=ODETableBarrier(1.0), Nreal=1, seed=r,
                generator=cached, fftw_threads=FFTW_THREADS, to_device=to_device)
        n_out[r, iz, :] = res.n
        @printf("  r%d z=%.3f  %.0f s  halos=%.0f\n", r, z, t, res.n_halos_mean); flush(stdout)
        GC.gc(); GC.gc(); reclaim!()
    end
    dh = nothing; GC.gc()
end

h5open(outfile, "w") do f
    f["M"] = M_grid; f["z"] = ZS; f["n"] = n_out; f["seeds"] = collect(1:NREAL)
    at = HDF5.attributes(f)
    at["N"] = N_RUN; at["L"] = L_RUN; at["n_R"] = N_R; at["method"] = "P4"
    at["mass_per_cell"] = rho_bar_m(cosmo)*cell^3
    at["dim_order"] = "n[realization, redshift, mass]"
end
println("\nwrote $outfile"); println("RESTEST_DONE")
