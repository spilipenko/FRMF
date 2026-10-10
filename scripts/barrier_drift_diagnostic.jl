# scripts/barrier_drift_diagnostic.jl
# Where does Method P's redshift drift come from: the barrier, or the peak-patch machinery?
#
# The Gaussian audit found that P4's multiplicity function f(nu) loses 13-18% per redshift
# step at fixed nu, while the simulations lose 5-11% and SMT is exactly flat. This run swaps
# the barrier while holding everything else fixed:
#
#   P1  ConstantBarrier    threshold delta_c(z), the simplest possible z handling
#   P2  ESPTauBarrier      adds a trace-free shear term
#   P3  DeformationBarrier Sandvik asphericity polynomial
#   P4  ODETableBarrier    BM96 ODE-table fit (the default method)
#
# If P1 drifts too, the cause is in the peak-patch machinery -- candidate selection, patch
# claiming, exclusion, f_min -- and not in any barrier's redshift handling. If only P3/P4
# drift, it is the deformation-tensor path. That is a clean fork either way, and it also
# produces the P1/P2/P3 curves wanted for the simulation comparison.
#
# Default geometry is N=256, L=50: the SAME cell size (and hence the same mass resolution)
# as the production N=512/L=100 runs, at an eighth of the cost, so it runs on a laptop CPU
# without competing with the simulations for the GPU machine. The smaller box loses
# large-scale power, which shifts n(M) by a z-independent factor -- harmless here, since
# every conclusion is a comparison ACROSS redshift within the same box.
#
# Usage: JULIA_NUM_THREADS=8 julia --project=. scripts/barrier_drift_diagnostic.jl [out.h5]
#   FRMF_DIAG_N / FRMF_DIAG_L / FRMF_DIAG_NREAL override the geometry.

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "barrier_drift.h5")
mkpath(dirname(outfile))

const N_RUN = parse(Int, get(ENV, "FRMF_DIAG_N", "256"))
const L_RUN = parse(Float64, get(ENV, "FRMF_DIAG_L", "50.0"))
const NREAL = parse(Int, get(ENV, "FRMF_DIAG_NREAL", "8"))
const N_R   = 30
const ZS    = [4.99898, 2.99992, 1.49935, 0.0]
const BARRIERS = [("P1", () -> ConstantBarrier()),
                  ("P2", () -> ESPTauBarrier(0.5)),
                  ("P3", () -> DeformationBarrier(1.0)),
                  ("P4", () -> ODETableBarrier(1.0))]

gpu = :none
try; @eval using AMDGPU; global gpu; AMDGPU.functional() && (gpu = :amdgpu); catch; end
if gpu == :none
    try; @eval using CUDA; global gpu; CUDA.functional() && (gpu = :cuda); catch; end
end
to_device = gpu == :amdgpu ? AMDGPU.ROCArray : gpu == :cuda ? CUDA.CuArray : identity
reclaim!() = gpu == :amdgpu ? AMDGPU.reclaim() : gpu == :cuda ? CUDA.reclaim() : nothing
const FFTW_THREADS = parse(Int, get(ENV, "FFTW_NUM_THREADS", "4"))

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)
cell = L_RUN/N_RUN
M_grid = mass_from_R.(exp.(range(log(3cell), log(L_RUN/4), length=N_R)), Ref(cosmo))
@printf("barrier drift diagnostic: N=%d L=%.0f (cell %.4f, same as N=512/L=100: %s)\n",
        N_RUN, L_RUN, cell, isapprox(cell, 100.0/512; rtol=1e-9))
@printf("  %d realizations x %d redshifts x %d barriers = %d passes, device=%s\n",
        NREAL, length(ZS), length(BARRIERS), NREAL*length(ZS)*length(BARRIERS), gpu)
@printf("  M grid %.3e .. %.3e (M[1] = %.0f cells)\n\n",
        M_grid[1], M_grid[end], M_grid[1]/(rho_bar_m(cosmo)*cell^3))
flush(stdout)

n_out = fill(NaN, length(BARRIERS), NREAL, length(ZS), N_R)
for r in 1:NREAL
    dh, nf, _ = generate_field(N_RUN, L_RUN, A, cosmo; seed = r)
    cached = (N,L,Aa,c; seed=0, anti=false) -> (dh, nf, nothing)
    for (ib, (btag, mk)) in enumerate(BARRIERS), (iz, z) in enumerate(ZS)
        t = @elapsed res = compute_pp(N_RUN, L_RUN, z, cosmo; n_R=N_R,
                barrier=mk(), Nreal=1, seed=r, generator=cached,
                fftw_threads=FFTW_THREADS, to_device=to_device)
        n_out[ib, r, iz, :] = res.n
        @printf("  %s r%d z=%.3f  %.0f s  halos=%.0f\n", btag, r, z, t, res.n_halos_mean)
        flush(stdout)
        GC.gc(); reclaim!()
    end
    dh = nothing; GC.gc()
end

h5open(outfile, "w") do f
    f["M"] = M_grid; f["z"] = ZS; f["n"] = n_out
    f["barrier_tags"] = [t for (t,_) in BARRIERS]; f["seeds"] = collect(1:NREAL)
    at = HDF5.attributes(f)
    at["N"] = N_RUN; at["L"] = L_RUN; at["n_R"] = N_R
    at["mass_per_cell"] = rho_bar_m(cosmo)*cell^3
    at["dim_order"] = "n[barrier, realization, redshift, mass]"
end
println("\nwrote $outfile"); println("DIAG_DONE")
