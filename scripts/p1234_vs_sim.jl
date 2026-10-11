# scripts/p1234_vs_sim.jl
# Methods P1-P4 against the simulated Gaussian mass functions, all four computed at identical
# settings (same box, seed, filter count, single realization) so only the barrier differs:
#
#   P1  ConstantBarrier     spherical collapse, delta_c(z)
#   P2  ESPTauBarrier       + trace-free shear term  [first run with the 2026-10-11 D(z) fix]
#   P3  DeformationBarrier  Sandvik asphericity polynomial
#   P4  ODETableBarrier     BM96 ODE-table fit, t_e2_fit
#
# Usage: JULIA_NUM_THREADS=16 julia --project=. scripts/p1234_vs_sim.jl [out.h5]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "p1234_vs_sim.h5")
mkpath(dirname(outfile))

const N_RUN = parse(Int, get(ENV, "FRMF_P_N", "512"))
const L_RUN = parse(Float64, get(ENV, "FRMF_P_L", "100.0"))
const SEED  = parse(Int, get(ENV, "FRMF_P_SEED", "1"))
const N_R   = parse(Int, get(ENV, "FRMF_P_NR", "30"))
const ZS    = [4.99898, 0.0]
const METHODS = [("P1", () -> ConstantBarrier()),
                 ("P2", () -> ESPTauBarrier(0.5)),
                 ("P3", () -> DeformationBarrier(1.0)),
                 ("P4", () -> ODETableBarrier(1.0))]

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)
@printf("P1-P4 vs simulations: N=%d L=%.0f seed=%d n_R=%d, threads=%d\n\n",
        N_RUN, L_RUN, SEED, N_R, Threads.nthreads()); flush(stdout)

dh, norm, _ = generate_field(N_RUN, L_RUN, A, cosmo; seed=SEED)
cached = (a,b,c,d; seed=0, anti=false) -> (dh, norm, nothing)

# wrapped in a function: assigning M_out inside a top-level `for` hits Julia's soft scope
function run_all()
    n_out = fill(NaN, length(METHODS), length(ZS), N_R)
    M_out = Float64[]
    for (im,(tag,mk)) in enumerate(METHODS), (iz,z) in enumerate(ZS)
        t = @elapsed r = compute_pp(N_RUN, L_RUN, z, cosmo; n_R=N_R, barrier=mk(),
                                    Nreal=1, seed=SEED, generator=cached, fftw_threads=8)
        n_out[im,iz,:] = r.n
        isempty(M_out) && (M_out = r.M)
        @printf("  %-3s z=%.3f  %5.0f s  halos=%.0f\n", tag, z, t, r.n_halos_mean); flush(stdout)
    end
    (n_out, M_out)
end
n_out, M_out = run_all()

h5open(outfile, "w") do f
    f["M"] = M_out; f["z"] = ZS; f["n"] = n_out
    f["method_tags"] = [t for (t,_) in METHODS]
    at = HDF5.attributes(f)
    at["N"]=N_RUN; at["L"]=L_RUN; at["seed"]=SEED; at["n_R"]=N_R
    at["dim_order"] = "n[method, redshift, mass]"
    at["note"] = "single realization; P2 includes the 2026-10-11 stray-D(z) fix"
end
println("\nwrote $outfile"); println("P1234_DONE")
