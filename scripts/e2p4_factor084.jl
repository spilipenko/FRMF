# scripts/e2p4_factor084.jl
# Methods E2 (shoreline) and P4 (peak-patch) with the rescaled BM96 ODE-table barrier,
# ODETableBarrier(0.84), at z=5 and z=0 for Gaussian and Baldi tanh +1e4 ICs.
#
# The 0.84 rescale is the "mod" variant from notebooks/Compare_Simulations.ipynb, intended to
# compensate the fact that T(u,s) >= 1 always, so any non-spherical barrier can only ever raise
# the threshold above Delta_c and never lower it.
#
# NOTE on what `factor` actually does. It rescales Delta_c everywhere in the per-cell reduction
# (src/GridField.jl `_delta_ell_e2_scalar`), including the normalisation of u and s:
#     B(f) = (f*Delta_c/D) * T(u/f, s/f),   u = D(l2-l1)/(f*Delta_c), s = D(2l3-l2-l1)/(f*Delta_c)
# so it is NOT a flat 0.84 multiplier. Raising u,s by 1/f raises T, partly cancelling the f
# prefactor. At the measured mean shapes the net barrier change B(0.84)/B(1.0) is
#     0.862 (Gaussian z=5), 0.940 (Gaussian z=0), 0.871 (p1e4 z=5), 0.944 (p1e4 z=0)
# i.e. the compensation is weaker than 0.84 and weakest where the mass function is least
# sensitive to it. This is the same `factor` semantics the earlier notebook comparison used, so
# it is the consistent re-run; it is flagged here because "multiply the height by 0.84" does not
# describe it.
#
# Settings match scripts/e2_vs_sim.jl and scripts/p1234_vs_sim.jl exactly (N=512, L=100, seed 1,
# n_R=30, one realization, tabulated Planck z=99 P(k)), so factor=1.0 and 0.84 differ only in
# the barrier. Writes a SEPARATE file; the factor=1.0 results are not touched.
#
# Usage: JULIA_NUM_THREADS=16 julia --project=. scripts/e2p4_factor084.jl [out.h5]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "e2p4_factor084.h5")
mkpath(dirname(outfile))

const FACTOR = parse(Float64, get(ENV, "FRMF_FACTOR", "0.84"))
const N_RUN  = parse(Int, get(ENV, "FRMF_E2_N", "512"))
const L_RUN  = parse(Float64, get(ENV, "FRMF_E2_L", "100.0"))
const SEED   = parse(Int, get(ENV, "FRMF_E2_SEED", "1"))
const N_R    = parse(Int, get(ENV, "FRMF_E2_NR", "30"))
const ZS     = [4.99898, 0.0]

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)
F_p1e4 = make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05, n_ng=2)
ICS = [("gaussian", () -> generate_field(N_RUN, L_RUN, A, cosmo; seed=SEED)),
       ("p1e4",     () -> generate_fk_field(N_RUN, L_RUN, A, cosmo, F_p1e4; seed=SEED))]
const METHODS = ["E2", "P4"]

@printf("E2 and P4 with ODETableBarrier(%.2f): N=%d L=%.0f seed=%d n_R=%d, threads=%d\n\n",
        FACTOR, N_RUN, L_RUN, SEED, N_R, Threads.nthreads()); flush(stdout)

function run_all()
    n_out = fill(NaN, length(METHODS), length(ICS), length(ZS), N_R)
    M_out = Float64[]
    for (ic,(ictag, mkic)) in enumerate(ICS)
        dh, norm, _ = mkic()
        cached = (a,b,c,d; seed=0, anti=false) -> (dh, norm, nothing)
        for (im,mtag) in enumerate(METHODS), (iz,z) in enumerate(ZS)
            t = @elapsed r = if mtag == "E2"
                compute_frmf(N_RUN, L_RUN, z, cosmo; n_R=N_R, barrier=ODETableBarrier(FACTOR),
                             Nreal=1, seed=SEED, generator=cached, fftw_threads=8)
            else
                compute_pp(N_RUN, L_RUN, z, cosmo; n_R=N_R, barrier=ODETableBarrier(FACTOR),
                           Nreal=1, seed=SEED, generator=cached, fftw_threads=8)
            end
            n_out[im,ic,iz,:] = r.n
            isempty(M_out) && (M_out = r.M)
            extra = mtag == "P4" ? @sprintf("halos=%.0f", r.n_halos_mean) :
                                   @sprintf("f[1]=%.4e", r.f[1])
            @printf("  %-3s %-9s z=%.3f  %5.0f s  %s\n", mtag, ictag, z, t, extra); flush(stdout)
        end
    end
    (n_out, M_out)
end
n_out, M_out = run_all()

h5open(outfile, "w") do f
    f["M"] = M_out; f["z"] = ZS; f["n"] = n_out
    f["ic_tags"] = [t for (t,_) in ICS]; f["method_tags"] = METHODS
    at = HDF5.attributes(f)
    at["N"]=N_RUN; at["L"]=L_RUN; at["seed"]=SEED; at["n_R"]=N_R; at["factor"]=FACTOR
    at["dim_order"] = "n[method, ic, redshift, mass]"
    at["note"] = "ODETableBarrier(factor) rescales Delta_c in u,s too; see script header"
end
println("\nwrote $outfile"); println("F084_DONE")
