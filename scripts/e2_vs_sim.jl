# scripts/e2_vs_sim.jl
# Method E2 (shoreline + ODETableBarrier) against the tabulated-P(k) simulations, Gaussian and
# Baldi tanh +1e4 ICs, at z=5 and z=0.
#
# E2 shares its collapse criterion (t_e2_fit, the BM96 ODE-table fit) with Method P4 but not its
# machinery: E2 is the shoreline/exceedance construction over the full field, P4 restricts
# candidates to local density maxima and applies exclusion. Running them on the same field, seed
# and filter grid isolates the machinery from the criterion.
#
# Method B (the same shoreline with a spherical ConstantBarrier) is computed alongside as the
# machinery control: B vs P1 is pure machinery at fixed criterion, E2/B is pure criterion at
# fixed machinery. Without it the E2 deficit cannot be attributed to either.
#
# Settings deliberately match scripts/p1234_vs_sim.jl: N=512, L=100, seed 1, n_R=30, one
# realization, tabulated Planck z=99 P(k).
#
# Usage: JULIA_NUM_THREADS=16 julia --project=. scripts/e2_vs_sim.jl [out.h5]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "e2_vs_sim.h5")
mkpath(dirname(outfile))

const N_RUN = parse(Int, get(ENV, "FRMF_E2_N", "512"))
const L_RUN = parse(Float64, get(ENV, "FRMF_E2_L", "100.0"))
const SEED  = parse(Int, get(ENV, "FRMF_E2_SEED", "1"))
const N_R   = parse(Int, get(ENV, "FRMF_E2_NR", "30"))
const ZS    = [4.99898, 0.0]
const METHODS = [("E2", () -> ODETableBarrier(1.0)),   # shoreline + BM96 ODE-table criterion
                 ("B",  () -> ConstantBarrier())]      # same shoreline, spherical: the control

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)
F_p1e4 = make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05, n_ng=2)

# one field per IC type, reused across redshifts (as p1234_vs_sim.jl does) so E2 at z=5 and
# z=0 differ only through delta_c(z) and the barrier, not through sample variance
ICS = [("gaussian", () -> generate_field(N_RUN, L_RUN, A, cosmo; seed=SEED)),
       ("p1e4",     () -> generate_fk_field(N_RUN, L_RUN, A, cosmo, F_p1e4; seed=SEED))]

@printf("Method E2 vs simulations: N=%d L=%.0f seed=%d n_R=%d, threads=%d\n\n",
        N_RUN, L_RUN, SEED, N_R, Threads.nthreads()); flush(stdout)

function run_all()
    n_out = fill(NaN, length(METHODS), length(ICS), length(ZS), N_R)
    M_out = Float64[]
    for (ic,(ictag, mkic)) in enumerate(ICS)
        dh, norm, _ = mkic()
        cached = (a,b,c,d; seed=0, anti=false) -> (dh, norm, nothing)
        for (im,(mtag, mkb)) in enumerate(METHODS), (iz,z) in enumerate(ZS)
            t = @elapsed r = compute_frmf(N_RUN, L_RUN, z, cosmo; n_R=N_R,
                                          barrier=mkb(), Nreal=1, seed=SEED,
                                          generator=cached, fftw_threads=8)
            n_out[im,ic,iz,:] = r.n
            isempty(M_out) && (M_out = r.M)
            @printf("  %-3s %-9s z=%.3f  %5.0f s  f[1]=%.4e f[end]=%.4e\n",
                    mtag, ictag, z, t, r.f[1], r.f[end]); flush(stdout)
        end
    end
    (n_out, M_out)
end
n_out, M_out = run_all()

h5open(outfile, "w") do f
    f["M"] = M_out; f["z"] = ZS; f["n"] = n_out
    f["ic_tags"] = [t for (t,_) in ICS]
    f["method_tags"] = [t for (t,_) in METHODS]
    at = HDF5.attributes(f)
    at["N"]=N_RUN; at["L"]=L_RUN; at["seed"]=SEED; at["n_R"]=N_R
    at["dim_order"] = "n[method, ic, redshift, mass]"
    at["method"] = "E2 = compute_frmf shoreline + ODETableBarrier(1.0); B = same shoreline + ConstantBarrier()"
end
println("\nwrote $outfile"); println("E2_DONE")
