# scripts/pr4_vs_sim.jl
# Method PR4 (peak-radius, FRMF_PR.md, with ODETableBarrier(1.0)) against the tabulated-P(k)
# simulations: Gaussian and Baldi tanh +1e4 ICs at z=5 and z=0.
#
# :rmax is the method (FRMF_PR.md steps 4e/4f): claim radius = Rmax[x], the largest radius at
# which the cell cleared the barrier. :current is run alongside as a diagnostic control -- it
# claims at the current filter scale R_i instead, so comparing the two separates PR's two
# distinct effects: the enlarged candidate set (shared by both) and the enlarged claim radius
# (only :rmax). It is a control, not a rival reading of the spec.
#
# Settings match scripts/p1234_vs_sim.jl and scripts/e2_vs_sim.jl exactly (N=512, L=100,
# seed 1, n_R=30, one realization, tabulated Planck z=99 P(k)), so PR4 is directly comparable
# to the existing P4/E2/P1/B curves.
#
# Usage: JULIA_NUM_THREADS=16 julia --project=. scripts/pr4_vs_sim.jl [out.h5]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "pr4_vs_sim.h5")
mkpath(dirname(outfile))

const FACTOR = parse(Float64, get(ENV, "FRMF_FACTOR", "1.0"))
const N_RUN  = parse(Int, get(ENV, "FRMF_PR_N", "512"))
const L_RUN  = parse(Float64, get(ENV, "FRMF_PR_L", "100.0"))
const SEED   = parse(Int, get(ENV, "FRMF_PR_SEED", "1"))
const N_R    = parse(Int, get(ENV, "FRMF_PR_NR", "30"))
const ZS     = [4.99898, 0.0]
const MODES  = [:rmax, :current]

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)
F_p1e4 = make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05, n_ng=2)
ICS = [("gaussian", () -> generate_field(N_RUN, L_RUN, A, cosmo; seed=SEED)),
       ("p1e4",     () -> generate_fk_field(N_RUN, L_RUN, A, cosmo, F_p1e4; seed=SEED))]

@printf("Method PR4, ODETableBarrier(%.2f): N=%d L=%.0f seed=%d n_R=%d, threads=%d\n\n",
        FACTOR, N_RUN, L_RUN, SEED, N_R, Threads.nthreads()); flush(stdout)

function run_all()
    n_out = fill(NaN, length(MODES), length(ICS), length(ZS), N_R)
    h_out = fill(NaN, length(MODES), length(ICS), length(ZS))
    M_out = Float64[]
    for (ic,(ictag, mkic)) in enumerate(ICS)
        dh, norm, _ = mkic()
        cached = (a,b,c,d; seed=0, anti=false) -> (dh, norm, nothing)
        for (im,md) in enumerate(MODES), (iz,z) in enumerate(ZS)
            t = @elapsed r = compute_pr(N_RUN, L_RUN, z, cosmo; n_R=N_R,
                                        barrier=ODETableBarrier(FACTOR), radius_mode=md,
                                        Nreal=1, seed=SEED, generator=cached, fftw_threads=8)
            n_out[im,ic,iz,:] = r.n
            h_out[im,ic,iz]   = r.n_halos_mean
            isempty(M_out) && (M_out = r.M)
            # mass budget: claimed mass can never exceed the box mass
            dlnM = log(r.M[end]/r.M[1])/(length(r.M)-1)
            frac = sum(r.n .* r.M) * dlnM / rho_bar_m(cosmo)
            @printf("  PR4 %-8s %-9s z=%.3f  %5.0f s  halos=%-7.0f mass frac=%.4f\n",
                    md, ictag, z, t, r.n_halos_mean, frac); flush(stdout)
        end
    end
    (n_out, h_out, M_out)
end
n_out, h_out, M_out = run_all()

h5open(outfile, "w") do f
    f["M"] = M_out; f["z"] = ZS; f["n"] = n_out; f["n_halos"] = h_out
    f["ic_tags"] = [t for (t,_) in ICS]; f["mode_tags"] = String.(MODES)
    at = HDF5.attributes(f)
    at["N"]=N_RUN; at["L"]=L_RUN; at["seed"]=SEED; at["n_R"]=N_R; at["factor"]=FACTOR
    at["dim_order"] = "n[radius_mode, ic, redshift, mass]"
    at["method"] = "PR4 = compute_pr (peak-radius) + ODETableBarrier(factor)"
end
println("\nwrote $outfile"); println("PR4_DONE")
