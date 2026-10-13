# scripts/m1e4_p1_p4_pr4.jl
# Methods P1, P4 and PR4 on the Baldi tanh -1e4 ICs at z=5 and z=0, for comparison against the
# m1e4 simulation.
#
# The -1e4 model mirrors BOTH tanh arguments, make_fnl_tanh(-1e4, -10.0, ...), matching
# scripts/make_ics_baldi_tab.jl line 100 exactly -- negating only the amplitude would be a
# different model from the one the simulation evolved.
#
# Settings match scripts/p1234_vs_sim.jl / pr4_vs_sim.jl (N=512, L=100, seed 1, n_R=30, one
# realization, tabulated Planck z=99 P(k), ODETableBarrier(1.0)).
#
# Usage: JULIA_NUM_THREADS=16 julia --project=. scripts/m1e4_p1_p4_pr4.jl [out.h5]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "m1e4_methods.h5")
mkpath(dirname(outfile))

const N_RUN = parse(Int, get(ENV, "FRMF_N", "512"))
const L_RUN = parse(Float64, get(ENV, "FRMF_L", "100.0"))
const SEED  = parse(Int, get(ENV, "FRMF_SEED", "1"))
const N_R   = parse(Int, get(ENV, "FRMF_NR", "30"))
const ZS    = [4.99898, 0.0]
const METHODS = ["P1", "P4", "PR4"]

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)
F_m1e4 = make_fnl_tanh(-1e4, -10.0, cosmo; k0_Mpc=0.05, n_ng=2)

@printf("P1/P4/PR4 on Baldi -1e4 ICs: N=%d L=%.0f seed=%d n_R=%d, threads=%d\n\n",
        N_RUN, L_RUN, SEED, N_R, Threads.nthreads()); flush(stdout)

function run_all()
    n_out = fill(NaN, length(METHODS), length(ZS), N_R)
    h_out = fill(NaN, length(METHODS), length(ZS))
    M_out = Float64[]
    dh, norm, _ = generate_fk_field(N_RUN, L_RUN, A, cosmo, F_m1e4; seed=SEED)
    cached = (a,b,c,d; seed=0, anti=false) -> (dh, norm, nothing)
    for (im,mt) in enumerate(METHODS), (iz,z) in enumerate(ZS)
        t = @elapsed r = if mt == "P1"
            compute_pp(N_RUN, L_RUN, z, cosmo; n_R=N_R, barrier=ConstantBarrier(),
                       Nreal=1, seed=SEED, generator=cached, fftw_threads=8)
        elseif mt == "P4"
            compute_pp(N_RUN, L_RUN, z, cosmo; n_R=N_R, barrier=ODETableBarrier(1.0),
                       Nreal=1, seed=SEED, generator=cached, fftw_threads=8)
        else
            compute_pr(N_RUN, L_RUN, z, cosmo; n_R=N_R, barrier=ODETableBarrier(1.0),
                       radius_mode=:rmax, Nreal=1, seed=SEED, generator=cached, fftw_threads=8)
        end
        n_out[im,iz,:] = r.n; h_out[im,iz] = r.n_halos_mean
        isempty(M_out) && (M_out = r.M)
        @printf("  %-4s z=%.3f  %5.0f s  halos=%.0f\n", mt, z, t, r.n_halos_mean); flush(stdout)
    end
    (n_out, h_out, M_out)
end
n_out, h_out, M_out = run_all()

h5open(outfile, "w") do f
    f["M"] = M_out; f["z"] = ZS; f["n"] = n_out; f["n_halos"] = h_out
    f["method_tags"] = METHODS
    at = HDF5.attributes(f)
    at["N"]=N_RUN; at["L"]=L_RUN; at["seed"]=SEED; at["n_R"]=N_R
    at["dim_order"] = "n[method, redshift, mass]"
    at["model"] = "make_fnl_tanh(-1e4, -10.0; k0_Mpc=0.05, n_ng=2)"
end
println("\nwrote $outfile"); println("M1E4_DONE")
