# scripts/make_ics_bphi.jl
# Ginnungagap white-noise ICs for the SIMULATION measurement of b_phi = dln n/dln sigma_8.
# Same setup as the Baldi tabulated re-run (tabulated P(k), N=512, L=100 h-1 Mpc, unpaired),
# but with sigma_8 displaced by +-delta so the mass function can be differentiated.
#
# How sigma_8 has to enter
# ------------------------
# Two places, and both are required:
#
#  1. THIS script, through `cosmo`. ng_whitenoise returns eta = delta_hat_NG / sqrt(A P_hat).
#     The linear piece of delta_hat_NG is sqrt(A P_hat) * xi, so it contributes exactly the
#     unit-variance white noise xi with no amplitude dependence at all. The f_NL phi^2 piece
#     scales as A, so after dividing by sqrt(A) it leaves a residual that grows as sqrt(A) ~
#     sigma_8. That residual is the only thing in the white-noise file that knows about sigma_8.
#
#  2. The Ginnungagap .ini, through `modelSigma8`, which sets the sqrt(A' P_hat) it multiplies
#     back in.
#
# Doing only (2) would evolve a field whose quadratic term is sqrt(A A') f_NL instead of
# A' f_NL -- the non-Gaussianity would be carried at the wrong amplitude. Doing only (1) would
# leave the linear field untouched, since xi is amplitude-independent. Setting both gives
# delta ~ sqrt(A') for the linear part and A' f_NL for the quadratic part, which is the
# physical d/dln A_s at fixed f_NL.
#
# A direct consequence, asserted below: the GAUSSIAN white noise must come out BIT-IDENTICAL at
# +delta, -delta and the fiducial, because it is just xi. If it does not, (1) is wrong.
#
# Usage (from repo root):
#   JULIA_NUM_THREADS=8 julia --project=. scripts/make_ics_bphi.jl [output_dir]
#   FRMF_IC_N=512 FRMF_IC_NSEED=4 FRMF_IC_DLN=0.05 FRMF_IC_VARIANTS=p1e4,m1e4 ...
#
# Each (variant, sign, seed) needs its own Ginnungagap run with modelSigma8 set to the value
# this script prints for it; run scripts/make_ics_bphi.jl --ini-table to re-print the table.

using Printf, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

const N_GRID = parse(Int, get(ENV, "FRMF_IC_N", "512"))
const L_BOX  = parse(Float64, get(ENV, "FRMF_IC_L", "100.0"))
const SEEDS  = collect(1:parse(Int, get(ENV, "FRMF_IC_NSEED", "4")))
const DLN    = parse(Float64, get(ENV, "FRMF_IC_DLN", "0.05"))
const VARIANTS = split(get(ENV, "FRMF_IC_VARIANTS", "gaussian,p1e4,m1e4"), ",")
const PK_FILE  = joinpath(@__DIR__, "..", "results", "Planck_z99.dat")
const TABLE    = load_pk_table(PK_FILE)

cosmo_for(dln) = with_pk_table(
    (c0 = planck2015();
     CosmologyParams(c0.Omega_m, c0.Omega_b, c0.h, c0.n_s, c0.sigma8*exp(dln), c0.Delta_c)),
    TABLE)

sgn(d) = d > 0 ? "P" : d < 0 ? "M" : "0"
stag(d) = @sprintf("s8%s%03d", sgn(d), round(Int, 1000*abs(d)))   # e.g. s8P050 / s8M050
icname(v, d, seed) = "baldi_tab_$(v == "gaussian" ? "gaussian" : "fnl_tanh_$(v)")_$(stag(d))_s$(seed)"

function generator_for(v, cosmo)
    v == "gaussian" && return (N,L,A,c; seed=42) -> generate_field(N,L,A,c; seed=seed)
    F = v == "p1e4" ? make_fnl_tanh( 1e4,  10.0, cosmo; k0_Mpc=0.05, n_ng=2) :
                      make_fnl_tanh(-1e4, -10.0, cosmo; k0_Mpc=0.05, n_ng=2)
    (N,L,A,c; seed=42) -> generate_fk_field(N,L,A,c,F; seed=seed)
end

function ini_table(io = stdout)
    println(io, "\nGinnungagap [Cosmology] modelSigma8 per run (everything else as in the")
    println(io, "baldi_tab template; Box = $(L_BOX), meshes = $(N_GRID)):")
    @printf(io, "  %-52s %-10s\n", "white-noise file", "modelSigma8")
    for v in VARIANTS, d in (-DLN, DLN), seed in SEEDS
        f = v == "gaussian" ? "baldi_tab_gaussian_s$(seed).h5  (existing, reused)" :
                              icname(v, d, seed) * ".h5"
        @printf(io, "  %-52s %.6f\n", f, cosmo_for(d).sigma8)
    end
    println(io, "\nThe fiducial runs already on disk (modelSigma8 = 0.834) serve as the")
    println(io, "central point, so b_phi can be checked for curvature as well as differenced.")
end

if length(ARGS) >= 1 && ARGS[1] == "--ini-table"
    ini_table(); exit(0)
end

outdir = length(ARGS) >= 1 ? ARGS[1] : "results/ics_bphi"
mkpath(outdir)

println("="^78)
println("b_phi ICs: tabulated P(k), N=$N_GRID, L=$L_BOX h-1 Mpc, dln sigma_8 = +-$DLN")
println("  variants: $(join(VARIANTS, ", "))   seeds: $(SEEDS)   " *
        "new files: $(2*length(SEEDS)*count(!=("gaussian"), VARIANTS))")
println("="^78)
for d in (-DLN, 0.0, DLN)
    c = cosmo_for(d)
    @printf("  dln=%+.3f  sigma8=%.6f  A=%.6e\n", d, c.sigma8, normalize_amplitude(c))
end
@printf("  threads: %d   output: %s\n\n", Threads.nthreads(), outdir)

function make_wn(v, d, seed; write = true)
    cosmo = cosmo_for(d); A = normalize_amplitude(cosmo)
    name = icname(v, d, seed)
    @printf("  %-50s%s ... ", name, write ? "" : " [check only]"); flush(stdout)
    local wn
    t = @elapsed begin
        delta_hat, _, _ = generator_for(v, cosmo)(N_GRID, L_BOX, A, cosmo; seed=seed)
        wn = ng_whitenoise(delta_hat, A, cosmo, N_GRID, L_BOX)
        write && write_ginnungagap_wn(joinpath(outdir, "$(name).h5"), wn)
    end
    mu = sum(x -> Float64(x), wn) / length(wn)
    sd = sqrt(sum(x -> (Float64(x) - mu)^2, wn) / length(wn))
    @printf("%5.1f s  <wn>=%+.2e  sigma=%.5f\n", t, mu, sd); flush(stdout)
    wn
end

# The Gaussian white noise is xi itself, so it is the SAME field for every sigma_8. Those runs
# therefore reuse the fiducial baldi_tab_gaussian_s<seed>.h5 already on disk and change only
# modelSigma8 -- no duplicate multi-GB cubes. Seed 1 is still generated at both ends and
# compared, because that identity is exactly what makes the reuse legitimate.
#
# The agreement is to Float32 round-off, not bit-for-bit: the pipeline carries the field in
# Float32 and divides by sqrt(A P_hat), so a different A rounds differently in the last ulp or
# two. To show that what is left really is round-off and not a small physical dependence, the
# check is repeated at 4x the step -- round-off stays put while anything physical would grow
# with delta.
gauss_ok = true
const GAUSS_TOL = 1e-5      # a few Float32 ulp, relative to the field's own scale
if "gaussian" in VARIANTS
    println("--- Gaussian sigma_8-independence check (seed $(SEEDS[1]), nothing written) ---")
    rel = Float64[]
    for d in (DLN, 4*DLN)
        a = make_wn("gaussian", -d, SEEDS[1]; write=false)
        b = make_wn("gaussian",  d, SEEDS[1]; write=false)
        r = maximum(abs.(Float64.(b) .- Float64.(a))) / maximum(abs.(Float64.(a)))
        push!(rel, r)
        @printf("    dln=+-%.2f : max|wn(+)-wn(-)| / max|wn| = %.2e\n", d, r)
    end
    grew = rel[2] > 4 * max(rel[1], eps(Float32))
    if maximum(rel) > GAUSS_TOL || grew
        gauss_ok = false
        println("    ERROR: the Gaussian white noise moves with sigma_8 by more than round-off",
                grew ? " and grows with the step" : "")
    else
        println("    round-off level and does not grow with the step -- xi is sigma_8-independent")
    end
end

nwritten = 0
ng_ok = true
for v in VARIANTS
    v == "gaussian" && continue
    println("--- $v ---")
    for seed in SEEDS
        local wn_m = make_wn(v, -DLN, seed)
        local wn_p = make_wn(v,  DLN, seed)
        global nwritten += 2
        # Sharp check on how sigma_8 enters. eta = xi + sqrt(A) f_NL (...), with xi unit
        # variance and independent of A, so Var[eta] = 1 + c A and the + side is PREDICTED
        # from the - side by the amplitude ratio alone:
        #     sigma(+)^2 - 1 = (sigma(-)^2 - 1) * A+/A-
        # This pins the sqrt(A) scaling of the quadratic term, which is the whole content of
        # "d/dln A_s at fixed f_NL"; a uniform rescale of delta would fail it.
        local ar = normalize_amplitude(cosmo_for(DLN)) / normalize_amplitude(cosmo_for(-DLN))
        sd(w) = (m = sum(x -> Float64(x), w)/length(w);
                 sqrt(sum(x -> (Float64(x)-m)^2, w)/length(w)))
        local sm = sd(wn_m); local sp = sd(wn_p)
        local pred = sqrt(1 + (sm^2 - 1) * ar)
        @printf("    NG sqrt(A) check: sigma(+) = %.5f, predicted %.5f  (rel. dev. %.1e)\n",
                sp, pred, abs(sp - pred)/pred)
        abs(sp - pred)/pred < 2e-3 ||
            (global ng_ok = false; println("    ERROR: quadratic term does not scale as sqrt(A)"))
    end
end

if "gaussian" in VARIANTS
    println(gauss_ok ?
      "\nOK: the Gaussian white noise is sigma_8-independent to Float32 round-off, as it must\n" *
      "    be -- for that variant sigma_8 enters only through Ginnungagap's modelSigma8, so\n" *
      "    the existing fiducial files are reused unchanged." :
      "\nWARNING: the Gaussian white noise moved with sigma_8 beyond round-off. ng_whitenoise\n" *
      "         and the field generator disagree about P(k); do not run these ICs.")
end
if !ng_ok
    println("\nWARNING: the non-Gaussian white noise does not carry the quadratic term at")
    println("         sqrt(A); these ICs do not represent d/dln A_s at fixed f_NL.")
end
ini_table()
@printf("\nwrote %d white-noise files to %s\n", nwritten, outdir)
println("MAKE_ICS_BPHI_DONE")
