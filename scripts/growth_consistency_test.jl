# scripts/growth_consistency_test.jl
# A self-consistency test of every barrier's D(z) handling, with no reference to simulations.
#
# If the growth scaling is right everywhere, the mass function at redshift z in the standard
# cosmology must equal the mass function at z=0 in a cosmology whose sigma_8 is multiplied by
# D(z). The two are the same physical field: the field amplitude scales as sqrt(A) ~ sigma_8,
# so field_2 = D(z)*field_1 for the same seed, and in cosmology 2 we evaluate at z=0 where
# D=1 and no growth factor is applied anywhere. Any barrier that treats D(z) consistently
# cannot tell the two cases apart.
#
# Predictions (worked out analytically before running):
#   P1  constant             identical
#   P2  current, Dc/Dz + c*tau        identical
#   P2  old,     Dc/Dz + c*Dz*tau     DIFFERENT -- the shear term is off by a factor D
#   P3  Sandvik              identical
#   P4  ODE table            identical
#
# Usage: JULIA_NUM_THREADS=16 julia --project=. scripts/growth_consistency_test.jl [z] [out.h5]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF
const FB = FRMF.Barrier

# ESP-tau with a selectable D(z) convention, so the superseded form can be tested too.
mutable struct ESPVar <: FB.AbstractBarrier
    inner::ESPTauBarrier
    mode::Symbol                   # :current (shipped) or :old (pre-2026-10-11)
    ESPVar(mode::Symbol, beta::Float64=0.5) = new(ESPTauBarrier(beta), mode)
end
FB.setup!(b::ESPVar, N::Int, L::Float64, s::Vector{Float64}; to_device=identity) =
    FB.setup!(b.inner, N, L, s; to_device=to_device)
FB.reset!(b::ESPVar, r::Int, seed::Int) = FB.reset!(b.inner, r, seed)
FB.compute_step!(b::ESPVar, f, k, nrm, i, s, R) = FB.compute_step!(b.inner, f, k, nrm, i, s, R)
FB.barrier_name(b::ESPVar) = "esptau_$(b.mode)"
function FB.compute_threshold!(b::ESPVar, i, sigma_arr, R, Dz::Float64)
    thr = FB.compute_threshold!(b.inner, i, sigma_arr, R, 1.0)    # Delta_c + c*tau
    s = b.mode === :old ? Float32(Dz) : 1.0f0
    @. thr = Float32(1.686/Dz) + s*(thr - 1.686f0)
    thr
end

Z_TEST  = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 4.99898
outfile = length(ARGS) >= 2 ? ARGS[2] :
          joinpath(@__DIR__, "..", "results", "comparison", "growth_consistency.h5")
mkpath(dirname(outfile))
const N_RUN = parse(Int, get(ENV, "FRMF_G_N", "512"))
const L_RUN = parse(Float64, get(ENV, "FRMF_G_L", "100.0"))
const SEED  = parse(Int, get(ENV, "FRMF_G_SEED", "1"))
const N_R   = parse(Int, get(ENV, "FRMF_G_NR", "30"))

base = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
Dz = growth_factor(Z_TEST, base)
scaled = CosmologyParams(base.Omega_m, base.Omega_b, base.h, base.n_s,
                         base.sigma8*Dz, base.Delta_c, base.pk_table)
@printf("growth consistency test at z=%.5f  (D=%.6f)\n", Z_TEST, Dz)
@printf("  case 1: sigma_8=%.4f at z=%.3f      case 2: sigma_8=%.6f at z=0\n",
        base.sigma8, Z_TEST, scaled.sigma8)
@printf("  N=%d L=%.0f seed=%d n_R=%d\n\n", N_RUN, L_RUN, SEED, N_R); flush(stdout)

METHODS = [("P1", () -> ConstantBarrier()),
           ("P2cur", () -> ESPVar(:current)),
           ("P2old", () -> ESPVar(:old)),
           ("P3", () -> DeformationBarrier(1.0)),
           ("P4", () -> ODETableBarrier(1.0))]

function run_all()
    n1 = Dict{String,Vector{Float64}}(); n2 = Dict{String,Vector{Float64}}()
    h1 = Dict{String,Float64}(); h2 = Dict{String,Float64}(); M = Float64[]
    for (tag, mk) in METHODS
        r1 = compute_pp(N_RUN, L_RUN, Z_TEST, base;   n_R=N_R, barrier=mk(),
                        Nreal=1, seed=SEED, fftw_threads=8)
        r2 = compute_pp(N_RUN, L_RUN, 0.0,    scaled; n_R=N_R, barrier=mk(),
                        Nreal=1, seed=SEED, fftw_threads=8)
        n1[tag] = r1.n; n2[tag] = r2.n; h1[tag] = r1.n_halos_mean; h2[tag] = r2.n_halos_mean
        isempty(M) && (M = r1.M)
        @printf("  %-7s halos %8.0f vs %8.0f\n", tag, r1.n_halos_mean, r2.n_halos_mean)
        flush(stdout)
    end
    (n1, n2, h1, h2, M)
end
n1, n2, h1, h2, M = run_all()

ok(x) = isfinite(x) && x > 0
println("\n=== consistency: n(M) at z with standard sigma_8  vs  n(M) at z=0 with sigma_8*D ===")
println("    (a correct D(z) treatment gives agreement at the sub-percent level)\n")
@printf("%-9s %-12s %-12s %-14s %-14s %-8s\n",
        "method","halos (1)","halos (2)","halo ratio","median |dn/n|","verdict")
for (tag, _) in METHODS
    r = [abs(n1[tag][i]-n2[tag][i])/n2[tag][i] for i in eachindex(M) if ok(n1[tag][i]) && ok(n2[tag][i])]
    med = isempty(r) ? NaN : median(r)
    @printf("%-9s %-12.0f %-12.0f %-14.5f %-14s %-8s\n", tag, h1[tag], h2[tag],
            h1[tag]/h2[tag], isnan(med) ? "-" : @sprintf("%.4f%%", 100*med),
            isnan(med) ? "-" : (med < 0.01 ? "PASS" : "FAIL"))
end

h5open(outfile, "w") do f
    f["M"] = M; HDF5.attributes(f)["z"] = Z_TEST; HDF5.attributes(f)["D"] = Dz
    HDF5.attributes(f)["N"] = N_RUN; HDF5.attributes(f)["L"] = L_RUN
    HDF5.attributes(f)["seed"] = SEED; HDF5.attributes(f)["n_R"] = N_R
    for (tag,_) in METHODS
        g = create_group(f, tag); g["n_standard"] = n1[tag]; g["n_scaled"] = n2[tag]
        HDF5.attributes(g)["halos_standard"] = h1[tag]; HDF5.attributes(g)["halos_scaled"] = h2[tag]
    end
end
println("\nwrote $outfile"); println("GROWTH_TEST_DONE")
