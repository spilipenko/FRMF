# scripts/drift_mechanism_tests.jl
# Three follow-ups to the finding that Method P's redshift drift lives in the peak-patch
# machinery rather than in any barrier (scripts/barrier_drift_diagnostic.jl).
#
# (1) Why is P2 nearly redshift-invariant when P1/P3/P4 are not?
#     P2's threshold is Delta_c/Dz + c*Dz*sqrt(tr Psibar^2). The physical barrier is
#     B = Delta_c + c*tau_phys with tau_phys = Dz*tau_0, so in the z=0 field units that
#     compute_pp actually compares against, B/Dz = Delta_c/Dz + c*tau_0 -- the Dz CANCELS,
#     because this shear term is linear. (For P3/P4 the shape term is x^1.3557, not degree
#     1, so there the Dz genuinely survives; that asymmetry is what the 2026-08-24 fix was
#     about, and it looks like the same edit was applied to P2 where it should have been a
#     no-op.) "P2fix" below implements the cancelled form. If P2's flatness is an artifact
#     of the stray Dz, P2fix should drift like P1/P3/P4.
#
# (2) Does the shoreline method (compute_frmf, no peak-patch exclusion) drift too?
#     If not, the cause is specific to peak-patch claiming/exclusion.
#
# (3) The n_R test, done properly. Varying n_R changes the mass grid, which previously
#     forced an interpolation that invalidated the comparison. Log-uniform grids with the
#     same endpoints nest exactly when n_R = 2k-1, so n_R = 30, 59, 117 share the 30 masses
#     of the n_R=30 grid exactly and can be compared with no interpolation at all.
#
# Geometry N=256, L=50 -- the same cell size as the production N=512/L=100 runs, so the same
# mass resolution, and small enough to run on a laptop GPU without competing with the
# simulations.
#
# Usage: JULIA_NUM_THREADS=8 julia --project=. scripts/drift_mechanism_tests.jl [out.h5]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF
const FB = FRMF.Barrier

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "drift_mechanism.h5")
mkpath(dirname(outfile))

const N_RUN = parse(Int, get(ENV, "FRMF_DIAG_N", "256"))
const L_RUN = parse(Float64, get(ENV, "FRMF_DIAG_L", "50.0"))
const NREAL = parse(Int, get(ENV, "FRMF_DIAG_NREAL", "6"))
const ZS    = [4.99898, 2.99992, 1.49935, 0.0]
const N_R   = 30

# --- (1) ESP-tau with the stray Dz removed ------------------------------------------------
mutable struct ESPTauFixed <: FB.AbstractBarrier
    inner::ESPTauBarrier
    ESPTauFixed(beta::Float64=0.5) = new(ESPTauBarrier(beta))
end
# Type the arguments exactly as the AbstractBarrier fallbacks do, or the kwarg forms are
# ambiguous with them.
FB.setup!(b::ESPTauFixed, N::Int, L::Float64, s::Vector{Float64}; to_device=identity) =
    FB.setup!(b.inner, N, L, s; to_device=to_device)
FB.reset!(b::ESPTauFixed, r::Int, seed::Int) = FB.reset!(b.inner, r, seed)
FB.compute_step!(b::ESPTauFixed, f, k, nrm, i, s, R) = FB.compute_step!(b.inner, f, k, nrm, i, s, R)
FB.barrier_name(b::ESPTauFixed) = "esptau_fixed(beta=$(b.inner.beta))"
function FB.compute_threshold!(b::ESPTauFixed, i, sigma_arr, R, Dz::Float64)
    # inner at Dz=1 gives Delta_c + c*tau_0; shift the constant to Delta_c/Dz so the
    # result is Delta_c/Dz + c*tau_0, i.e. the linear term's Dz cancelled as it should.
    thr = FB.compute_threshold!(b.inner, i, sigma_arr, R, 1.0)
    thr .+= Float32(1.686 * (1/Dz - 1))
    return thr
end

gpu = :none
try; @eval using AMDGPU; global gpu; AMDGPU.functional() && (gpu = :amdgpu); catch; end
if gpu == :none
    try; @eval using CUDA; global gpu; CUDA.functional() && (gpu = :cuda); catch; end
end
to_device = gpu == :amdgpu ? AMDGPU.ROCArray : gpu == :cuda ? CUDA.CuArray : identity
reclaim!() = gpu == :amdgpu ? AMDGPU.reclaim() : gpu == :cuda ? CUDA.reclaim() : nothing
const FT = parse(Int, get(ENV, "FFTW_NUM_THREADS", "4"))

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)
cell = L_RUN/N_RUN
M30 = mass_from_R.(exp.(range(log(3cell), log(L_RUN/4), length=N_R)), Ref(cosmo))
@printf("drift mechanism tests: N=%d L=%.0f (cell %.4f), %d realizations, device=%s\n\n",
        N_RUN, L_RUN, cell, NREAL, gpu); flush(stdout)

# --- part 1: barriers, including the corrected P2 ------------------------------------------
BARR = [("P1", () -> ConstantBarrier()), ("P2", () -> ESPTauBarrier(0.5)),
        ("P2fix", () -> ESPTauFixed(0.5)), ("P4", () -> ODETableBarrier(1.0))]
n_bar = fill(NaN, length(BARR), NREAL, length(ZS), N_R)
println("(1) barriers, including ESP-tau with the stray Dz removed"); flush(stdout)
for r in 1:NREAL
    dh, nf, _ = generate_field(N_RUN, L_RUN, A, cosmo; seed=r)
    cached = (a,b,c,d; seed=0, anti=false) -> (dh, nf, nothing)
    for (ib,(tag,mk)) in enumerate(BARR), (iz,z) in enumerate(ZS)
        res = compute_pp(N_RUN, L_RUN, z, cosmo; n_R=N_R, barrier=mk(), Nreal=1, seed=r,
                         generator=cached, fftw_threads=FT, to_device=to_device)
        n_bar[ib,r,iz,:] = res.n
    end
    print("."); flush(stdout); dh=nothing; GC.gc(); reclaim!()
end
println()

# --- part 2: the shoreline method, which has no peak-patch exclusion -----------------------
println("(2) shoreline (compute_frmf), no peak-patch exclusion"); flush(stdout)
SH = [("B_shore", () -> ConstantBarrier()), ("E2_shore", () -> ODETableBarrier(1.0))]
n_sh = fill(NaN, length(SH), NREAL, length(ZS), N_R)
for r in 1:NREAL
    dh, nf, _ = generate_field(N_RUN, L_RUN, A, cosmo; seed=r)
    cached = (a,b,c,d; seed=0, anti=false) -> (dh, nf, nothing)
    for (ib,(tag,mk)) in enumerate(SH)
        res = compute_frmf(N_RUN, L_RUN, ZS, cosmo; n_R=N_R, barrier=mk(), Nreal=1, seed=r,
                           generator=cached, fftw_threads=FT, to_device=to_device,
                           shoreline=true)
        for iz in eachindex(ZS); n_sh[ib,r,iz,:] = res.n[:,iz]; end
    end
    print("."); flush(stdout); dh=nothing; GC.gc(); reclaim!()
end
println()

# --- part 3: n_R, on exactly nested mass grids ---------------------------------------------
println("(3) n_R on nested grids (30 / 59 / 117 share the 30-grid masses exactly)"); flush(stdout)
NRS = [30, 59, 117]
n_nr = fill(NaN, length(NRS), NREAL, length(ZS), N_R)
for r in 1:NREAL
    dh, nf, _ = generate_field(N_RUN, L_RUN, A, cosmo; seed=r)
    cached = (a,b,c,d; seed=0, anti=false) -> (dh, nf, nothing)
    for (ii,nr) in enumerate(NRS), (iz,z) in enumerate(ZS)
        res = compute_pp(N_RUN, L_RUN, z, cosmo; n_R=nr, barrier=ConstantBarrier(),
                         Nreal=1, seed=r, generator=cached, fftw_threads=FT, to_device=to_device)
        step = (nr - 1) ÷ (N_R - 1)                 # 1, 2, 4 -- exact nesting
        idx  = 1:step:nr
        @assert length(idx) == N_R
        @assert maximum(abs.(log.(res.M[idx]) .- log.(M30))) < 1e-9 "grids are not nested"
        n_nr[ii,r,iz,:] = res.n[idx]
    end
    print("."); flush(stdout); dh=nothing; GC.gc(); reclaim!()
end
println()

h5open(outfile, "w") do f
    f["M"] = M30; f["z"] = ZS
    f["n_barrier"] = n_bar; f["barrier_tags"] = [t for (t,_) in BARR]
    f["n_shoreline"] = n_sh; f["shoreline_tags"] = [t for (t,_) in SH]
    f["n_nR"] = n_nr; f["nR_values"] = NRS
    at = HDF5.attributes(f)
    at["N"] = N_RUN; at["L"] = L_RUN; at["n_R"] = N_R; at["nreal"] = NREAL
    at["dim_order"] = "n_*[variant, realization, redshift, mass]"
end
println("\nwrote $outfile"); println("MECH_DONE")
