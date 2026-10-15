# scripts/verify_ics_stahl.jl
# Independent check that the written Stahl-type IC files really carry the intended
# non-Gaussianity, rather than merely having the right variance.
#
# ng_whitenoise computes wn = irfft( delta_hat / sqrt(P) ). This script inverts that from the
# FILE on disk -- delta_hat_rec = rfft(wn) * sqrt(P) -- and compares against the field the
# generator produces directly. It then measures the reduced skewness S3(R) of the reconstructed
# Gaussian and NG fields. The Gaussian one must be consistent with zero; the NG one must be
# clearly negative, since f_NL < 0 here.
#
# This exercises the whole round trip: generation, deconvolution, HDF5 write, HDF5 read.
#
# Usage: JULIA_NUM_THREADS=8 julia --project=. scripts/verify_ics_stahl.jl [icdir] [seed]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF
using .FRMF.GridField: make_k_grid, smooth_field_into!, _make_irfft_plan,
                       measure_rms, measure_skewness
using .FRMF.PowerSpectrum: power_spectrum
using FFTW: rfft

icdir = length(ARGS) >= 1 ? ARGS[1] : "results/ics_stahl_tab"
seed  = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1
const N = parse(Int, get(ENV, "FRMF_IC_N", "512"))
const L = parse(Float64, get(ENV, "FRMF_IC_L", "500.0"))
const FNL0 = parse(Float64, get(ENV, "FRMF_IC_FNL", "-600.0"))

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)
F = make_fnl_step(FNL0)

read_wn(p) = h5open(p, "r") do f read(f["wn"]) end

# Invert ng_whitenoise: delta_hat = rfft(wn) * sqrt(P(k)). Uses the same P as the generator, so
# any disagreement between the two shows up here as a non-unit ratio.
function recon(wn)
    k_mag, _ = make_k_grid(N, L)
    dh = rfft(wn)
    @inbounds Threads.@threads :static for i in eachindex(k_mag)
        k = Float64(k_mag[i])
        dh[i] = k > 0 ? dh[i] * Float32(sqrt(power_spectrum(k, A, cosmo))) : zero(ComplexF32)
    end
    dh
end

println("verifying ICs in $icdir, seed $seed, N=$N, L=$L\n")
cases = [("gaussian", "stahl_tab_gaussian",
          (;) -> generate_field(N, L, A, cosmo; seed=seed)),
         ("fnl_step_m600", "stahl_tab_fnl_step_m600",
          (;) -> generate_fk_field(N, L, A, cosmo, F; seed=seed, zero_pad=true))]

k_cpu, _ = make_k_grid(N, L)
work = Array{ComplexF32}(undef, N÷2+1, N, N)
dR   = Array{Float32}(undef, N, N, N)
plan = _make_irfft_plan(work, N)
norm = Float32(N^1.5 / L^1.5)

for (tag, prefix, gen) in cases
    path = joinpath(icdir, "$(prefix)_s$(seed).h5")
    isfile(path) || (println("MISSING $path"); continue)
    wn = read_wn(path)
    @printf("%s\n  file: %s  (%d^3, <wn>=%+.2e, sigma=%.5f)\n",
            tag, basename(path), size(wn,1), mean(wn), std(wn))
    dh_rec = recon(wn)
    dh_dir, nrm_dir, _ = gen()
    @assert nrm_dir ≈ norm
    # agreement between the round-tripped field and the generator's own output
    num = maximum(abs.(dh_rec .- dh_dir)); den = maximum(abs.(dh_dir))
    @printf("  round-trip vs generator: max|diff|/max|field| = %.3e\n", num/den)
    @printf("  %-7s %-13s %-13s %-13s\n", "R", "rms", "S3", "S3*sigma")
    for R in (5.0, 10.0, 20.0, 40.0)
        smooth_field_into!(dR, work, dh_rec, k_cpu, R, N, norm, plan)
        r = measure_rms(dR); s3 = measure_skewness(dR)
        @printf("  %-7.1f %-13.6f %-13.6f %-13.6f\n", R, r, s3, s3*r)
    end
    println()
end
println("Expectation: Gaussian S3 consistent with 0; f_NL<0 gives S3 < 0.")
println("VERIFY_DONE")
