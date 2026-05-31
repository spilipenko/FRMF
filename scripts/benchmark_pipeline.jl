# scripts/benchmark_pipeline.jl
# Wall-time breakdown of the compute_frmf pipeline: each step timed individually.
# Usage: julia --project=. scripts/benchmark_pipeline.jl
#
# Edit the constants below to match your target workload.

using Printf
using FFTW
using LinearAlgebra: mul!
using Random: MersenneTwister, randn!

include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

const N            = 512
const L            = 100.0
const n_R          = 30
const NWARM        = 3
const NRUNS        = 10
const FFTW_THREADS = parse(Int, get(ENV, "FFTW_NUM_THREADS", "1"))

# Returns mean wall time of f() over NRUNS runs (ms), after NWARM warmup calls.
function bench(f)
    for _ in 1:NWARM; f(); end
    t = 0.0
    for _ in 1:NRUNS; t += @elapsed f(); end
    return t / NRUNS * 1000.0
end

function main()
    FFTW.set_num_threads(FFTW_THREADS)
    println("benchmark_pipeline: N=$N, L=$L, n_R=$n_R, FFTW $FFTW_THREADS thread$(FFTW_THREADS > 1 ? "s" : ""), Julia $(Threads.nthreads()) threads, $NRUNS timed runs")
    println("--")
    println()

    cosmo = planck2015()
    A     = normalize_amplitude(cosmo)
    dc    = delta_c(0.0, cosmo)

    cell_size = L / N
    R_arr = exp.(range(log(3.0 * cell_size), log(L / 4.0), length=n_R))
    R_mid = R_arr[n_R ÷ 2 + 1]

    norm_factor = Float32(Float64(N)^1.5 / L^1.5)

    # Pre-allocate all buffers
    rng      = MersenneTwister(42)
    eta      = Array{Float32}(undef, N, N, N)
    out_hat  = Array{ComplexF32}(undef, N÷2+1, N, N)
    work_hat = similar(out_hat)
    delta_R  = Array{Float32}(undef, N, N, N)

    # Build plans with FFTW.MEASURE so plan creation is fast in timed loops
    rfft_plan  = plan_rfft(eta; flags=FFTW.MEASURE)
    irfft_plan = plan_irfft(work_hat, N; flags=FFTW.MEASURE)

    k_mag, _ = make_k_grid(N, L)

    # Pre-build the sqrt_pk LUT (matches what generate_field now does internally)
    k_lo_f32   = Float32(2π / L)
    k_hi_f32   = Float32(sqrt(3.0) * (π * N / L))
    k_step_f32 = (k_hi_f32 - k_lo_f32) / 9_999f0
    sqrt_pk_lut = Vector{Float32}(undef, 10_000)
    for j in 1:10_000
        sqrt_pk_lut[j] = Float32(sqrt(power_spectrum(Float64(k_lo_f32 + (j-1) * k_step_f32), A, cosmo)))
    end

    # Pre-build the tophat LUT at R_mid (matches what smooth_field_into! now does internally)
    k_nyq_f32  = k_mag[end, 1, 1]   # Float32
    x_step_mid = Float32(sqrt(3.0)) * k_nyq_f32 * Float32(R_mid) / 9_999f0
    tophat_lut = Vector{Float32}(undef, 10_000)
    tophat_lut[1] = 1.0f0
    for j in 2:10_000
        tophat_lut[j] = Float32(tophat_window(Float64((j-1) * x_step_mid)))
    end

    # Build a spectrally-shaped delta_hat_g for the per-R benchmarks (linear-k LUT, Float32)
    randn!(rng, eta)
    mul!(out_hat, rfft_plan, eta)
    @inbounds for i in eachindex(k_mag)
        k = k_mag[i]   # Float32
        if k > 0f0
            j  = floor(Int, (k - k_lo_f32) / k_step_f32) + 1
            j  = clamp(j, 1, 9_999)
            t  = (k - k_lo_f32) / k_step_f32 - Float32(j - 1)
            out_hat[i] *= sqrt_pk_lut[j] + t * (sqrt_pk_lut[j+1] - sqrt_pk_lut[j])
        else
            out_hat[i] = zero(ComplexF32)
        end
    end
    delta_hat_g = copy(out_hat)  # frozen shaped field for per-R loops

    R_mid_f32 = Float32(R_mid)
    # Prime work_hat and delta_R at R_mid so per-R benchmarks start from a valid state
    @inbounds for i in eachindex(k_mag)
        work_hat[i] = delta_hat_g[i] * begin
            x = k_mag[i] * R_mid_f32   # Float32
            j = floor(Int, x / x_step_mid) + 1
            j = clamp(j, 1, 9_999)
            t = x / x_step_mid - Float32(j - 1)
            tophat_lut[j] + t * (tophat_lut[j+1] - tophat_lut[j])
        end
    end
    mul!(delta_R, irfft_plan, work_hat)
    delta_R .*= norm_factor

    # --- once per realization ---

    println("ONCE PER REALIZATION:")

    t_kgrid = bench() do
        make_k_grid(N, L)
    end
    @printf("  %-26s %8.2f ms\n", "make_k_grid", t_kgrid)

    t_randn = bench() do
        randn!(rng, eta)
    end
    @printf("  %-26s %8.2f ms\n", "randn N^3", t_randn)

    t_rfft = bench() do
        mul!(out_hat, rfft_plan, eta)
    end
    @printf("  %-26s %8.2f ms\n", "rfft (forward)", t_rfft)

    t_lut_build = bench() do
        for j in 1:10_000
            sqrt_pk_lut[j] = Float32(sqrt(power_spectrum(Float64(k_lo_f32 + (j-1) * k_step_f32), A, cosmo)))
        end
    end
    @printf("  %-26s %8.2f ms   (10K P(k) evals, replaces spectral shaping)\n", "sqrt_pk LUT build", t_lut_build)

    t_shape = bench() do
        @inbounds for i in eachindex(k_mag)
            k = k_mag[i]   # Float32, no conversion
            if k > 0f0
                j  = floor(Int, (k - k_lo_f32) / k_step_f32) + 1
                j  = clamp(j, 1, 9_999)
                t2 = (k - k_lo_f32) / k_step_f32 - Float32(j - 1)
                out_hat[i] *= sqrt_pk_lut[j] + t2 * (sqrt_pk_lut[j+1] - sqrt_pk_lut[j])
            else
                out_hat[i] = zero(ComplexF32)
            end
        end
    end
    @printf("  %-26s %8.2f ms   (linear-k LUT interp, no log(k))\n", "shaping loop (LUT)", t_shape)

    t_plan = bench() do
        plan_irfft(work_hat, N; flags=FFTW.MEASURE)
    end
    @printf("  %-26s %8.2f ms\n", "plan_irfft", t_plan)

    t_gf = bench() do
        generate_field(N, L, A, cosmo; seed=1)
    end
    @printf("  %-26s %8.2f ms   (full function call)\n", "generate_field total", t_gf)

    # --- per smoothing radius ---

    println()
    println("PER SMOOTHING RADIUS (x$n_R for total contribution):")

    t_tophat_build = bench() do
        tophat_lut[1] = 1.0f0
        for j in 2:10_000
            tophat_lut[j] = Float32(tophat_window(Float64((j-1) * x_step_mid)))
        end
    end
    @printf("  %-26s %8.2f ms   (10K tophat evals, replaces first part of window loop)\n", "tophat LUT build", t_tophat_build)

    t_win = bench() do
        @inbounds for i in eachindex(k_mag)
            x  = k_mag[i] * R_mid_f32   # Float32, no conversion
            j  = floor(Int, x / x_step_mid) + 1
            j  = clamp(j, 1, 9_999)
            t2 = x / x_step_mid - Float32(j - 1)
            work_hat[i] = delta_hat_g[i] * (tophat_lut[j] + t2 * (tophat_lut[j+1] - tophat_lut[j]))
        end
    end
    @printf("  %-26s %8.2f ms   (Float32 LUT interp, no Float64 conv)\n", "window loop (LUT)", t_win)

    t_irfft = bench() do
        mul!(delta_R, irfft_plan, work_hat)
    end
    @printf("  %-26s %8.2f ms   mul! with plan\n", "irfft (backward)", t_irfft)

    t_scale = bench() do
        delta_R .*= norm_factor
    end
    @printf("  %-26s %8.2f ms\n", "in-place scale", t_scale)

    t_exc = bench() do
        exceedance_fraction(delta_R, dc)
    end
    @printf("  %-26s %8.2f ms\n", "exceedance_fraction", t_exc)

    t_sk = bench() do
        measure_skewness(delta_R)
    end
    @printf("  %-26s %8.2f ms\n", "measure_skewness", t_sk)

    t_sig = bench() do
        sqrt(sum(x -> Float64(x)^2, delta_R) / length(delta_R))
    end
    @printf("  %-26s %8.2f ms\n", "sigma measurement", t_sig)

    t_sfi = bench() do
        smooth_field_into!(delta_R, work_hat, delta_hat_g, k_mag, R_mid, N, norm_factor, irfft_plan)
    end
    @printf("  --- %-22s %8.2f ms   (window + irfft + scale, cross-check)\n", "smooth_field_into!", t_sfi)

    # --- estimated total ---

    println()
    println("ESTIMATED TOTAL (1 realization, unpaired):")
    t_once  = t_kgrid + t_randn + t_rfft + t_lut_build + t_shape + t_plan
    t_per_r = Float64(n_R) * (t_tophat_build + t_win + t_irfft + t_scale + t_exc + t_sk + t_sig)
    @printf("  once:     %8.2f ms\n", t_once)
    @printf("  %d x R:  %8.2f ms\n", n_R, t_per_r)
    @printf("  total:    %8.2f ms\n", t_once + t_per_r)
end

main()
