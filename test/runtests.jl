using Test
using Random
using FFTW: rfft, irfft

# Load the module from src/
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

cosmo = planck2015()

@testset "FRMF Phase 1 tests" begin

    @testset "Cosmology" begin
        @test cosmo.Omega_m ≈ 0.3175
        @test cosmo.h ≈ 0.6711
        @test rho_bar_m(cosmo) ≈ 2.775e11 * 0.3175 rtol=1e-4
        @test hubble_E(1.0, cosmo) ≈ 1.0 rtol=1e-10   # E(a=1) = 1 by definition
        @test hubble_E(0.5, cosmo) > 1.0               # E grows at high z
    end

    @testset "Transfer function" begin
        # T(k→0) → 1
        @test transfer_function(1e-6, cosmo) ≈ 1.0 rtol=1e-3
        # T(k) must be in (0,1] for all k > 0
        for k in [0.01, 0.1, 1.0, 10.0]
            T = transfer_function(k, cosmo)
            @test 0.0 < T <= 1.0
        end
        # T is monotonically decreasing: T(k1) > T(k2) for k1 < k2
        @test transfer_function(0.01, cosmo) > transfer_function(0.1, cosmo)
        @test transfer_function(0.1, cosmo) > transfer_function(1.0, cosmo)
    end

    @testset "Top-hat window" begin
        # W(0) = 1
        @test tophat_window(0.0) ≈ 1.0
        # Continuity across Taylor cutoff at x=1e-3
        @test tophat_window(1e-3 - 1e-5) ≈ tophat_window(1e-3 + 1e-5) rtol=1e-6
        # W(x) < 1 for x > 0
        @test tophat_window(1.0) < 1.0
        @test tophat_window(0.5) < 1.0
    end

    @testset "Sigma_8 normalization" begin
        A = normalize_amplitude(cosmo)
        sigma8_check = sigma_R(8.0, A, cosmo)
        @test sigma8_check ≈ cosmo.sigma8 rtol=1e-4
    end

    @testset "Growth factor" begin
        # D(z=0) = 1 by normalization
        @test growth_factor(0.0, cosmo) ≈ 1.0 rtol=1e-6
        # D decreases with redshift
        @test growth_factor(0.5, cosmo) < 1.0
        @test growth_factor(1.0, cosmo) < growth_factor(0.5, cosmo)
        # High-z limit: D(z) → a / (1+z) proportional in EdS → D ~ 1/(1+z)
        @test growth_factor(5.0, cosmo) < growth_factor(1.0, cosmo)
    end

    @testset "delta_c" begin
        # At z=0: delta_c = Delta_c / D(0) = 1.686
        @test delta_c(0.0, cosmo) ≈ cosmo.Delta_c rtol=1e-6
        # delta_c grows with z (field must be more overdense to collapse at high z)
        @test delta_c(1.0, cosmo) > delta_c(0.0, cosmo)
    end

    @testset "Mass-radius relation" begin
        rho_m = rho_bar_m(cosmo)
        R = 10.0  # h⁻¹ Mpc
        M = mass_from_R(R, cosmo)
        @test M ≈ (4π/3) * rho_m * R^3 rtol=1e-10
        @test R_from_mass(M, cosmo) ≈ R rtol=1e-10   # round-trip
    end

    @testset "k-grid layout" begin
        N, L = 8, 100.0
        k_mag, k_nyq = make_k_grid(N, L)
        @test size(k_mag) == (N÷2+1, N, N)
        @test k_mag[1, 1, 1] == 0.0                   # k=0 at origin
        @test k_nyq ≈ π * N / L rtol=1e-10
        @test all(k_mag .>= 0.0)
    end

    @testset "GRF variance" begin
        # With N=32 the measured σ_R=8 should be within ~20% of sigma8
        # (small box: large sample variance is expected)
        N, L = 32, 500.0
        A = normalize_amplitude(cosmo)
        delta_hat, norm, k_mag = generate_field(N, L, A, cosmo; seed=1)
        delta_R = smooth_field(delta_hat, k_mag, 8.0, N, L)
        sigma_measured = sqrt(sum(x -> Float64(x)^2, delta_R) / length(delta_R))
        sigma_theory = sigma_R(8.0, A, cosmo)
        @test abs(sigma_measured / sigma_theory - 1.0) < 0.5  # very loose: 1 realization
    end

    @testset "PS exceedance analytical" begin
        A = normalize_amplitude(cosmo)
        # f(>M) should decrease with M
        f1 = ps_exceedance(1e12, 0.0, A, cosmo)
        f2 = ps_exceedance(1e14, 0.0, A, cosmo)
        f3 = ps_exceedance(1e16, 0.0, A, cosmo)
        @test f1 > f2 > f3 > 0.0
        # At very high mass, f → 0
        @test ps_exceedance(1e18, 0.0, A, cosmo) < 1e-10
    end

    @testset "PS HMF positive" begin
        A = normalize_amplitude(cosmo)
        for M in [1e11, 1e13, 1e15]
            @test ps_hmf(M, 0.0, A, cosmo) > 0.0
        end
        # n(M) decreases with M on the exponential tail
        @test ps_hmf(1e13, 0.0, A, cosmo) > ps_hmf(1e15, 0.0, A, cosmo)
    end

    @testset "compute_shoreline Nreal averaging" begin
        N, L = 32, 30.0
        r1 = compute_shoreline(N, L, 0.0, cosmo; Nreal=1, seed=7)
        r2 = compute_shoreline(N, L, 0.0, cosmo; Nreal=2, seed=7)
        # Shape unchanged
        @test length(r1.M) == length(r2.M)
        @test length(r1.n) == length(r2.n)
        # Averaging two distinct seeds must change f
        @test r1.f != r2.f
        # Fractions must be valid probabilities
        @test all(r2.f .>= 0.0)
        @test all(r2.f .<= 1.0)
        # Progress bar path: must run without error
        r3 = compute_shoreline(N, L, 0.0, cosmo; Nreal=2, seed=7, show_progress=true)
        @test r3.f == r2.f
        # s3 fields present and correctly shaped
        @test length(r1.s3_mean) == length(r1.M)
        @test length(r1.s3_std)  == length(r1.M)
        # Nreal=1: s3_std is all zeros
        @test all(r1.s3_std .== 0.0)
        # Nreal=2: s3_std is non-negative; different seeds give different S3
        @test all(r2.s3_std .>= 0.0)
        @test r1.s3_mean != r2.s3_mean
        # n_std: present, correctly shaped
        @test length(r1.n_std) == length(r1.M)
        @test length(r2.n_std) == length(r2.M)
        # Nreal=1: n_std is all zeros
        @test all(r1.n_std .== 0.0)
        # Nreal=2: n_std is non-negative; mean n unchanged (differencing commutes with mean)
        @test all(r2.n_std .>= 0.0)
        @test r2.n ≈ compute_shoreline(N, L, 0.0, cosmo; Nreal=2, seed=7).n rtol=1e-12
        # Custom generator: NG field with fNL=100 differs from Gaussian at same seed
        gen_ng = (N, L, A, c; seed=42) -> generate_ng_field(N, L, A, c, 100.0; seed=seed)
        r_ng = compute_shoreline(N, L, 0.0, cosmo; Nreal=1, seed=7, generator=gen_ng)
        @test length(r_ng.M) == length(r1.M)
        @test r_ng.f != r1.f
    end

    @testset "compute_shoreline paired realizations" begin
        N, L = 32, 30.0

        # Gaussian paired, Nreal=1: s3_mean must be exactly 0 per pair
        # because δ⁻ = −δ⁺ so s3⁻ = −s3⁺ and the pair average cancels.
        rp1 = compute_shoreline(N, L, 0.0, cosmo; Nreal=1, seed=7, paired=true)
        @test all(rp1.s3_mean .== 0.0)
        @test all(rp1.f .>= 0.0)
        @test all(rp1.f .<= 1.0)
        @test all(rp1.s3_std .== 0.0)   # Nreal=1 → std undefined, stored as 0

        # Gaussian paired, Nreal=2: std is non-negative; f differs from Nreal=1
        rp2 = compute_shoreline(N, L, 0.0, cosmo; Nreal=2, seed=7, paired=true)
        @test all(rp2.s3_mean .== 0.0)  # each pair still cancels exactly
        @test all(rp2.s3_std  .== 0.0)  # both pairs give s3=0, so std=0 too
        @test rp1.f != rp2.f            # different number of pairs → different f

        # PNG paired via single generator with anti kwarg: signal preserved (s3_mean ≠ 0)
        fNL = 100.0
        gen_ng = (N,L,A,c; seed=42, anti=false) -> generate_ng_field(N,L,A,c,fNL; seed=seed, anti=anti)
        rp_ng = compute_shoreline(N, L, 0.0, cosmo; Nreal=1, seed=7, paired=true, generator=gen_ng)
        @test length(rp_ng.M) == length(rp1.M)
        @test !all(rp_ng.s3_mean .== 0.0)   # PNG signal survives pairing

        # generate_field anti=true returns exact negation
        A = normalize_amplitude(cosmo)
        dh_g, _, _ = generate_field(N, L, A, cosmo; seed=3)
        dh_g_anti, _, _ = generate_field(N, L, A, cosmo; seed=3, anti=true)
        @test dh_g_anti == -dh_g

        # generate_ng_field anti=true flips linear part only (not a simple negation)
        dh_plus, _, _ = generate_ng_field(N, L, A, cosmo, fNL; seed=3)
        dh_anti, _, _ = generate_ng_field(N, L, A, cosmo, fNL; seed=3, anti=true)
        @test dh_plus != dh_anti               # linear part flipped → different field
        @test dh_plus != -dh_anti              # but not simply negated (quadratic term)
    end

end

@testset "Phase 3: Poisson kernel" begin
    # M(k) > 0 for k > 0
    @test poisson_kernel(0.01, cosmo) > 0.0
    @test poisson_kernel(0.1,  cosmo) > 0.0
    @test poisson_kernel(1.0,  cosmo) > 0.0
    # M(k) is increasing for k in [0.01, 1.0] (well below the turnover at k ~ 5 h/Mpc)
    @test poisson_kernel(0.01, cosmo) < poisson_kernel(0.1, cosmo)
    @test poisson_kernel(0.1,  cosmo) < poisson_kernel(1.0, cosmo)
    # At very small k, T(k) → 1 so M(k) ∝ k²: ratio M(0.001)/M(0.0001) ≈ 100
    r = poisson_kernel(0.001, cosmo) / poisson_kernel(0.0001, cosmo)
    @test r ≈ 100.0 rtol=0.05
end

@testset "Phase 3: generate_ng_field fNL=0 identity" begin
    # With fNL=0 the NG pipeline reduces algebraically to the Gaussian one;
    # smoothed variance should agree to Float32 round-trip precision (~1e-6).
    N, L = 32, 500.0
    A = normalize_amplitude(cosmo)
    dh_g,  _, km = generate_field(N, L, A, cosmo; seed=1)
    dh_ng, _, _  = generate_ng_field(N, L, A, cosmo, 0.0; seed=1)
    delta_g  = smooth_field(dh_g,  km, 8.0, N, L)
    delta_ng = smooth_field(dh_ng, km, 8.0, N, L)
    sigma_g  = sqrt(sum(x -> Float64(x)^2, delta_g)  / length(delta_g))
    sigma_ng = sqrt(sum(x -> Float64(x)^2, delta_ng) / length(delta_ng))
    @test sigma_ng ≈ sigma_g rtol=1e-4
end

@testset "Phase 3: generate_ng_field fNL≠0" begin
    N, L = 32, 500.0
    A = normalize_amplitude(cosmo)
    dh, _, km = generate_ng_field(N, L, A, cosmo, 100.0; seed=3)
    # No NaN/Inf in the Fourier field
    @test all(isfinite, real.(dh))
    @test all(isfinite, imag.(dh))
    # Smoothed field variance is finite and positive
    delta_R = smooth_field(dh, km, 8.0, N, L)
    sigma2 = sum(x -> Float64(x)^2, delta_R) / length(delta_R)
    @test sigma2 > 0.0
    @test isfinite(sigma2)
end

@testset "Phase 3: measure_skewness" begin
    N, L = 32, 500.0
    A = normalize_amplitude(cosmo)
    # Gaussian field: skewness is 0 in expectation; single-realization noise ~ 1/√N³ ≈ 0.006
    dh_g, _, km = generate_field(N, L, A, cosmo; seed=7)
    delta_g = smooth_field(dh_g, km, 8.0, N, L)
    s3_g = measure_skewness(delta_g)
    @test isfinite(s3_g)
    @test abs(s3_g) < 1.0   # loose: 1 realization on small grid
    # NG field: result is finite and well-defined
    dh_ng, _, _ = generate_ng_field(N, L, A, cosmo, 100.0; seed=7)
    delta_ng = smooth_field(dh_ng, km, 8.0, N, L)
    @test isfinite(measure_skewness(delta_ng))
end

@testset "Phase 3: NonGaussian analytical" begin
    A = normalize_amplitude(cosmo)
    R = 5.0   # h⁻¹ Mpc — well within the integral's k range

    # I(R) > 0 (all integrand terms are non-negative in the squeezed limit)
    I = skewness_integral_I(R, A, cosmo; Nk=50, Nmu=10)
    @test I > 0.0
    @test isfinite(I)

    # S3 sign tracks fNL sign
    @test reduced_skewness_s3(R,  100.0, A, cosmo; Nk=50, Nmu=10) > 0.0
    @test reduced_skewness_s3(R, -100.0, A, cosmo; Nk=50, Nmu=10) < 0.0

    # dS3/dlnsig is finite
    dS3 = s3_deriv_dlnsig(R, 100.0, A, cosmo; Nk=50, Nmu=10)
    @test isfinite(dS3)

    # All ratio functions → 1 at fNL=0 (Gaussian limit)
    M = 1e13
    @test ratio_lv(M, 0.0, 0.0, A, cosmo; Nk=50, Nmu=10) ≈ 1.0 rtol=1e-10
    @test ratio_mvj(M, 0.0, 0.0, A, cosmo; Nk=50, Nmu=10) ≈ 1.0 rtol=1e-10
    @test ratio_grossi(M, 0.0, 0.0, A, cosmo; Nk=50, Nmu=10) ≈ 1.0 rtol=1e-4

    # ratio_mvj returns NaN when saddle-point condition fails (very large fNL, low mass)
    # S3 ≈ 1.8e-4 * fNL / σ^0.838; need Dc * S3/3 > 1 → fNL ≈ 3/(Dc*1.8e-4/σ^0.838)
    # At M=1e11, σ ≈ 1.5; fNL=1e5: S3 ≈ 0.17, Dc*S3/3 ≈ 0.1 — not enough
    # Use fNL=1e6 to reliably trigger breakdown
    @test isnan(ratio_mvj(1e11, 0.0, 1e6, A, cosmo; Nk=20, Nmu=5))
end

@testset "growth consistency: n(M) at z == n(M) at z=0 with sigma_8 -> sigma_8*D(z)" begin
    # If D(z) is handled consistently by a barrier, the mass function at redshift z in the
    # standard cosmology must equal the one at z=0 in a cosmology with sigma_8 scaled by D(z):
    # the two are the same physical field (amplitude ~ sqrt(A) ~ sigma_8, so field_2 =
    # D*field_1 at fixed seed), and case 2 is evaluated where D=1 so no growth factor is
    # applied anywhere. This caught the stray D(z) on ESPtau's shear term, which failed it by
    # a factor 2.19 in halo count at z=5. Full-resolution version:
    # scripts/growth_consistency_test.jl.
    c  = planck2015()
    z  = 2.0
    D  = growth_factor(z, c)
    c2 = CosmologyParams(c.Omega_m, c.Omega_b, c.h, c.n_s, c.sigma8*D, c.Delta_c)
    # the setup itself must hold exactly, or the test means nothing
    @test normalize_amplitude(c2)/normalize_amplitude(c) ≈ D^2 rtol=1e-6
    @test rho_bar_m(c2) == rho_bar_m(c)            # same mass grid

    N, L, nR, seed = 48, 40.0, 12, 3
    for (tag, mk) in (("pp_constant",  () -> ConstantBarrier()),
                      ("pp_esptau",    () -> ESPTauBarrier(0.5)),
                      ("pp_deformation", () -> DeformationBarrier(1.0)),
                      ("pp_odetable",  () -> ODETableBarrier(1.0)))
        r1 = compute_pp(N, L, z,   c;  n_R=nR, barrier=mk(), Nreal=1, seed=seed)
        r2 = compute_pp(N, L, 0.0, c2; n_R=nR, barrier=mk(), Nreal=1, seed=seed)
        @test r1.n_halos_mean == r2.n_halos_mean
        for i in eachindex(r1.n)
            (isfinite(r1.n[i]) && isfinite(r2.n[i])) || continue
            @test r1.n[i] ≈ r2.n[i] rtol=1e-6
        end
    end

    # Sensitivity: scaling sigma_8 by the WRONG factor must break the match, otherwise the
    # test above would pass for trivial reasons.
    cbad = CosmologyParams(c.Omega_m, c.Omega_b, c.h, c.n_s, c.sigma8*D^2, c.Delta_c)
    rg = compute_pp(N, L, z,   c;    n_R=nR, barrier=ConstantBarrier(), Nreal=1, seed=seed)
    rb = compute_pp(N, L, 0.0, cbad; n_R=nR, barrier=ConstantBarrier(), Nreal=1, seed=seed)
    @test rg.n_halos_mean != rb.n_halos_mean
end

@testset "ESPtau barrier: the linear shear term carries no D(z)" begin
    # The physical barrier is B_phys = Delta_c + c*tau_phys with tau_phys = Dz*tau_0, and the
    # caller compares it against the z=0 field, so B = B_phys/Dz = Delta_c/Dz + c*tau_0 --
    # the Dz CANCELS on the shear term because it is linear in the field. (Contrast
    # compute_delta_ell!, whose x^1.3557 shape terms are not degree 1 and do keep it.)
    N = 8
    rng = Random.MersenneTwister(11)
    pxx, pyy, pzz = randn(rng, Float32, N,N,N), randn(rng, Float32, N,N,N), randn(rng, Float32, N,N,N)
    pxy, pxz, pyz = randn(rng, Float32, N,N,N), randn(rng, Float32, N,N,N), randn(rng, Float32, N,N,N)
    thr1 = Array{Float32}(undef, N,N,N); thrD = similar(thr1)
    compute_esptau_threshold!(thr1, pxx,pyy,pzz,pxy,pxz,pyz; beta=0.5, Dz=1.0)
    for Dz in (0.5, 0.21)
        compute_esptau_threshold!(thrD, pxx,pyy,pzz,pxy,pxz,pyz; beta=0.5, Dz=Dz)
        # Only the Delta_c piece may move; the shear piece must be identical at every Dz.
        shear1 = thr1 .- 1.686f0
        shearD = thrD .- Float32(1.686/Dz)
        @test maximum(abs.(shearD .- shear1)) < 1e-4 * maximum(abs.(shear1))
    end
    # Spherical cells (traceless part zero) must give exactly Delta_c/Dz.
    z3 = zeros(Float32, 2,2,2); o3 = fill(2.0f0, 2,2,2); out = similar(z3)
    compute_esptau_threshold!(out, o3,o3,o3,z3,z3,z3; beta=0.5, Dz=0.3)
    @test all(x -> isapprox(x, Float32(1.686/0.3); rtol=1e-5), out)
end

@testset "PkTable: tabulated P(k) round-trips the analytic BBKS spectrum" begin
    c0 = planck2015()
    # Tabulate analytic BBKS on the same range/resolution as results/Planck_z99.dat,
    # write it through the file format, read it back, and compare the two pipelines.
    ks = exp.(range(log(1e-4), log(1.1e4), length=928))
    Ps = [FRMF.PowerSpectrum.power_spectrum_unnorm(k, c0) for k in ks]
    n_high = (log(Ps[end]) - log(Ps[end-1])) / (log(ks[end]) - log(ks[end-1]))
    path = tempname() * ".dat"
    save_pk_table(path, ks, Ps; n_s_prim=c0.n_s, n_high=n_high)

    tb = load_pk_table(path)
    @test length(tb.lnk) == 928
    @test tb.n_s_prim ≈ c0.n_s
    @test tb.n_high ≈ n_high
    ct = with_pk_table(c0, tb)

    # In-range P(k): limited only by log-log interpolation on 928 points.
    for k in (1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0, 5.0, 50.0, 500.0)
        @test FRMF.PowerSpectrum.power_spectrum_unnorm(k, ct) ≈
              FRMF.PowerSpectrum.power_spectrum_unnorm(k, c0) rtol=1e-3
    end
    # T(k) must tend to 1 below the table, by construction of the lnT0 anchor.
    @test transfer_function(1e-5, ct) ≈ 1.0 rtol=1e-6
    # Power-law extrapolation on both sides stays close to the analytic continuation.
    @test FRMF.PowerSpectrum.power_spectrum_unnorm(1e-5, ct) ≈
          FRMF.PowerSpectrum.power_spectrum_unnorm(1e-5, c0) rtol=1e-2
    @test FRMF.PowerSpectrum.power_spectrum_unnorm(5e4, ct) ≈
          FRMF.PowerSpectrum.power_spectrum_unnorm(5e4, c0) rtol=5e-2

    # Derived quantities: these are what the rest of FRMF actually consumes.
    A0, At = normalize_amplitude(c0), normalize_amplitude(ct)
    @test At ≈ A0 rtol=1e-3
    for R in (0.5, 2.0, 8.0, 20.0)
        @test sigma_R(R, At, ct) ≈ sigma_R(R, A0, c0) rtol=1e-3
    end
    @test sigma_R(8.0, At, ct) ≈ c0.sigma8 rtol=1e-6   # normalization still lands on σ₈
    rm(path; force=true)
end

@testset "PkTable: the real Planck_z99.dat loads and behaves sanely" begin
    # The table is tracked in the repo, so its absence is a failure rather than a reason
    # to skip -- an `isfile` guard here would silently drop the assertions below.
    f = joinpath(@__DIR__, "..", "results", "Planck_z99.dat")
    @test isfile(f)
    tb = load_pk_table(f)
    @test length(tb.lnk) == 928
    @test issorted(tb.lnk)
    c = with_pk_table(planck2015(), tb)
    A = normalize_amplitude(c)
    @test sigma_R(8.0, A, c) ≈ c.sigma8 rtol=1e-6
    @test transfer_function(1e-6, c) ≈ 1.0 rtol=1e-6
    # σ(R) must fall monotonically with R for any sane spectrum
    s = [sigma_R(R, A, c) for R in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)]
    @test all(diff(s) .< 0)
end

@testset "zero-pad/truncate helpers: exact band-limited round trip" begin
    # Regression test for a bug in which _zeropad_rfft dropped the ky and kz Nyquist planes
    # instead of splitting them half to +N/2 and half to -N/2. It survived for a long time
    # because the only checks were on sigma, which is insensitive to a few high-k planes --
    # but it corrupted the padded field by ~5% (44% on white noise).
    for N in (8, 16)
        f = randn(Random.MersenneTwister(4), Float32, N, N, N)
        X = rfft(f)
        # 1) padding is band-limited upsampling: resampling the even points returns f
        g = irfft(FRMF.GridField._zeropad_rfft(X, N), 2N) .* 8f0
        @test g[1:2:end, 1:2:end, 1:2:end] ≈ f rtol=1e-5
        # 2) truncate is the exact inverse of zeropad
        @test FRMF.GridField._truncate_rfft(FRMF.GridField._zeropad_rfft(X, N), N) ≈ X rtol=1e-5
    end
end

@testset "generate_fk_field: zero_pad" begin
    N, L = 32, 500.0
    A = normalize_amplitude(cosmo)
    # fNL=0 must reduce to the plain Gaussian field, padded or not.
    g, nf, _ = generate_field(N, L, A, cosmo; seed=7)
    for zp in (false, true)
        k0, _, _ = generate_fk_field(N, L, A, cosmo, k -> 0.0; seed=7, zero_pad=zp)
        @test k0 ≈ g rtol=1e-4
    end
    # Constant F(k)=fNL must reproduce generate_ng_field at both settings. Compared in real
    # space: the padded spectra may differ on the Nyquist planes by a non-Hermitian piece
    # that any irfft discards, so the real field is the meaningful comparison.
    for zp in (false, true), fNL in (100.0, 1e4)
        a, nfa, _ = generate_fk_field(N, L, A, cosmo, k -> fNL; seed=7, zero_pad=zp)
        b, _,   _ = generate_ng_field(N, L, A, cosmo, fNL;      seed=7, zero_pad=zp)
        @test irfft(a, N) .* nfa ≈ irfft(b, N) .* nfa rtol=1e-4
    end
end

@testset "Phase 3: zero-padding in generate_ng_field" begin
    N, L = 32, 500.0
    A = normalize_amplitude(cosmo)

    # fNL=0: zero_pad should give same sigma as non-padded (linear pipeline, same modes)
    dh_ng,     _, km = generate_ng_field(N, L, A, cosmo, 0.0; seed=5)
    dh_ng_pad, _, _  = generate_ng_field(N, L, A, cosmo, 0.0; seed=5, zero_pad=true)
    delta_np  = smooth_field(dh_ng,     km, 8.0, N, L)
    delta_pad = smooth_field(dh_ng_pad, km, 8.0, N, L)
    sigma_np  = sqrt(sum(x -> Float64(x)^2, delta_np)  / length(delta_np))
    sigma_pad = sqrt(sum(x -> Float64(x)^2, delta_pad) / length(delta_pad))
    # fNL=0 kills the quadratic term, so the padded path must reduce to the plain Gaussian
    # pipeline exactly -- not merely to ~1%. (It used to differ by ~5% because
    # _zeropad_rfft silently dropped the ky/kz Nyquist planes; see the round-trip testset.)
    @test sigma_pad ≈ sigma_np rtol=1e-4

    # fNL≠0: output is finite and valid
    dh_pad, _, _ = generate_ng_field(N, L, A, cosmo, 100.0; seed=5, zero_pad=true)
    @test all(isfinite, real.(dh_pad))
    @test all(isfinite, imag.(dh_pad))

    # fNL≠0: zero_pad changes S3 (aliasing suppressed → different value)
    dh_nopad, _, km2 = generate_ng_field(N, L, A, cosmo, 500.0; seed=5)
    dh_zpad,  _, _   = generate_ng_field(N, L, A, cosmo, 500.0; seed=5, zero_pad=true)
    s3_nopad = measure_skewness(smooth_field(dh_nopad, km2, 8.0, N, L))
    s3_zpad  = measure_skewness(smooth_field(dh_zpad,  km2, 8.0, N, L))
    @test s3_nopad ≠ s3_zpad   # aliasing correction changes the result

    # anti + zero_pad: linear part flips, quadratic does not (same as non-padded logic)
    dh_p, _, _ = generate_ng_field(N, L, A, cosmo, 100.0; seed=5, zero_pad=true)
    dh_a, _, _ = generate_ng_field(N, L, A, cosmo, 100.0; seed=5, zero_pad=true, anti=true)
    @test dh_p ≠ dh_a           # anti-field differs from plus field
    @test dh_p ≠ -dh_a          # not a simple negation (NG correction survives)
end

@testset "compute_shoreline multi-z" begin
    N, L = 32, 30.0
    z_vec = [0.0, 0.5, 1.0]

    res_vec = compute_shoreline(N, L, z_vec, cosmo; n_R=8, seed=1, Nreal=1)
    res_sc0 = compute_shoreline(N, L, 0.0,   cosmo; n_R=8, seed=1, Nreal=1)
    res_sc1 = compute_shoreline(N, L, 1.0,   cosmo; n_R=8, seed=1, Nreal=1)

    # Vector z → 2D arrays for z-dependent fields
    @test size(res_vec.f)     == (8, 3)
    @test size(res_vec.n)     == (8, 3)
    @test size(res_vec.n_std) == (8, 3)
    @test size(res_vec.nu)    == (8, 3)
    @test length(res_vec.dc)  == 3
    @test res_vec.z           == z_vec

    # z-independent fields remain 1D
    @test length(res_vec.R)                == 8
    @test length(res_vec.sigma_M)          == 8
    @test length(res_vec.sigma_M_measured) == 8
    @test length(res_vec.s3_mean)          == 8

    # Scalar z → 1D arrays (backward compat); no z field
    @test length(res_sc0.f)  == 8
    @test length(res_sc0.n)  == 8
    @test !haskey(res_sc0 |> pairs |> Dict, :z)

    # Multi-z column matches same scalar z run (identical field, same seed)
    @test res_vec.f[:, 1] ≈ res_sc0.f
    @test res_vec.f[:, 3] ≈ res_sc1.f
    @test res_vec.n[:, 1] ≈ res_sc0.n
    @test res_vec.n[:, 3] ≈ res_sc1.n

    # NgtM shapes match n shapes
    @test size(res_vec.NgtM)     == (8, 3)
    @test size(res_vec.NgtM_std) == (8, 3)
    @test length(res_sc0.NgtM)   == 8

    # NgtM is non-negative and decreasing in M
    @test all(res_sc0.NgtM .>= 0)
    @test all(diff(res_sc0.NgtM) .<= 0)

    # NgtM_std = 0 for Nreal=1
    @test all(res_sc0.NgtM_std .== 0)

    # Nreal=2 paired multi-z: n_std and NgtM_std non-zero, shapes correct
    res2 = compute_shoreline(N, L, z_vec, cosmo; n_R=8, seed=1, Nreal=2, paired=true)
    @test size(res2.n_std)    == (8, 3)
    @test size(res2.NgtM_std) == (8, 3)
    @test all(res2.n_std    .>= 0)
    @test all(res2.NgtM_std .>= 0)

    # Shoreline (default): NgtM = rho_m/M * f (no factor of 2)
    rho_m = rho_bar_m(cosmo)
    @test res_sc0.NgtM ≈ rho_m ./ res_sc0.M .* res_sc0.f rtol=1e-10
    # Method A: NgtM = 2*rho_m/M * f
    res_sc0a = compute_exceedance(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1)
    @test res_sc0a.NgtM ≈ 2rho_m ./ res_sc0a.M .* res_sc0a.f rtol=1e-10
end

@testset "shoreline" begin
    N, L = 32, 30.0

    # Basic run (shoreline)
    rs = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1)
    @test all(rs.f .>= 0.0)
    @test all(rs.f .<= 1.0)
    # F_shore decreases with M (more cells claimed at smaller R/lower M)
    @test all(diff(rs.f) .<= 0.0)
    # n >= 0 everywhere
    @test all(rs.n .>= 0.0)
    # NgtM = rho_m/M * f (no factor of 2)
    rho_m = rho_bar_m(cosmo)
    @test rs.NgtM ≈ rho_m ./ rs.M .* rs.f rtol=1e-10

    # Method A and Method B give different results (different physics)
    ra = compute_exceedance(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1)
    @test rs.f != ra.f
    @test rs.n != ra.n

    # Paired shoreline: shapes correct, f in [0,1], n >= 0
    rsp = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=2, paired=true)
    @test all(rsp.f .>= 0.0)
    @test all(rsp.f .<= 1.0)
    @test all(rsp.n .>= 0.0)
    @test all(rsp.n_std .>= 0.0)

    # Multi-z: column consistency
    z_vec = [0.0, 1.0]
    rsv = compute_shoreline(N, L, z_vec, cosmo; n_R=8, seed=1, Nreal=1)
    rs1 = compute_shoreline(N, L, 1.0,   cosmo; n_R=8, seed=1, Nreal=1)
    @test rsv.f[:, 2] ≈ rs1.f
    @test rsv.n[:, 2] ≈ rs1.n

    # Higher z → threshold rises → fewer cells claimed → smaller F_shore at fixed R
    rs_z0 = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1)
    rs_z1 = compute_shoreline(N, L, 1.0, cosmo; n_R=8, seed=1, Nreal=1)
    @test all(rs_z0.f .>= rs_z1.f)
end

@testset "st_barrier" begin
    # ST barrier: B_ST(s) = Δ_c√a(1 + b(s/aΔ_c²)^c), a=0.707, b=0.485, c=0.615
    # At s→0 (large halos): B_ST → Δ_c√a ≈ 1.418 < 1.686  (easier to collapse)
    # At s→∞ (small halos): B_ST grows above 1.686          (harder to collapse)
    @test st_barrier(0.0) ≈ 1.686 * sqrt(0.707) rtol=1e-6
    @test st_barrier(0.0) < 1.686
    # Monotonically increasing in s
    @test st_barrier(0.1) < st_barrier(0.5) < st_barrier(2.0) < st_barrier(10.0)
    # Crossover: B_ST(s) = 1.686 somewhere around s ≈ 0.4
    @test st_barrier(0.1) < 1.686
    @test st_barrier(5.0) > 1.686
end

@testset "STBarrier" begin
    N, L = 32, 30.0
    rst = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=STBarrier())
    # n >= 0 and shapes correct
    @test all(rst.n .>= 0.0)
    @test all(rst.f .>= 0.0)
    @test all(rst.f .<= 1.0)
    @test length(rst.n) == 8
    # ST gives different result from constant barrier (different physics)
    rs = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=ConstantBarrier())
    @test rst.f != rs.f
    # exceedance applies the barrier too: ST differs from the constant barrier.
    ra  = compute_exceedance(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1)
    rat = compute_exceedance(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=STBarrier())
    @test ra.f != rat.f
end

@testset "DiffusingBarrier" begin
    N, L = 32, 30.0
    rs  = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1)
    rsd = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=DiffusingBarrier(0.41))
    # Diffusing barrier gives different results from constant barrier
    @test rs.f != rsd.f
    # f in [0,1], n >= 0, shapes correct
    @test all(rsd.f .>= 0.0)
    @test all(rsd.f .<= 1.0)
    @test all(rsd.n .>= 0.0)
    # Deterministic: same seed gives same result
    rsd2 = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=DiffusingBarrier(0.41))
    @test rsd.f == rsd2.f
    # Paired mode works
    rsdp = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=2, paired=true,
                        barrier=DiffusingBarrier(0.41))
    @test all(rsdp.f .>= 0.0)
    @test all(rsdp.n .>= 0.0)

    # Regression (2026-12-02): the exceedance path must reset the per-cell walk between
    # realizations. Before the fix the walk accumulated across realizations, so an Nreal=2
    # run did not equal the mean of the two single-realization runs (the second realization
    # inherited the first's walk).
    b = DiffusingBarrier(0.41)
    ra  = compute_exceedance(N, L, 0.0, cosmo; n_R=8, seed=5, Nreal=1, barrier=b)
    rb  = compute_exceedance(N, L, 0.0, cosmo; n_R=8, seed=6, Nreal=1, barrier=b)
    rab = compute_exceedance(N, L, 0.0, cosmo; n_R=8, seed=5, Nreal=2, barrier=b)
    @test rab.n ≈ (ra.n .+ rb.n) ./ 2 rtol=1e-6
end

@testset "smt_hmf" begin
    A = normalize_amplitude(cosmo)
    # SMT must be positive
    for M in [1e12, 1e13, 1e14, 1e15]
        @test smt_hmf(M, 0.0, A, cosmo) > 0.0
    end
    # SMT reduces to PS when q=1, p=0, A_smt=0.5
    for M in [1e12, 1e14]
        @test smt_hmf(M, 0.0, A, cosmo; q=1.0, p=0.0, A_smt=0.5) ≈
              ps_hmf(M, 0.0, A, cosmo) rtol=1e-10
    end
    # Decreasing with M on the exponential tail
    @test smt_hmf(1e13, 0.0, A, cosmo) > smt_hmf(1e15, 0.0, A, cosmo)
    # At high masses SMT > PS (shallower exponential cutoff due to q=0.707<1)
    @test smt_hmf(1e15, 0.0, A, cosmo) > ps_hmf(1e15, 0.0, A, cosmo)
end

@testset "symmetric3x3_eigenvalues" begin
    # Diagonal matrix: eigenvalues are the diagonal entries in ascending order
    λ1, λ2, λ3 = symmetric3x3_eigenvalues(3.0, 1.0, 2.0, 0.0, 0.0, 0.0)
    @test λ1 ≈ 1.0 rtol=1e-12
    @test λ2 ≈ 2.0 rtol=1e-12
    @test λ3 ≈ 3.0 rtol=1e-12
    # Trace identity: λ1 + λ2 + λ3 = tr(A)
    a11, a22, a33, a12, a13, a23 = 1.0, 2.0, 3.0, 0.5, 0.3, 0.7
    λ1, λ2, λ3 = symmetric3x3_eigenvalues(a11, a22, a33, a12, a13, a23)
    @test λ1 + λ2 + λ3 ≈ a11 + a22 + a33 rtol=1e-10
    @test λ1 <= λ2 <= λ3
    # Spherical case (scalar multiple of identity): all equal
    λ1, λ2, λ3 = symmetric3x3_eigenvalues(2.0, 2.0, 2.0, 0.0, 0.0, 0.0)
    @test λ1 ≈ 2.0 rtol=1e-12
    @test λ3 ≈ 2.0 rtol=1e-12
    # Generic (Float32) call stays in Float32 -- no silent promotion to Float64 from a bare
    # literal (needed for the GPU broadcast path; see the Float32-vs-Float64 testset below).
    λ1_32, λ2_32, λ3_32 = symmetric3x3_eigenvalues(1.0f0, 2.0f0, 3.0f0, 0.5f0, 0.3f0, 0.7f0)
    @test λ1_32 isa Float32 && λ2_32 isa Float32 && λ3_32 isa Float32
end

@testset "symmetric3x3_eigenvalues: Float32 vs Float64" begin
    # Validates that the GPU/Float32 broadcast path (compute_delta_ell!'s AbstractArray
    # method) is not a precision regression relative to the CPU Float64 path, using
    # realistic Psi_ij values from an actual field plus adversarial near-degenerate matrices
    # (the regime where the Cardano acos(r) branch is most sensitive to roundoff). Bound
    # (1e-3) is ~40x looser than the worst case measured over 30665 matrices during
    # development (2.1e-5), leaving margin while still being a meaningful regression guard.
    using Random: MersenneTwister

    function delta_ell_ref(lam1, lam2, lam3, Δc)
        oblate  = max(lam2 - lam1, zero(lam1))
        prolate = max(2*lam3 - lam2 - lam1, zero(lam1))
        return Δc * (1 + oftype(lam1,0.2809)*oblate^oftype(lam1,1.3557) +
                          oftype(lam1,0.070)*prolate^oftype(lam1,1.41205))
    end

    N, L = 32, 100.0
    A = normalize_amplitude(cosmo)
    dh, norm, k_mag = generate_field(N, L, A, cosmo; seed=3)
    k_mag2, kx3, ky3, kz3 = make_k_grids(N, L)
    k_sq = k_mag2 .^ 2f0
    psi_xx = Array{Float32}(undef, N, N, N)
    psi_yy = similar(psi_xx); psi_zz = similar(psi_xx)
    psi_xy = similar(psi_xx); psi_xz = similar(psi_xx); psi_yz = similar(psi_xx)
    psi_hat  = Array{ComplexF32}(undef, N÷2+1, N, N)
    work_hat = similar(psi_hat)
    using FFTW: plan_irfft, MEASURE
    plan = plan_irfft(psi_hat, N; flags=MEASURE)
    compute_psi_tensor!(psi_xx, psi_yy, psi_zz, psi_xy, psi_xz, psi_yz,
                         work_hat, psi_hat, dh, k_mag, kx3, ky3, kz3, k_sq, 8.0, norm, plan)

    mats = NTuple{6,Float64}[]
    for i in 1:100:length(psi_xx)
        push!(mats, (Float64(psi_xx[i]), Float64(psi_yy[i]), Float64(psi_zz[i]),
                      Float64(psi_xy[i]), Float64(psi_xz[i]), Float64(psi_yz[i])))
    end

    rng = MersenneTwister(7)
    for _ in 1:500   # near-isotropic: tiny asphericity stresses the p<eps branch
        base = randn(rng) * 0.5
        eps = randn(rng) * 1e-6
        push!(mats, (base + eps*randn(rng), base + eps*randn(rng), base + eps*randn(rng),
                      eps*randn(rng), eps*randn(rng), eps*randn(rng)))
    end
    for _ in 1:500   # near-degenerate double root: stresses the acos(r) branch (r -> +/-1)
        l1 = randn(rng); l2 = l1 + randn(rng)*1e-7; l3 = randn(rng)*3
        push!(mats, (l1, l2, l3, randn(rng)*1e-8, randn(rng)*1e-8, randn(rng)*1e-8))
    end

    worst = 0.0
    for (a11, a22, a33, a12, a13, a23) in mats
        l1_64, l2_64, l3_64 = symmetric3x3_eigenvalues(a11, a22, a33, a12, a13, a23)
        l1_32, l2_32, l3_32 = symmetric3x3_eigenvalues(Float32(a11), Float32(a22), Float32(a33),
                                                          Float32(a12), Float32(a13), Float32(a23))
        d64 = delta_ell_ref(l1_64, l2_64, l3_64, 1.686)
        d32 = delta_ell_ref(l1_32, l2_32, l3_32, 1.686f0)
        relerr = abs(Float64(d32) - d64) / max(abs(d64), 1e-30)
        worst = max(worst, relerr)
    end
    @test worst < 1e-3
end

@testset "compute_delta_ell!" begin
    N_t = 4
    psi_xy = zeros(Float32, N_t, N_t, N_t)
    psi_xz = zeros(Float32, N_t, N_t, N_t)
    psi_yz = zeros(Float32, N_t, N_t, N_t)
    delta_ell = Array{Float32}(undef, N_t, N_t, N_t)

    # Spherical limit (λ1=λ2=λ3): both asphericity corrections vanish, so δ_ell = δ_c
    # regardless of the (arbitrary) common eigenvalue -- the formula only depends on shape.
    v_dc = Float32(1.686 / 3)
    psi_dc = fill(v_dc, N_t, N_t, N_t)
    compute_delta_ell!(delta_ell, psi_dc, psi_dc, psi_dc, psi_xy, psi_xz, psi_yz)
    @test all(delta_ell .≈ 1.686f0)

    v1 = Float32(1.0 / 3)
    psi_1 = fill(v1, N_t, N_t, N_t)
    compute_delta_ell!(delta_ell, psi_1, psi_1, psi_1, psi_xy, psi_xz, psi_yz)
    @test all(delta_ell .≈ 1.686f0)

    # Asphericity raises the threshold above δ_c (ellipsoidal collapse harder than spherical)
    psi_xx = fill(Float32(0.4), N_t, N_t, N_t)
    psi_yy = fill(Float32(0.3), N_t, N_t, N_t)
    psi_zz = fill(Float32(0.2), N_t, N_t, N_t)
    compute_delta_ell!(delta_ell, psi_xx, psi_yy, psi_zz, psi_xy, psi_xz, psi_yz)
    @test all(delta_ell .> 1.686f0)

    # factor rescales Δc linearly (spherical case: δ_ell = 1.686*factor)
    compute_delta_ell!(delta_ell, psi_dc, psi_dc, psi_dc, psi_xy, psi_xz, psi_yz; factor=0.84)
    @test all(delta_ell .≈ 1.686f0 * 0.84f0)

    # Threading regression: per-cell varying (non-uniform) inputs must match a plain serial
    # loop over the same formula -- guards against indexing/race bugs in the Threads.@threads
    # parallelization (each cell should depend only on its own six inputs).
    N_t2 = 6
    pxx = randn(Float32, N_t2, N_t2, N_t2) .* 0.3f0
    pyy = randn(Float32, N_t2, N_t2, N_t2) .* 0.3f0
    pzz = randn(Float32, N_t2, N_t2, N_t2) .* 0.3f0
    pxy = randn(Float32, N_t2, N_t2, N_t2) .* 0.1f0
    pxz = randn(Float32, N_t2, N_t2, N_t2) .* 0.1f0
    pyz = randn(Float32, N_t2, N_t2, N_t2) .* 0.1f0
    de_parallel = Array{Float32}(undef, N_t2, N_t2, N_t2)
    compute_delta_ell!(de_parallel, pxx, pyy, pzz, pxy, pxz, pyz; factor=0.84)

    de_serial = Array{Float32}(undef, N_t2, N_t2, N_t2)
    Δc_s = 1.686 * 0.84
    for i in eachindex(de_serial)
        λ1, λ2, λ3 = symmetric3x3_eigenvalues(Float64(pxx[i]), Float64(pyy[i]), Float64(pzz[i]),
                                               Float64(pxy[i]), Float64(pxz[i]), Float64(pyz[i]))
        ob, pr = λ2 - λ1, 2λ3 - λ2 - λ1
        de_serial[i] = Float32(Δc_s * (1.0 + 0.2809*ob^1.3557 + 0.070*pr^1.41205))
    end
    @test de_parallel == de_serial

    # Near-degenerate guard: a matrix with two eigenvalues separated by less than roundoff
    # can make symmetric3x3_eigenvalues return lambda2 very slightly < lambda1 (found via
    # the Float32-vs-Float64 precision test), which would throw a DomainError on
    # oblate^1.3557 without the max(...,0) clamp in compute_delta_ell!. Must not crash.
    psi_deg_xx = fill(Float32(-0.7514633814131022), N_t, N_t, N_t)
    psi_deg_yy = fill(Float32(-0.7514632885236213), N_t, N_t, N_t)
    psi_deg_zz = fill(Float32(-3.75933211881118),    N_t, N_t, N_t)
    psi_deg_xy = fill(Float32(8.736932156219995e-10), N_t, N_t, N_t)
    psi_deg_xz = fill(Float32(-7.265496872576035e-9), N_t, N_t, N_t)
    psi_deg_yz = fill(Float32(-5.25854278839471e-9),  N_t, N_t, N_t)
    compute_delta_ell!(delta_ell, psi_deg_xx, psi_deg_yy, psi_deg_zz,
                        psi_deg_xy, psi_deg_xz, psi_deg_yz)
    @test all(isfinite, delta_ell)
    @test all(delta_ell .>= 1.686f0)
end

@testset "DeformationBarrier" begin
    N, L = 32, 30.0
    # Basic run: f in [0,1], n >= 0, shapes correct
    re = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=DeformationBarrier())
    @test all(re.f .>= 0.0)
    @test all(re.f .<= 1.0)
    @test all(re.n .>= 0.0)
    @test length(re.n) == 8
    # Deterministic: same seed gives same result
    re2 = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=DeformationBarrier())
    @test re.f == re2.f
    # Different from constant-barrier (eigenvalue criterion modifies thresholds)
    rc = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=ConstantBarrier())
    @test re.f != rc.f
    # Paired mode works
    rep = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=2, paired=true,
                       barrier=DeformationBarrier())
    @test all(rep.f .>= 0.0)
    @test all(rep.n .>= 0.0)
end

@testset "barrier_name" begin
    @test barrier_name(ConstantBarrier())      == "constant"
    @test barrier_name(STBarrier())            == "ST"
    @test barrier_name(DiffusingBarrier(0.41)) == "diffusing(D_B=0.41)"
    @test barrier_name(DeformationBarrier())   == "deformation(factor=1.0)"
    @test barrier_name(DeformationBarrier(0.84)) == "deformation(factor=0.84)"
end

@testset "Phase 4: make_fnl_tanh" begin
    A = normalize_amplitude(cosmo)

    F = make_fnl_tanh(1000.0, 5.0, cosmo)
    k0 = 0.05 / cosmo.h

    # F(k0) = fnl0 exactly
    @test F(k0) ≈ 5.0 rtol=1e-6

    # Saturation: F(k >> k0) -> fnl_max
    @test F(1000.0 * k0) ≈ 1000.0 rtol=1e-3

    # IR suppression: F(k << k0) << fnl0
    @test abs(F(1e-4 * k0)) < abs(F(k0))

    # Negative fnl_max
    F_neg = make_fnl_tanh(-1000.0, -5.0, cosmo)
    @test F_neg(k0) ≈ -5.0 rtol=1e-6
    @test F_neg(1000.0 * k0) ≈ -1000.0 rtol=1e-3

    # Error on bad inputs
    @test_throws ErrorException make_fnl_tanh(5.0, 1000.0, cosmo)   # |fnl0| > |fnl_max|
    @test_throws ErrorException make_fnl_tanh(1000.0, -5.0, cosmo)  # opposite signs
end

@testset "Phase 4: generate_fk_field" begin
    N, L = 32, 500.0
    A = normalize_amplitude(cosmo)

    # Constant F = fNL: should match generate_ng_field to Float32 precision
    fNL = 50.0
    F_const = k -> fNL

    dh_fk, nm_fk, km_fk = generate_fk_field(N, L, A, cosmo, F_const; seed=7)
    dh_ng, nm_ng, km_ng  = generate_ng_field(N, L, A, cosmo, fNL; seed=7)

    # Same sigma at a fixed smoothing scale
    d_fk = smooth_field(dh_fk, km_fk, 8.0, N, L)
    d_ng = smooth_field(dh_ng, km_ng, 8.0, N, L)
    σ_fk = sqrt(sum(x -> Float64(x)^2, d_fk) / length(d_fk))
    σ_ng = sqrt(sum(x -> Float64(x)^2, d_ng) / length(d_ng))
    @test σ_fk ≈ σ_ng rtol=1e-4

    # Same S3
    @test measure_skewness(d_fk) ≈ measure_skewness(d_ng) rtol=1e-4

    # Tanh model: output is finite, S3 differs from zero (non-Gaussian)
    F_tanh = make_fnl_tanh(1000.0, 5.0, cosmo)
    dh_t, _, km_t = generate_fk_field(N, L, A, cosmo, F_tanh; seed=7)
    @test all(isfinite, real.(dh_t))
    d_t = smooth_field(dh_t, km_t, 8.0, N, L)
    @test measure_skewness(d_t) ≠ 0.0

    # anti=true: linear part flips, quadratic does not
    dh_p, _, _ = generate_fk_field(N, L, A, cosmo, F_tanh; seed=7)
    dh_a, _, _ = generate_fk_field(N, L, A, cosmo, F_tanh; seed=7, anti=true)
    @test dh_p ≠ dh_a
    @test dh_p ≠ -dh_a
end

@testset "Phase 4: skewness_integrals_running" begin
    A = normalize_amplitude(cosmo)
    R = 5.0   # h-1 Mpc

    fNL = 100.0
    F_const = k -> fNL

    # Self-consistency: constant F -> 2(I_A + 2*I_B) = 6*fNL*I
    # Tolerance ~5%: I_A and I_B cover different k-triangle ranges on a
    # finite log-k grid, so exact equality only holds in the continuum limit.
    I_ref = skewness_integral_I(R, A, cosmo; Nk=60, Nmu=10)
    I_A, I_B = skewness_integrals_running(R, F_const, A, cosmo; Nk=60, Nmu=10)
    @test 2(I_A + 2I_B) ≈ 6fNL * I_ref rtol=0.05

    # S3_running matches reduced_skewness_s3 for constant F (same caveat)
    s3_const   = reduced_skewness_s3(R, fNL, A, cosmo; Nk=60, Nmu=10)
    s3_running = reduced_skewness_s3_running(R, F_const, A, cosmo; Nk=60, Nmu=10)
    @test s3_running ≈ s3_const rtol=0.05

    # Tanh model: S3 is finite and non-zero
    F_tanh = make_fnl_tanh(1000.0, 5.0, cosmo)
    s3_tanh = reduced_skewness_s3_running(R, F_tanh, A, cosmo; Nk=60, Nmu=10)
    @test isfinite(s3_tanh)
    @test s3_tanh ≠ 0.0

    # Ratio functions return finite values
    M = 1e13
    @test isfinite(ratio_lv_running(M, 0.0, F_tanh, A, cosmo; Nk=40, Nmu=8))
    @test isfinite(ratio_mvj_running(M, 0.0, F_tanh, A, cosmo; Nk=40, Nmu=8))
    @test isfinite(ratio_grossi_running(M, 0.0, F_tanh, A, cosmo; Nk=40, Nmu=8))

    # Gaussian limit: F = 0 -> ratio = 1
    F_zero = k -> 0.0
    @test ratio_lv_running(M, 0.0, F_zero, A, cosmo; Nk=20, Nmu=6) ≈ 1.0 atol=1e-10
    @test ratio_mvj_running(M, 0.0, F_zero, A, cosmo; Nk=20, Nmu=6) ≈ 1.0 atol=1e-10
end

@testset "Phase 5: make_fnl_step" begin
    cosmo = planck2015()
    A     = normalize_amplitude(cosmo)

    # UV step (direction=+1, defaults: alpha=1, sigma=0.1, k_min=0.15)
    F_uv = make_fnl_step(100.0)
    # At centre k_min: tanh(0) = 0, so F = fNL/(1+alpha) = 50
    @test F_uv(0.15) ≈ 50.0 atol=1e-10
    # 10 sigma above k_min: tanh(10) ≈ 1, so F ≈ fNL
    @test F_uv(0.15 + 10 * 0.1) ≈ 100.0 rtol=1e-4
    # Monotonically increasing
    @test F_uv(0.05) < F_uv(0.15) < F_uv(0.5)

    # IR step (direction=-1): mirror image
    F_ir = make_fnl_step(100.0; direction=-1)
    @test F_ir(0.15) ≈ 50.0 atol=1e-10
    @test F_ir(0.15 + 10 * 0.1) ≈ 0.0 atol=1e-4  # ~0 far above k_min
    @test F_ir(0.05) > F_ir(0.15) > F_ir(0.5)     # monotonically decreasing

    # UV + IR are symmetric around k_min
    @test F_uv(0.2) + F_ir(0.2) ≈ 100.0 atol=1e-10

    # Negative fNL flips sign
    @test make_fnl_step(-100.0)(0.15 + 10 * 0.1) < 0.0

    # Invalid direction
    @test_throws ErrorException make_fnl_step(100.0; direction=0)

    @test isfinite(ratio_lv_running(1e13, 0.0, F_uv, A, cosmo; Nk=40, Nmu=8))
end

@testset "Phase 5: make_fnl_powerlaw" begin
    cosmo = planck2015()
    A     = normalize_amplitude(cosmo)

    F = make_fnl_powerlaw(100.0, 1.0)    # linear in k, pivot 0.1 h/Mpc
    @test F(0.1)  ≈ 100.0 atol=1e-10    # F = fNL at pivot
    @test F(0.2)  ≈ 200.0 atol=1e-10    # doubles when k doubles (n=1)
    @test F(0.05) ≈  50.0 atol=1e-10

    # Negative spectral index: larger F at large scales
    F_neg = make_fnl_powerlaw(100.0, -1.0)
    @test F_neg(0.05) > F_neg(0.1) > F_neg(0.2)

    # Custom pivot
    F_piv = make_fnl_powerlaw(100.0, 2.0; k_pivot=0.2)
    @test F_piv(0.2) ≈ 100.0 atol=1e-10
    @test F_piv(0.4) ≈ 400.0 atol=1e-10  # 2x k → 4x F for n=2

    @test isfinite(ratio_lv_running(1e13, 0.0, F, A, cosmo; Nk=40, Nmu=8))
end

@testset "Phase 5: make_fnl_gaussian" begin
    cosmo = planck2015()
    A     = normalize_amplitude(cosmo)

    F = make_fnl_gaussian(100.0, 0.1)     # peak at k0=0.1 h/Mpc, sigma_lnk=1.0
    @test F(0.1)             ≈ 100.0 atol=1e-10           # peak
    @test F(0.1 * exp(1.0))  ≈ 100.0 * exp(-0.5) rtol=1e-10  # 1-sigma point
    @test F(1e-6) < 1e-10                                  # negligible far below peak
    @test F(1e4)  < 1e-10                                  # negligible far above peak

    # Narrower peak: same 1-sigma value, smaller tails
    F_narrow = make_fnl_gaussian(100.0, 0.1; sigma_lnk=0.1)
    @test F_narrow(0.1 * exp(0.1)) ≈ 100.0 * exp(-0.5) rtol=1e-10
    @test F_narrow(0.1 * exp(1.0)) < F(0.1 * exp(1.0))   # narrower → smaller at 1 dex

    @test isfinite(ratio_lv_running(1e13, 0.0, F, A, cosmo; Nk=40, Nmu=8))
end

@testset "ICs: ng_whitenoise" begin
    using FFTW: rfft
    using Statistics: mean, std
    N, L = 32, 30.0
    A = normalize_amplitude(cosmo)

    # Gaussian field: deconvolution returns approximately N(0,1) white noise
    dh_g, norm_g, _ = generate_field(N, L, A, cosmo; seed=7)
    wn = ng_whitenoise(dh_g, A, cosmo, N, L)
    @test size(wn) == (N, N, N)
    @test eltype(wn) == Float32
    @test abs(mean(wn)) < 0.1
    @test abs(std(wn) - 1.0) < 0.15

    # Roundtrip: rfft(wn) * sqrt(P(k)) ≈ dh_g
    k_mag, _ = make_k_grid(N, L)
    wn_hat = rfft(wn)
    recon = similar(dh_g)
    for i in eachindex(k_mag)
        k = Float64(k_mag[i])
        recon[i] = k > 0.0 ? wn_hat[i] * Float32(sqrt(power_spectrum(k, A, cosmo))) :
                              zero(ComplexF32)
    end
    @test recon ≈ dh_g rtol=1e-4

    # NG field (fNL=100): output differs from Gaussian case
    fNL = 100.0
    dh_ng, _, _ = generate_ng_field(N, L, A, cosmo, fNL; seed=7)
    wn_ng = ng_whitenoise(dh_ng, A, cosmo, N, L)
    @test size(wn_ng) == (N, N, N)
    @test wn_ng != wn
end

@testset "ICs: write_ginnungagap_wn" begin
    using HDF5: h5open
    N = 16
    wn = randn(Float32, N, N, N)
    fname = tempname() * ".h5"
    write_ginnungagap_wn(fname, wn)
    h5open(fname, "r") do f
        @test haskey(f, "wn")
        ds = f["wn"]
        @test size(ds) == (N, N, N)
        @test eltype(read(ds)) == Float32
        @test length(keys(f)) == 1        # only "wn", no other datasets/groups
    end
    rm(fname)
end

@testset "is_local_max26" begin
    N = 8
    delta_R = zeros(Float32, N, N, N)
    delta_R .= 1.0f0
    delta_R[4, 4, 4] = 5.0f0   # single peak, interior
    @test is_local_max26(delta_R, 4, 4, 4, N)
    @test !is_local_max26(delta_R, 3, 4, 4, N)   # neighbor of the peak: not a max
    @test !is_local_max26(delta_R, 1, 1, 1, N)   # flat region: no strict max

    # Periodic wraparound: peak at the grid corner must see wrapped neighbors
    delta_R2 = zeros(Float32, N, N, N)
    delta_R2 .= 1.0f0
    delta_R2[1, 1, 1] = 5.0f0
    @test is_local_max26(delta_R2, 1, 1, 1, N)
    @test !is_local_max26(delta_R2, N, N, N, N)   # wrapped neighbor of the corner peak

    # Two equal adjacent values: neither is a strict max (ties don't count)
    delta_R3 = zeros(Float32, N, N, N)
    delta_R3 .= 1.0f0
    delta_R3[4, 4, 4] = 5.0f0
    delta_R3[5, 4, 4] = 5.0f0
    @test !is_local_max26(delta_R3, 4, 4, 4, N)
    @test !is_local_max26(delta_R3, 5, 4, 4, N)
end

@testset "bin_halo_catalog" begin
    M_grid = exp10.(range(12.0, 14.0, length=5))   # log-uniform, 5 points
    V = 1000.0

    # Empty catalog: all bins zero (not NaN)
    n_empty = bin_halo_catalog(Float64[], V, M_grid)
    @test all(n_empty .== 0.0)
    @test length(n_empty) == 5

    # Masses placed exactly at grid centers land in their own bin
    masses = fill(M_grid[3], 10)
    n = bin_halo_catalog(masses, V, M_grid)
    dlnM = log(M_grid[end] / M_grid[1]) / (length(M_grid) - 1)
    @test n[3] ≈ 10 / (V * dlnM) rtol=1e-10
    @test all(n[[1, 2, 4, 5]] .== 0.0)

    # Out-of-range masses (below the first bin edge) are dropped, not misbinned
    n_oor = bin_halo_catalog([M_grid[1] / 1e6], V, M_grid)
    @test all(n_oor .== 0.0)
end

@testset "compute_pp basics" begin
    N, L = 32, 100.0

    # Basic run: n >= 0, shapes correct, deterministic for a fixed seed
    r1 = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.5)
    @test length(r1.M) == 10
    @test length(r1.n) == 10
    @test all(r1.n .>= 0.0)
    @test all(r1.n_std .== 0.0)   # Nreal=1 -> std undefined, stored as 0
    @test r1.n_halos_mean >= 0.0
    @test r1.f_min == 0.5
    @test r1.dc ≈ delta_c(0.0, cosmo) rtol=1e-10

    r1b = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.5)
    @test r1.n == r1b.n   # deterministic: same seed -> same catalog -> same binning

    # Different seed changes the catalog
    r2 = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=7, Nreal=1, f_min=0.5)
    @test r1.n != r2.n

    # Nreal averaging: std present, mean over the 2-realization run need not match
    # either individual realization exactly, but must stay a valid (non-negative) density.
    r3 = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=2, f_min=0.5)
    @test all(r3.n .>= 0.0)
    @test all(r3.n_std .>= 0.0)

    # f_min sensitivity: a fully permissive threshold (f_min=0) never discards a
    # candidate for insufficient overlap, so it can only accept more (or equal) halos
    # than a stricter threshold on the same field.
    r_permissive = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.0)
    r_strict     = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.9)
    @test r_permissive.n_halos_mean >= r_strict.n_halos_mean

    # Higher z -> higher threshold -> harder to collapse -> fewer/no more halos
    r_z0 = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.5)
    r_z1 = compute_pp(N, L, 1.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.5)
    @test r_z1.n_halos_mean <= r_z0.n_halos_mean
end

@testset "compute_pp: paired realizations" begin
    N, L = 32, 100.0

    # paired=true must average the "+"/anti-field catalogs, matching compute_shoreline's
    # paired convention (Nreal counts *pairs*, not individual field evaluations).
    r_paired = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.5, paired=true)
    @test all(r_paired.n .>= 0.0)
    @test r_paired.n_halos_mean >= 0.0

    # Manually reproduce the average from the two unpaired halves and check it matches
    # exactly (deterministic given the same seeds).
    r_plus  = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.5)
    r_minus = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.5,
                          generator=(N,L,A,c; seed=42, anti=false) -> generate_field(N,L,A,c; seed=seed, anti=true))
    @test r_paired.n ≈ (r_plus.n .+ r_minus.n) ./ 2
    @test r_paired.n_halos_mean ≈ (r_plus.n_halos_mean + r_minus.n_halos_mean) / 2

    # Deterministic: same seed -> same pair -> same result
    r_paired2 = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.5, paired=true)
    @test r_paired.n == r_paired2.n

    # Nreal=2 paired: two pairs (4 field evaluations total), shapes/non-negativity hold
    r_paired_n2 = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=2, f_min=0.5, paired=true)
    @test all(r_paired_n2.n .>= 0.0)
    @test all(r_paired_n2.n_std .>= 0.0)

    # Paired mode also works with the nonlinear-threshold barriers (thr === nothing path)
    r_paired_p4 = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.5,
                              paired=true, barrier=ODETableBarrier())
    @test all(r_paired_p4.n .>= 0.0)
end

@testset "compute_psi_tensor!" begin
    using FFTW: plan_irfft, MEASURE
    N, L = 16, 100.0
    A = normalize_amplitude(cosmo)
    dh, norm, k_mag = generate_field(N, L, A, cosmo; seed=5)
    k_mag2, kx3, ky3, kz3 = make_k_grids(N, L)
    k_sq = k_mag2 .^ 2f0
    psi_xx = Array{Float32}(undef, N, N, N)
    psi_yy = similar(psi_xx); psi_zz = similar(psi_xx)
    psi_xy = similar(psi_xx); psi_xz = similar(psi_xx); psi_yz = similar(psi_xx)
    psi_hat  = Array{ComplexF32}(undef, N÷2+1, N, N)
    work_hat = similar(psi_hat)
    plan = plan_irfft(psi_hat, N; flags=MEASURE)
    R = 8.0
    compute_psi_tensor!(psi_xx, psi_yy, psi_zz, psi_xy, psi_xz, psi_yz,
                         work_hat, psi_hat, dh, k_mag, kx3, ky3, kz3, k_sq, R, norm, plan)

    # Trace identity (Section 3.4): psi_xx+psi_yy+psi_zz == delta_R
    delta_R = smooth_field(dh, k_mag, R, N, L)
    @test maximum(abs.(psi_xx .+ psi_yy .+ psi_zz .- delta_R)) < 1f-3

    # Matches DeformationBarrier's own (now shared) computation exactly
    b = DeformationBarrier()
    sigma_arr = [sigma_R(R, A, cosmo)]
    setup!(b, N, L, sigma_arr)
    compute_step!(b, dh, k_mag, norm, 1, sigma_arr, R)
    @test b.psi_xx == psi_xx
    @test b.psi_yy == psi_yy
    @test b.psi_zz == psi_zz
    @test b.psi_xy == psi_xy
    @test b.psi_xz == psi_xz
    @test b.psi_yz == psi_yz
end

@testset "compute_esptau_threshold!" begin
    N_t = 4
    zero_arr = zeros(Float32, N_t, N_t, N_t)
    thr = Array{Float32}(undef, N_t, N_t, N_t)

    # Spherical limit (psi_xx=psi_yy=psi_zz, off-diag=0): tr[Psibar^2]=0 -> thr=delta_c,
    # independent of the common eigenvalue's magnitude.
    v = fill(Float32(0.3), N_t, N_t, N_t)
    compute_esptau_threshold!(thr, v, v, v, zero_arr, zero_arr, zero_arr)
    @test all(thr .≈ 1.686f0)
    v2 = fill(Float32(-1.2), N_t, N_t, N_t)
    compute_esptau_threshold!(thr, v2, v2, v2, zero_arr, zero_arr, zero_arr)
    @test all(thr .≈ 1.686f0)

    # Asphericity raises the threshold above delta_c
    psi_xx = fill(Float32(0.4), N_t, N_t, N_t)
    psi_yy = fill(Float32(0.3), N_t, N_t, N_t)
    psi_zz = fill(Float32(0.2), N_t, N_t, N_t)
    compute_esptau_threshold!(thr, psi_xx, psi_yy, psi_zz, zero_arr, zero_arr, zero_arr)
    @test all(thr .> 1.686f0)

    # beta rescales the excess (thr - delta_c) linearly
    thr1 = copy(thr)
    compute_esptau_threshold!(thr1, psi_xx, psi_yy, psi_zz, zero_arr, zero_arr, zero_arr; beta=1.0)
    thr_half = copy(thr1)
    compute_esptau_threshold!(thr_half, psi_xx, psi_yy, psi_zz, zero_arr, zero_arr, zero_arr; beta=0.5)
    @test all((thr1 .- 1.686f0) ./ (thr_half .- 1.686f0) .≈ 2.0f0)
end

@testset "ESPTauBarrier: tau is chi(5)-distributed for Gaussian ICs" begin
    # Verifies the tau normalization derived in Barrier.ESPTauBarrier's docstring:
    # tau^2 = (15/2) tr[Psibar^2] / sigma_0T^2 should have E[tau^2] = 5 (chi(5): sum of
    # 5 unit-variance squared Gaussians) for a Gaussian field, with no free parameters
    # -- catches a normalization-constant error that the fixed spherical-limit tests above
    # cannot catch (those are insensitive to any overall rescaling of tau).
    using FFTW: plan_irfft, MEASURE
    using Statistics: mean
    N, L = 64, 100.0
    A = normalize_amplitude(cosmo)
    dh, norm, k_mag = generate_field(N, L, A, cosmo; seed=11)
    k_mag2, kx3, ky3, kz3 = make_k_grids(N, L)
    k_sq = k_mag2 .^ 2f0
    psi_xx = Array{Float32}(undef, N, N, N)
    psi_yy = similar(psi_xx); psi_zz = similar(psi_xx)
    psi_xy = similar(psi_xx); psi_xz = similar(psi_xx); psi_yz = similar(psi_xx)
    psi_hat  = Array{ComplexF32}(undef, N÷2+1, N, N)
    work_hat = similar(psi_hat)
    plan = plan_irfft(psi_hat, N; flags=MEASURE)
    R = 8.0
    compute_psi_tensor!(psi_xx, psi_yy, psi_zz, psi_xy, psi_xz, psi_yz,
                         work_hat, psi_hat, dh, k_mag, kx3, ky3, kz3, k_sq, R, norm, plan)

    delta_R    = smooth_field(dh, k_mag, R, N, L)
    sigma_meas = sqrt(sum(x -> Float64(x)^2, delta_R) / length(delta_R))

    tr_psi2 = Float64.(psi_xx).^2 .+ Float64.(psi_yy).^2 .+ Float64.(psi_zz).^2 .+
              2 .* (Float64.(psi_xy).^2 .+ Float64.(psi_xz).^2 .+ Float64.(psi_yz).^2)
    trace      = Float64.(psi_xx) .+ Float64.(psi_yy) .+ Float64.(psi_zz)
    tr_psibar2 = tr_psi2 .- trace .^ 2 ./ 3
    tau2       = 7.5 .* tr_psibar2 ./ sigma_meas^2

    @test all(tau2 .>= 0.0)
    @test mean(tau2) ≈ 5.0 rtol=0.05
end

@testset "ESPTauBarrier in compute_shoreline" begin
    N, L = 32, 30.0
    re = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=ESPTauBarrier())
    @test all(re.f .>= 0.0)
    @test all(re.f .<= 1.0)
    @test all(re.n .>= 0.0)
    @test length(re.n) == 8
    # Deterministic: same seed gives same result
    re2 = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=ESPTauBarrier())
    @test re.f == re2.f
    # Different from constant-barrier (shear-dependent threshold modifies the barrier)
    rc = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=ConstantBarrier())
    @test re.f != rc.f
    # Paired mode works
    rep = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=2, paired=true,
                       barrier=ESPTauBarrier())
    @test all(rep.f .>= 0.0)
    @test all(rep.n .>= 0.0)

    @test barrier_name(ESPTauBarrier())             == "esptau(beta=0.5, factor=1.0)"
    @test barrier_name(ESPTauBarrier(1.0))          == "esptau(beta=1.0, factor=1.0)"
    @test barrier_name(ESPTauBarrier(0.5, 0.84))    == "esptau(beta=0.5, factor=0.84)"
end

@testset "ESPTauBarrier: factor is a pure height multiplier" begin
    # factor=0.84 must rescale the WHOLE threshold (both the Delta_c/Dz term and the shear
    # term) by 0.84, matching DeformationBarrier/ODETableBarrier's amplitude-factor convention.
    N_t = 4
    psi_xx = randn(Float32, N_t, N_t, N_t); psi_yy = randn(Float32, N_t, N_t, N_t)
    psi_zz = randn(Float32, N_t, N_t, N_t); psi_xy = randn(Float32, N_t, N_t, N_t)
    psi_xz = randn(Float32, N_t, N_t, N_t); psi_yz = randn(Float32, N_t, N_t, N_t)
    thr1   = Array{Float32}(undef, N_t, N_t, N_t)
    thr084 = Array{Float32}(undef, N_t, N_t, N_t)
    compute_esptau_threshold!(thr1,   psi_xx, psi_yy, psi_zz, psi_xy, psi_xz, psi_yz; factor=1.0)
    compute_esptau_threshold!(thr084, psi_xx, psi_yy, psi_zz, psi_xy, psi_xz, psi_yz; factor=0.84)
    @test thr084 ≈ 0.84f0 .* thr1 rtol=1e-5
end

@testset "ODETableBarrier in compute_shoreline" begin
    N, L = 32, 30.0
    re = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=ODETableBarrier())
    @test all(re.f .>= 0.0)
    @test all(re.f .<= 1.0)
    @test all(re.n .>= 0.0)
    @test length(re.n) == 8
    # Deterministic: same seed gives same result
    re2 = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=ODETableBarrier())
    @test re.f == re2.f
    # Different from constant-barrier and from the Sandvik (deformation) barrier (Sec 12.7:
    # the two closed-form thresholds differ by a few percent even where Sandvik is most
    # accurate, so the resulting fields differ)
    rc = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=ConstantBarrier())
    @test re.f != rc.f
    rd = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=DeformationBarrier())
    @test re.f != rd.f
    # Paired mode works
    rep = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=2, paired=true,
                       barrier=ODETableBarrier())
    @test all(rep.f .>= 0.0)
    @test all(rep.n .>= 0.0)

    @test barrier_name(ODETableBarrier())     == "odetable(factor=1.0)"
    @test barrier_name(ODETableBarrier(0.84)) == "odetable(factor=0.84)"
end

@testset "Redshift-dependent shear barriers: Dz folded into the nonlinear reduction" begin
    # Regression tests for the bug fixed 2026-08-24: DeformationBarrier/ODETableBarrier/
    # ESPTauBarrier's thresholds are nonlinear (non-homogeneous-degree-1) functions of the
    # local field, so D(z) must be folded into the reduction (scaling the eigenvalue
    # differences / shear tensor before the fractional powers / sqrt), not applied as a
    # uniform 1/D(z) divisor on the finished z=0 threshold. See GridField.compute_delta_ell!'s
    # docstring and FRMF_project.md Sec 3.4 for the derivation.
    N_t = 5
    pxx = randn(Float32, N_t, N_t, N_t) .* 0.3f0
    pyy = randn(Float32, N_t, N_t, N_t) .* 0.3f0
    pzz = randn(Float32, N_t, N_t, N_t) .* 0.3f0
    pxy = randn(Float32, N_t, N_t, N_t) .* 0.1f0
    pxz = randn(Float32, N_t, N_t, N_t) .* 0.1f0
    pyz = randn(Float32, N_t, N_t, N_t) .* 0.1f0
    Dz  = 0.5

    @testset "Dz=1.0 reduces to the original (undated) formula" begin
        out_new = Array{Float32}(undef, N_t, N_t, N_t)
        out_old = Array{Float32}(undef, N_t, N_t, N_t)
        compute_delta_ell!(out_new, pxx, pyy, pzz, pxy, pxz, pyz; factor=0.84, Dz=1.0)
        compute_delta_ell!(out_old, pxx, pyy, pzz, pxy, pxz, pyz; factor=0.84)
        @test out_new == out_old

        compute_delta_ell_e2!(out_new, pxx, pyy, pzz, pxy, pxz, pyz; factor=0.84, Dz=1.0)
        compute_delta_ell_e2!(out_old, pxx, pyy, pzz, pxy, pxz, pyz; factor=0.84)
        @test out_new == out_old

        compute_esptau_threshold!(out_new, pxx, pyy, pzz, pxy, pxz, pyz; beta=0.7, Dz=1.0)
        compute_esptau_threshold!(out_old, pxx, pyy, pzz, pxy, pxz, pyz; beta=0.7)
        @test out_new == out_old
    end

    @testset "Dz != 1.0: correct formula vs. the old (buggy) whole-array divide" begin
        # The correct z-dependent threshold (Dz folded into the shape terms) must differ
        # from naively scaling the z=0 threshold by 1/Dz -- if this test ever finds them
        # equal, the fix has regressed back to the old (physically wrong) behavior.
        thr_correct = Array{Float32}(undef, N_t, N_t, N_t)
        thr_z0      = Array{Float32}(undef, N_t, N_t, N_t)
        compute_delta_ell!(thr_correct, pxx, pyy, pzz, pxy, pxz, pyz; factor=1.0, Dz=Dz)
        compute_delta_ell!(thr_z0,      pxx, pyy, pzz, pxy, pxz, pyz; factor=1.0)
        thr_naive = thr_z0 ./ Float32(Dz)
        @test !(thr_correct ≈ thr_naive)
        # Corrected threshold must still reduce to delta_c/Dz at the spherical limit.
        v_dc = Float32(1.686 / 3)
        psi_dc = fill(v_dc, N_t, N_t, N_t)
        zero_arr = zeros(Float32, N_t, N_t, N_t)
        thr_sph = Array{Float32}(undef, N_t, N_t, N_t)
        compute_delta_ell!(thr_sph, psi_dc, psi_dc, psi_dc, zero_arr, zero_arr, zero_arr; Dz=Dz)
        @test all(thr_sph .≈ Float32(1.686 / Dz))

        # Same check for the E2/T_fit reduction.
        compute_delta_ell_e2!(thr_correct, pxx, pyy, pzz, pxy, pxz, pyz; factor=1.0, Dz=Dz)
        compute_delta_ell_e2!(thr_z0,      pxx, pyy, pzz, pxy, pxz, pyz; factor=1.0)
        thr_naive = thr_z0 ./ Float32(Dz)
        @test !(thr_correct ≈ thr_naive)

        # Same check for ESPTau's additive shear term.
        compute_esptau_threshold!(thr_correct, pxx, pyy, pzz, pxy, pxz, pyz; beta=0.5, Dz=Dz)
        compute_esptau_threshold!(thr_z0,      pxx, pyy, pzz, pxy, pxz, pyz; beta=0.5)
        thr_naive = thr_z0 ./ Float32(Dz)
        @test !(thr_correct ≈ thr_naive)
        thr_esp_sph = Array{Float32}(undef, N_t, N_t, N_t)
        compute_esptau_threshold!(thr_esp_sph, psi_dc, psi_dc, psi_dc, zero_arr, zero_arr, zero_arr; Dz=Dz)
        @test all(thr_esp_sph .≈ Float32(1.686 / Dz))
    end

    @testset "compute_step!/compute_threshold! contract" begin
        N, L = 16, 100.0
        A = normalize_amplitude(cosmo)
        dh, norm, k_mag = generate_field(N, L, A, cosmo; seed=5)
        R = 8.0
        sigma_arr = [sigma_R(R, A, cosmo)]

        for (BarrierT,) in ((DeformationBarrier,), (ODETableBarrier,), (ESPTauBarrier,))
            b = BarrierT()
            setup!(b, N, L, sigma_arr)
            reset!(b, 1, 42)
            # compute_step! only does the R-dependent, z-independent tensor computation
            # now -- it must return nothing for these three barrier types.
            thr = compute_step!(b, dh, k_mag, norm, 1, sigma_arr, R)
            @test thr === nothing
            # compute_threshold! at Dz=1.0 must match calling the old-style reduction
            # directly on the barrier's cached tensor state.
            # compute_threshold! returns a reference to the barrier's own scratch buffer
            # (reused/overwritten on the next call), so a snapshot to compare against a
            # second call must be copied.
            thr_z0 = copy(compute_threshold!(b, 1, sigma_arr, R, 1.0))
            @test all(isfinite, thr_z0)
            thr_z1 = compute_threshold!(b, 1, sigma_arr, R, 0.5)
            @test all(isfinite, thr_z1)
            @test !(thr_z0 ≈ thr_z1)
        end
    end

    @testset "compute_shoreline: vector-z matches scalar-z for shear barriers (z>0)" begin
        # Mirrors the "compute_shoreline multi-z" test pattern, but for a barrier that needed
        # the compute_step!/compute_threshold! split -- makes sure both the amortized
        # (vector z, one compute_step! call shared across z) and non-amortized (scalar z)
        # code paths agree, since they now take different branches internally.
        N, L = 32, 30.0
        z_vec = [0.0, 1.45]
        for barrier_ctor in (DeformationBarrier, ODETableBarrier, ESPTauBarrier)
            res_vec = compute_shoreline(N, L, z_vec, cosmo; n_R=6, seed=3, Nreal=1, barrier=barrier_ctor())
            res_sc0 = compute_shoreline(N, L, 0.0,   cosmo; n_R=6, seed=3, Nreal=1, barrier=barrier_ctor())
            res_sc1 = compute_shoreline(N, L, 1.45,  cosmo; n_R=6, seed=3, Nreal=1, barrier=barrier_ctor())
            @test res_vec.f[:, 1] ≈ res_sc0.f
            @test res_vec.f[:, 2] ≈ res_sc1.f
            # And the z=1.45 column must differ from a naive 1/D(z) rescaling of the z=0
            # column (the whole point of the fix) -- skip cells with f=0 or 1 (saturated,
            # insensitive to the threshold shift).
            mid = 0.0 .< res_sc0.f .< 1.0
            @test any(mid) && !(res_vec.f[mid, 2] ≈ res_sc0.f[mid])
        end
    end

    @testset "compute_pp: shear barriers at z>0 run without error" begin
        N, L = 32, 100.0
        for barrier_ctor in (DeformationBarrier, ODETableBarrier, ESPTauBarrier)
            r = compute_pp(N, L, 1.45, cosmo; n_R=8, seed=1, Nreal=1, f_min=0.2,
                            barrier=barrier_ctor())
            @test all(r.n .>= 0.0)
            @test r.n_halos_mean >= 0
        end
    end
end

@testset "EllipsoidalCollapse: t_e2_fit accuracy" begin
    # Spherical point: t_e2_fit(0,0) = 1 EXACTLY -- the fit is anchored to the
    # spherically-renormalized table (T(0,0)=1 by construction, matching
    # Delta_c=1.686 like every other FRMF barrier; see _T_E2_FIT_COEFFS's
    # "Spherical renormalization" note), not fit/approximated at this point.
    @test t_e2_fit(0.0, 0.0) == 1.0

    # Spot-check against the true ODE at a few (u,s) points spanning the fitted
    # domain (including points off the original 100x200 fitting grid), renormalizing
    # bisect_delta_coll's raw output by the raw spherical value the same way
    # build_collapse_table's normalize_spherical=true does -- t_e2_fit is fit to
    # the NORMALIZED table, so comparing against the raw ODE output directly
    # would be a convention mismatch, not a real accuracy check.
    cosmo_pl = planck2015()
    gs_pl = build_growth_spline(cosmo_pl)
    delta_sph = bisect_delta_coll(0.0, 0.0, cosmo_pl, gs_pl; n_iter=16)
    for (u, s) in [(0.02,0.02), (0.33,0.77), (0.95,2.05), (2.45,4.65), (3.85,7.55)]
        Ttrue = bisect_delta_coll(u, s, cosmo_pl, gs_pl; n_iter=16) / delta_sph
        Tfit = t_e2_fit(u, s)
        @test abs(Tfit - Ttrue) / Ttrue < 0.02
    end

    # Monotonically increasing with both u and s (matches the true table's behavior).
    @test t_e2_fit(1.0, 0.0) < t_e2_fit(2.0, 0.0) < t_e2_fit(3.0, 0.0)
    @test t_e2_fit(0.0, 1.0) < t_e2_fit(0.0, 2.0) < t_e2_fit(0.0, 3.0)

    # Negative-input clamping (near-degenerate roundoff guard, Sec 3.6): does not throw.
    @test isfinite(t_e2_fit(-1e-8, -1e-8))
end

@testset "EllipsoidalCollapse: t_e2_fit_delta_cc" begin
    # Fixed-shape self-consistent solve of t_e2_fit, mirroring smt_delta_cc/sandvik_delta_cc
    # -- used for the notebook's apples-to-apples t_e2_fit-vs-ODE comparison.

    # Spherical point: now matches SMT/Sandvik exactly (both are 1.686 at zero
    # shape by construction) since t_e2_fit is spherically renormalized.
    d_sph = t_e2_fit_delta_cc(0.0, 0.0)
    @test isfinite(d_sph)
    @test d_sph ≈ 1.686 rtol=1e-6
    @test d_sph ≈ 1.686 * t_e2_fit(0.0, 0.0) rtol=1e-6

    # Self-consistency: at the resolved x, (u,s) implied by (e_v,p_v,x) must satisfy
    # t_e2_fit(u,s) == x exactly (this is what "solved self-consistently" means).
    e_v, p_v = 0.3, 0.1
    d = t_e2_fit_delta_cc(e_v, p_v)
    x = d / 1.686
    u = x*(e_v-p_v); s = x*(3e_v+p_v)
    @test t_e2_fit(u, s) ≈ x rtol=1e-8

    # Spurious-root regression test (real bug caught during notebook validation, not just
    # a defensive check -- see conversation notes and this function's docstring). Before
    # capping x_hi to the validated (u,s) domain, this exact (e_v,p_v) landed on a root at
    # x~19.65 (s~39, ~5x past the validated s<=8) giving a physically absurd delta_cc~33 --
    # the residual x - t_e2_fit(...) stays negative (correctly indicating "no finite trace
    # collapses this shape" within the validated domain) all the way from x_lo to x~19.6,
    # then crosses only due to uncontrolled extrapolation. Must now return NaN.
    @test isnan(t_e2_fit_delta_cc(0.567, 0.312))
    # And the resulting u,s at any candidate root must never exceed the validated domain
    # (u_max=4, s_max=8 defaults) for ANY shape in a broader scan -- catches the same
    # pathology at other (e_v,p_v) without hand-picking points.
    for e in range(0.05, 1.0, length=15), p in range(-0.9, 0.9, length=15)
        abs(p) > e && continue
        d2 = t_e2_fit_delta_cc(e, p)
        isfinite(d2) || continue
        x2 = d2 / 1.686
        @test x2*(e-p) <= 4.0 + 1e-9
        @test x2*(3.0*e+p) <= 8.0 + 1e-9
    end

    # Coverage: converges over a meaningful fraction of the physical |p_v|<=e_v
    # wedge (~24% measured with the spherically-renormalized coefficients and the
    # domain-capped search -- see conversation notes; this is slightly LOWER than
    # an earlier, uncapped measurement of ~26%, since some previously-"converging"
    # points were actually the spurious-root bug above, not real convergence).
    # Points that fail here genuinely need (u,s) beyond the fit's validated
    # [0,4]x[0,8] domain to satisfy this shape self-consistently -- NaN here is a
    # correct "not meaningfully evaluable," not a solver bug.
    n_e, n_p = 31, 41
    e_grid = range(1e-3, 1.0, length=n_e)
    p_grid = range(-1.0, 1.0, length=n_p)
    n_wedge = 0; n_ok = 0
    for e in e_grid, p in p_grid
        abs(p) > e && continue
        n_wedge += 1
        isfinite(t_e2_fit_delta_cc(e, p)) && (n_ok += 1)
    end
    @test n_ok / n_wedge > 0.15
end

@testset "compute_pp with barrier kwarg" begin
    N, L = 32, 100.0

    r1 = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.2)
    @test r1.barrier_name == "constant"

    # P2: ESPTauBarrier
    r2 = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.2, barrier=ESPTauBarrier())
    @test r2.barrier_name == "esptau(beta=0.5, factor=1.0)"
    @test length(r2.n) == 10
    @test all(r2.n .>= 0.0)
    @test r2.n != r1.n   # different barrier -> different catalog

    r2b = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.2, barrier=ESPTauBarrier())
    @test r2.n == r2b.n   # deterministic

    # DeformationBarrier (reused verbatim from the shoreline deformation barrier -- no new barrier code)
    r3 = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.2, barrier=DeformationBarrier())
    @test r3.barrier_name == "deformation(factor=1.0)"
    @test length(r3.n) == 10
    @test all(r3.n .>= 0.0)
    @test r3.n != r1.n   # different barrier -> different catalog

    r3b = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.2, barrier=DeformationBarrier())
    @test r3.n == r3b.n   # deterministic

    # DeformationBarrier's factor kwarg (rescaled Sandvik threshold) passes through
    r3_lo = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.2, barrier=DeformationBarrier(0.84))
    @test r3_lo.barrier_name == "deformation(factor=0.84)"
    @test r3_lo.n_halos_mean >= r3.n_halos_mean   # lower threshold -> more (or equal) halos

    # The ESPTau / Deformation thresholds are >= the constant barrier's delta_c everywhere
    # (tr[Psibar^2] >= 0 and the Sandvik asphericity corrections are both >= 0), so on the same
    # field they should never accept more halos than the constant barrier.
    @test r2.n_halos_mean <= r1.n_halos_mean
    @test r3.n_halos_mean <= r1.n_halos_mean

    # ODETableBarrier (reuses the shoreline ODE-table barrier's closed-form T(u,s) fit -- no new barrier code)
    r4 = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.2, barrier=ODETableBarrier())
    @test r4.barrier_name == "odetable(factor=1.0)"
    @test length(r4.n) == 10
    @test all(r4.n .>= 0.0)
    @test r4.n != r1.n    # different barrier -> different catalog
    # NOTE: no r4 != r3 assertion here. Since t_e2_fit was spherically
    # renormalized (Sec 3.6) to agree with Sandvik exactly at zero asphericity
    # (both -> Delta_c=1.686), the two barriers can legitimately coincide at
    # this tiny N=32/10-halo test grid if the realized halos happen to be
    # fairly round -- the general, non-coincidental difference between P4's
    # fit and P3's Sandvik polynomial is already covered directly at the
    # EllipsoidalCollapse level (see "t_e2_fit accuracy"/"t_e2_fit_delta_cc").

    r4b = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.2, barrier=ODETableBarrier())
    @test r4.n == r4b.n   # deterministic

    r4_lo = compute_pp(N, L, 0.0, cosmo; n_R=10, seed=1, Nreal=1, f_min=0.2, barrier=ODETableBarrier(0.84))
    @test r4_lo.barrier_name == "odetable(factor=0.84)"
    @test r4_lo.n_halos_mean >= r4.n_halos_mean   # lower threshold -> more (or equal) halos
    # NOTE: unlike P2/P3, P4's threshold is NOT guaranteed >= P1's constant delta_c
    # everywhere -- T(u,s) < 1 near the spherical point (T(0,0)~0.95, the f_r=0.18
    # freeze-out undershoot documented in Sec 12.6 item 1), so no r4<=r1 assertion here.
end

@testset "compute_pp GPU (to_device=CuArray)" begin
    # CUDA is not a project dependency (loaded from the user's global environment);
    # skip gracefully on machines without a functional CUDA GPU rather than
    # failing. On a CUDA machine this verifies compute_pp's to_device wiring end-to-end for
    # P1/P2/P3: the GPU path (smoothing + barrier tensor computation on device, downloaded
    # to CPU once per R step for the peak-scan/patch-claim) must reproduce the CPU path's
    # total halo count exactly and the binned n(M) closely. Exact bitwise n-array agreement
    # is NOT asserted here: P3's per-cell eigenvalue solve runs Float32 on GPU vs Float64 on
    # CPU, so at some grid sizes a borderline cell can land on the other side of the
    # delta_ell threshold and nudge one halo's mass across a bin edge (observed at N=128,
    # <1% in one bin -- see compute_pp's docstring); n_halos_mean is the robust invariant.
    cuda_ok = try
        using CUDA
        CUDA.functional()
    catch
        false
    end
    if !cuda_ok
        @test_skip "CUDA not functional on this machine"
    else
        N, L = 32, 100.0
        for barrier_ctor in (ConstantBarrier, ESPTauBarrier, DeformationBarrier, ODETableBarrier)
            r_cpu = compute_pp(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, f_min=0.2,
                               barrier=barrier_ctor())
            r_gpu = compute_pp(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, f_min=0.2,
                               barrier=barrier_ctor(), to_device=CuArray)
            @test r_cpu.n_halos_mean == r_gpu.n_halos_mean
            reldiff = abs.(r_cpu.n .- r_gpu.n) ./ max.(r_cpu.n, 1e-30)
            @test maximum(reldiff[r_cpu.n .> 0]; init=0.0) < 0.05
        end
    end
end

@testset "compute_shoreline GPU (to_device=CuArray): barrier state now runs on device" begin
    # Regression test for the 2026-08-24 fix: compute_shoreline previously never forwarded
    # to_device to the barrier's setup!, so DeformationBarrier/ODETableBarrier/
    # ESPTauBarrier's tensor+reduction always ran on CPU even when to_device=CuArray was
    # passed (unlike compute_pp, which already forwarded it). Verifies the GPU path now
    # actually engages (matches compute_pp's own GPU test pattern) and agrees with CPU,
    # for both scalar and vector z (the vector-z path is what amortizes the six-FFT tensor
    # computation across redshifts, while the nonlinear reduction still runs once per
    # (R,z) pair on-device after the redshift-dependence fix).
    cuda_ok = try
        using CUDA
        CUDA.functional()
    catch
        false
    end
    if !cuda_ok
        @test_skip "CUDA not functional on this machine"
    else
        N, L = 32, 30.0
        for barrier_ctor in (ConstantBarrier, ESPTauBarrier, DeformationBarrier, ODETableBarrier)
            r_cpu = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=barrier_ctor())
            r_gpu = compute_shoreline(N, L, 0.0, cosmo; n_R=8, seed=1, Nreal=1, barrier=barrier_ctor(),
                                  to_device=CuArray)
            @test r_cpu.f ≈ r_gpu.f atol=1e-5

            zv = [0.0, 1.45]
            rv_cpu = compute_shoreline(N, L, zv, cosmo; n_R=8, seed=1, Nreal=1, barrier=barrier_ctor())
            rv_gpu = compute_shoreline(N, L, zv, cosmo; n_R=8, seed=1, Nreal=1, barrier=barrier_ctor(),
                                   to_device=CuArray)
            @test rv_cpu.f ≈ rv_gpu.f atol=1e-5
        end
    end
end

@testset "EllipsoidalCollapse: b_i sum identity" begin
    # FRMF_project.md Sec 3.6, Sec 12.6 item 5: sum_i b_i(a1,a2,a3) = 2 exactly,
    # for any (a1,a2,a3) -- isolates the Carlson R_D evaluation from the ODE.
    for (a1,a2,a3) in [(1.0,1.0,1.0), (1.0,0.8,0.5), (2.0,0.3,0.9),
                       (0.2,0.2,0.9), (1.5,1.5,0.1), (0.05,3.0,0.7)]
        s = b_axis(a1,a2,a3,1) + b_axis(a1,a2,a3,2) + b_axis(a1,a2,a3,3)
        @test s ≈ 2.0 atol=1e-10
    end
end

@testset "EllipsoidalCollapse: spherical calibration (Sec 12.6 item 1)" begin
    # e_v=p_v=0, EdS background, small delta_i=0.04215 at z_start=40 (SMT's own
    # test setup). BM96 (1996) Appendix A state DIRECTLY that f_r=0.18 gives a
    # linear threshold of 1.61, not 1.69 ("a 5% rise in the virialization
    # redshift") -- NOT sub-percent agreement with Delta_c=1.686 as an earlier
    # version of FRMF_project.md Sec 12.6 item 1 incorrectly claimed (fixed).
    # This test targets BM96's own quoted number, not the naive 1.686.
    eds = eds_cosmology()
    gs_eds = build_growth_spline(eds)
    delta_cc = ellipsoid_delta_cc_ode(0.0, 0.0, eds, gs_eds; delta_i=0.04215, z_start=40.0)
    @test isfinite(delta_cc)
    @test delta_cc ≈ 1.61 rtol=1e-2
end

@testset "EllipsoidalCollapse: T(u,s) table sanity" begin
    # build_collapse_table's default normalize_spherical=true divides by the
    # table's own spherical value, so T(0,0)=1 exactly -- matching Delta_c=1.686
    # like every other FRMF barrier (Sec 3.6 "Spherical renormalization").
    u_grid = [0.0, 0.5, 1.0, 2.0]
    s_grid = [0.0, 0.5, 1.0, 2.0]
    T = build_collapse_table(u_grid, s_grid, cosmo; n_iter=16)
    @test T[1,1] == 1.0
    diag = [T[i,i] for i in 1:4]
    @test issorted(diag)
    @test all(isfinite, diag)

    # normalize_spherical=false gives the raw table: delta_c=1.686 is ALREADY
    # inside the collapsed region for the spherical point (BM96's ~5%
    # freeze-out undershoot at f_r=0.18, see the spherical calibration test
    # above) -- bisect_delta_coll's lower-bracket expansion (added after
    # catching the bug where an unchecked delta_lo=delta_c silently returned
    # exactly delta_c) finds the true threshold below it, so raw T(0,0) is
    # expected around 0.90-0.97, not 1.0.
    T_raw = build_collapse_table(u_grid, s_grid, cosmo; n_iter=16, normalize_spherical=false)
    @test 0.85 < T_raw[1,1] < 0.99
    @test T_raw[1,1] < T[1,1]   # raw undershoots the normalized (=1.0) value
end

@testset "EllipsoidalCollapse: shape_delta_coll" begin
    # Fixed-shape counterpart to smt_delta_cc/sandvik_delta_cc (bisects the
    # trace extrapolated to today at FIXED (e_v,p_v), unlike bisect_delta_coll
    # which is parametrized by (u,s) and lets shape drift during the search).
    eds = eds_cosmology()
    gs_eds = build_growth_spline(eds)

    # Spherical point should match the spherical calibration test (~1.61, not 1.686).
    d_sph = shape_delta_coll(0.0, 0.0, eds, gs_eds)
    @test isfinite(d_sph)
    @test d_sph ≈ 1.61 rtol=2e-2

    # Monotonically increasing with ellipticity at p_v=0.
    evs = [0.0, 0.2, 0.4]
    ds = [shape_delta_coll(ev, 0.0, eds, gs_eds) for ev in evs]
    @test all(isfinite, ds)
    @test issorted(ds)

    # Genuine, amplitude-independent wall: no collapse for e_v well past ~0.6,
    # even with a huge upper bracket (confirms it's not just delta_hi too small).
    @test isinf(shape_delta_coll(1.0, 0.0, eds, gs_eds; delta_hi=100*1.686))
end

@testset "compute_pp (peak-radius)" begin
    c = planck2015()
    N, L, z, nR, seed = 48, 40.0, 1.0, 12, 5

    @test_throws ArgumentError compute_pp(N, L, z, c; n_R=nR, Nreal=1, seed=seed,
                                          radius_mode=:nonsense)

    r = compute_pp(N, L, z, c; n_R=nR, barrier=ODETableBarrier(1.0), Nreal=1, seed=seed)
    @test r.radius_mode === :rmax                    # the spec's rule is the default
    @test r.M == mass_from_R.(r.R, Ref(c))           # same grid convention as compute_pp
    @test r.n_halos_mean > 0
    @test all(isfinite, r.n) && all(>=(0), r.n)

    # Deterministic: same seed and field must reproduce bit-for-bit.
    r2 = compute_pp(N, L, z, c; n_R=nR, barrier=ODETableBarrier(1.0), Nreal=1, seed=seed)
    @test r2.n == r.n && r2.n_halos_mean == r.n_halos_mean

    # Mass budget. Patches are disjoint (cells are claimed once), so the total claimed mass
    # cannot exceed the box mass -- the invariant that would break if a halo were recorded
    # with its nominal volume instead of its actually-claimed cell count.
    dlnM = log(r.M[end]/r.M[1])/(length(r.M)-1)
    @test 0 < sum(r.n .* r.M) * dlnM / rho_bar_m(c) <= 1.0

    # :rmax claims a sphere of the peak's maximal barrier-clearing radius, which is never
    # smaller than the scale it was found at, so it cannot claim less total mass than
    # :current on the same field.
    rc = compute_pp(N, L, z, c; n_R=nR, barrier=ODETableBarrier(1.0), Nreal=1, seed=seed,
                    radius_mode=:current)
    @test rc.radius_mode === :current
    @test sum(r.n .* r.M) >= sum(rc.n .* rc.M) * (1 - 1e-12)

    # The barrier stays pluggable, as for compute_pp: the constant (spherical) barrier must admit
    # at least as many halos as the ODE-table barrier, whose T(u,s) >= 1 can only raise the threshold.
    r1 = compute_pp(N, L, z, c; n_R=nR, barrier=ConstantBarrier(), Nreal=1, seed=seed)
    @test r1.n_halos_mean >= r.n_halos_mean

    # Growth consistency, as for the peak-radius barriers above: n(M) at z must equal n(M) at z=0
    # in a cosmology with sigma_8 -> sigma_8*D(z). Catches a stray D(z) anywhere in the new
    # acceptance path.
    D  = growth_factor(z, c)
    c2 = CosmologyParams(c.Omega_m, c.Omega_b, c.h, c.n_s, c.sigma8*D, c.Delta_c)
    rz = compute_pp(N, L, 0.0, c2; n_R=nR, barrier=ODETableBarrier(1.0), Nreal=1, seed=seed)
    @test rz.n_halos_mean == r.n_halos_mean
    @test rz.n == r.n

    # --- sub-grid interpolation of Rmax ---
    @test r.interpolate === true                 # interpolating is the spec's rule, so default
    rf = compute_pp(N, L, z, c; n_R=nR, barrier=ODETableBarrier(1.0), Nreal=1, seed=seed,
                    interpolate=false)
    @test rf.interpolate === false
    mass(x) = sum(x.n .* x.M)
    # Interpolation can only move a crossing to a LARGER radius than the floored grid value,
    # and never by more than one grid step. So total claimed mass rises, but by at most the
    # one-step mass factor exp(3*dlnR) -- which is exactly one mass bin, since dlnM = 3*dlnR.
    dlnR = log(r.R[end]/r.R[1])/(length(r.R)-1)
    @test mass(r) >= mass(rf) * (1 - 1e-12)
    @test mass(r) <= mass(rf) * exp(3*dlnR)
    @test isapprox(log(r.M[end]/r.M[1])/(length(r.M)-1), 3*dlnR; rtol=1e-12)  # grids locked

    # Interpolation must not break the growth-consistency invariant either.
    rzi = compute_pp(N, L, 0.0, c2; n_R=nR, barrier=ODETableBarrier(1.0), Nreal=1, seed=seed)
    @test rzi.n == r.n

    # A spherical barrier exercises the scalar-threshold branch of _update_rmax!.
    r1f = compute_pp(N, L, z, c; n_R=nR, barrier=ConstantBarrier(), Nreal=1, seed=seed,
                     interpolate=false)
    @test mass(r1) >= mass(r1f) * (1 - 1e-12)
    @test mass(r1) <= mass(r1f) * exp(3*dlnR)
end

@testset "growth consistency across methods" begin
    # Same invariant as the compute_pp testset above: n(M) at redshift z must equal
    # n(M) at z=0 in a cosmology with sigma_8 -> sigma_8*D(z). The seed fixes the white noise,
    # so the z=0 field is exactly D times the z field and every consistently-scaled barrier
    # reproduces the identical mass function.
    #
    # This is what caught the 2026-10-17 bug in the ST and diffusing barriers: a barrier
    # evaluated at z=0 and then divided by D(z) is correct only when it is CONSTANT. The ST
    # barrier carries delta_c inside its bracket, and the diffusing barrier's per-cell scatter
    # must not be rescaled at all, so both failed here (ST by a factor 6.6 in the median,
    # diffusing by 3.9) while agreeing perfectly at z=0.
    c  = planck2015(); z = 2.0; D = growth_factor(z, c)
    c2 = CosmologyParams(c.Omega_m, c.Omega_b, c.h, c.n_s, c.sigma8*D, c.Delta_c)
    N, L, nR, seed = 48, 40.0, 12, 5

    # exceedance with the constant barrier (Press-Schechter factor 2)
    r1 = compute_exceedance(N, L, z,   c;  n_R=nR, Nreal=1, seed=seed)
    r2 = compute_exceedance(N, L, 0.0, c2; n_R=nR, Nreal=1, seed=seed)
    @test vec(r1.f) == vec(r2.f)
    @test vec(r1.n) == vec(r2.n)

    # shoreline with each barrier
    for barrier_ctor in (ConstantBarrier, STBarrier, DiffusingBarrier,
                         DeformationBarrier, ODETableBarrier, () -> ODETableBarrier(0.84))
        r1 = compute_shoreline(N, L, z,   c;  n_R=nR, Nreal=1, seed=seed, barrier=barrier_ctor())
        r2 = compute_shoreline(N, L, 0.0, c2; n_R=nR, Nreal=1, seed=seed, barrier=barrier_ctor())
        @test vec(r1.f) == vec(r2.f)      # exceedance/shoreline fractions, bit-for-bit
        @test vec(r1.n) == vec(r2.n)
    end

    # The ST barrier must be evaluated at delta_c(z), not rescaled from z=0. These differ by
    # ~1.3-1.7x at z=3-5 and coincide at z=0, which is why the bug hid for so long.
    s = 1.2
    @test st_barrier_z(s, 1.0) ≈ st_barrier(s) rtol=1e-12
    @test st_barrier_z(s, 0.21) > st_barrier(s)              # higher threshold at high z
    @test st_barrier_z(s, 0.21) < st_barrier(s) / 0.21       # but not as high as naive scaling

    # Sensitivity: a wrong growth scaling must break the match, so the test cannot pass vacuously.
    cbad = CosmologyParams(c.Omega_m, c.Omega_b, c.h, c.n_s, c.sigma8*D^2, c.Delta_c)
    rg = compute_shoreline(N, L, z,   c;    n_R=nR, Nreal=1, seed=seed, barrier=STBarrier())
    rb = compute_shoreline(N, L, 0.0, cbad; n_R=nR, Nreal=1, seed=seed, barrier=STBarrier())
    @test vec(rg.n) != vec(rb.n)
end

@testset "ODE-table barrier: factor is a pure height multiplier" begin
    # B = factor * (Delta_c/D) * T(u,s), with u,s always normalised by the physical
    # Delta_c = 1.686. Before 2026-10-17 the factor was applied by substituting
    # Delta_c -> factor*Delta_c everywhere, which also rescaled u,s and so queried the table at
    # a different shape; T grows with u,s, so that partly cancelled the prefactor and left
    # factor=0.84 worth only 0.862 at z=5 and 0.940 at z=0 -- redshift-dependent, because u,s
    # carry D(z). The Sheth-Mo-Tormen calibration it represents (sqrt(a)=sqrt(0.707)=0.8408,
    # the origin of "0.84") is an amplitude rescale, so the amplitude is where it belongs.
    N = 8
    rng = MersenneTwister(11)
    px, py, pz = (randn(rng, Float32, N,N,N) .* 0.3f0 for _ in 1:3)
    pxy, pxz, pyz = (randn(rng, Float32, N,N,N) .* 0.3f0 for _ in 1:3)
    ref = Array{Float32}(undef, N,N,N); got = Array{Float32}(undef, N,N,N)
    for Dz in (1.0, 0.5, 0.21), f in (0.84, 0.9, 1.1)
        compute_delta_ell_e2!(ref, px,py,pz,pxy,pxz,pyz; factor=1.0, Dz=Dz)
        compute_delta_ell_e2!(got, px,py,pz,pxy,pxz,pyz; factor=f,   Dz=Dz)
        # exactly f times the unscaled barrier, in EVERY cell and at EVERY redshift
        @test all(isapprox.(got ./ ref, Float32(f); rtol=1e-5))
    end
    # factor=1.0 must be the identity, bit-for-bit
    compute_delta_ell_e2!(ref, px,py,pz,pxy,pxz,pyz; factor=1.0, Dz=0.3)
    compute_delta_ell_e2!(got, px,py,pz,pxy,pxz,pyz; factor=1.0, Dz=0.3)
    @test got == ref

    # The Sandvik barrier has always been a clean amplitude factor (its shape terms are raw
    # eigenvalue combinations, not Delta_c-normalised); the two now agree in meaning.
    compute_delta_ell!(ref, px,py,pz,pxy,pxz,pyz; factor=1.0,  Dz=0.21)
    compute_delta_ell!(got, px,py,pz,pxy,pxz,pyz; factor=0.84, Dz=0.21)
    @test all(isapprox.(got ./ ref, 0.84f0; rtol=1e-5))
end
