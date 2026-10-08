# exploration/verify_ic_density.jl
# Verify Ginnungagap's IC density field against what FRMF intended, for the tabulated-P(k)
# Baldi re-run (scripts/make_ics_baldi_tab.jl).
#
# The logic: FRMF produced the white noise as eta = delta_hat_NG / sqrt(P_tab), and
# Ginnungagap multiplies by sqrt(P_tab) again. The two cancel, so Ginnungagap's density field
# must equal FRMF's delta_NG up to ONE overall constant,
#       delta_gin(x) = C * delta_FRMF_z0(x),      C = [D(99)/D(0)] * sqrt(A_gin/A_FRMF)
# cell by cell -- same phases, same everything. That makes this a far sharper check than any
# summary statistic: a units error, a wrong spectrum, a transposed axis or a different
# Fourier convention all break the cell-by-cell match, while C cleanly measures the
# normalization that sigma_8 ambiguity hinges on.
#
# Usage:
#   julia --project=. exploration/verify_ic_density.jl <density_file> <variant> <seed> [dataset]
#     variant : gaussian | p1e4 | m1e4
#     dataset : HDF5 dataset name (auto-detected if omitted); for a raw Float32 binary cube
#               pass "raw" (or "raw64" for Float64).
# Example:
#   julia --project=. exploration/verify_ic_density.jl ic_delta_s1.h5 gaussian 1

using Printf, Statistics, HDF5
using FFTW: rfft, irfft
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

length(ARGS) >= 3 || error("usage: verify_ic_density.jl <density_file> <gaussian|p1e4|m1e4> <seed> [dataset|raw]")
dfile, variant, seed = ARGS[1], ARGS[2], parse(Int, ARGS[3])
dset = length(ARGS) >= 4 ? ARGS[4] : ""

# N/L default to the re-run configuration; override for testing on a small grid.
const N_GRID = parse(Int, get(ENV, "FRMF_IC_N", "512"))
const L_BOX  = parse(Float64, get(ENV, "FRMF_IC_L", "100.0"))
const Z_IC = 99.0

# --- read the density cube ---------------------------------------------------------------
function read_density(path, dset, N)
    if dset == "raw" || dset == "raw64"
        T = dset == "raw" ? Float32 : Float64
        raw = read!(open(path, "r"), Vector{T}(undef, N^3))
        return Array{Float32,3}(reshape(raw, N, N, N))
    end
    h5open(path, "r") do f
        name = dset
        if isempty(name)
            cands = String[]
            for k in keys(f)
                try; size(f[k]) == (N,N,N) && push!(cands, k); catch; end
            end
            isempty(cands) && error("no (N,N,N) dataset in $path; datasets present: $(collect(keys(f)))")
            length(cands) > 1 && @warn "several candidate datasets $cands; using $(first(cands))"
            name = first(cands)
        end
        println("  reading HDF5 dataset \"$name\"")
        Array{Float32,3}(read(f[name]))
    end
end

d_gin = read_density(dfile, dset, N_GRID)
@printf("Ginnungagap field: %s  size=%s\n", basename(dfile), string(size(d_gin)))
mu = mean(Float64.(d_gin)); sd = std(Float64.(d_gin))
@printf("  <delta> = %+.4e   rms = %.6f\n", mu, sd)

# --- rebuild FRMF's intended field for the same variant/seed -----------------------------
cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)
gen = if variant == "gaussian"
    (N,L,Aa,c; seed=42, anti=false) -> generate_field(N, L, Aa, c; seed=seed)
elseif variant in ("p1e4", "m1e4")
    s = variant == "p1e4" ? 1.0 : -1.0
    F = make_fnl_tanh(s*1e4, s*10.0, cosmo; k0_Mpc=0.05, n_ng=2)
    (N,L,Aa,c; seed=42, anti=false) -> generate_fk_field(N, L, Aa, c, F; seed=seed)
else
    error("variant must be gaussian, p1e4 or m1e4")
end
dh, norm_factor, k_mag = gen(N_GRID, L_BOX, A, cosmo; seed=seed)
d_frmf = irfft(dh, N_GRID) .* norm_factor
@printf("FRMF intended field (z=0): rms = %.6f\n\n", std(Float64.(d_frmf)))

# --- 1. cell-by-cell -----------------------------------------------------------------
x = vec(Float64.(d_frmf)); y = vec(Float64.(d_gin))
C = (x'y) / (x'x)                       # best-fit delta_gin = C * delta_frmf
resid = y .- C .* x
r = (x'y) / sqrt((x'x) * (y'y))
println("=== 1. cell-by-cell match (the decisive test) ===")
@printf("  best-fit scale C          = %.6e\n", C)
@printf("  correlation coefficient   = %.8f   <-- must be ~1 if the fields are the same\n", r)
@printf("  residual rms / signal rms = %.3e\n", std(resid)/std(y))
if r > 0.999
    println("  OK: identical phases -- units, spectrum, axis order and FFT convention all agree.")
else
    println("  MISMATCH: the fields are not the same realization. Check, in this order:")
    println("    - grid size / box size in the .ini   - axis order or transposition")
    println("    - a different white-noise file       - Ginnungagap re-drawing its own noise")
end

# --- 2. what the scale C implies for normalization --------------------------------------
Dratio = growth_factor(Z_IC, cosmo) / growth_factor(0.0, cosmo)
@printf("\n=== 2. normalization implied by C ===\n")
@printf("  D(%.0f)/D(0)                = %.6e\n", Z_IC, Dratio)
@printf("  C / [D(99)/D(0)]          = %.6f   (=1 if Ginnungagap used FRMF's sigma_8=%.4f)\n",
        C/Dratio, cosmo.sigma8)
@printf("  => sigma_8(z=0) of the ICs = %.4f\n", cosmo.sigma8 * C/Dratio)
println("  Use THIS sigma_8 for the FRMF comparison runs -- it is measured, not assumed.")

# --- 3. power spectrum of the IC field vs the input table -------------------------------
println("\n=== 3. measured P(k) vs the tabulated input ===")
dk = rfft(Float32.(d_gin)) ./ Float32(Float64(N_GRID)^1.5 / L_BOX^1.5)
kb = exp.(range(log(2pi/L_BOX), log(pi*N_GRID/L_BOX), length=14))
# Accumulate the measured power AND the theory power over the SAME modes, so the comparison
# carries no bin-centre bias (P falls steeply, so P at a bin's centre is not the mean P over
# its modes -- that alone shifts the ratio by several percent).
sumP = zeros(length(kb)-1); sumT = zeros(length(kb)-1); sumF = zeros(length(kb)-1)
cnt  = zeros(Int, length(kb)-1); sumk = zeros(length(kb)-1)
C2 = C^2
@inbounds for i in eachindex(k_mag)
    k = Float64(k_mag[i]); k <= 0 && continue
    b = searchsortedlast(kb, k); (b < 1 || b >= length(kb)) && continue
    w = (i-1) % (N_GRID÷2+1) == 0 ? 1 : 2      # rfft half-plane weighting
    sumP[b] += w*abs2(dk[i])
    sumT[b] += w*power_spectrum(k, A, cosmo)*C2
    sumF[b] += w*abs2(dh[i])*C2                # FRMF's own field, same scaling
    sumk[b] += w*k
    cnt[b]  += w
end
# For a NON-GAUSSIAN field the linear table is the WRONG reference: the f_NL*phi^2 term adds
# real power, rising steeply at high k where F(k) saturates (a factor ~2 by k_Nyq for
# |f_NL^max|=1e4). The meaningful check is against FRMF's own field, which carries the same
# quadratic term; the linear column is kept only to show the size of that NG contribution.
@printf("  %-10s %-12s %-10s %-10s\n", "k", "P_measured", "/FRMF", "/linear")
rat = Float64[]
for b in 1:length(kb)-1
    cnt[b] == 0 && continue
    kc = sumk[b]/cnt[b]
    # rfft of unit-variance white noise has E|eta_hat|^2 = N^3, and delta_hat = eta_hat*sqrt(P),
    # so P = E|delta_hat|^2 / N^3.
    Pm = sumP[b]/cnt[b] / N_GRID^3
    Pt = sumT[b]/cnt[b]                      # mode-averaged linear theory, same modes
    Pf = sumF[b]/cnt[b] / N_GRID^3           # FRMF's own field, same modes
    @printf("  %-10.4f %-12.4e %-10.5f %-10.3f\n", kc, Pm, Pm/Pf, Pm/Pt)
    push!(rat, Pm/Pf)
end
@printf("  median P_IC/P_FRMF = %.5f  <-- this is the one that must be 1.00\n", median(rat))
variant == "gaussian" &&
    println("  (for a Gaussian field the /linear column should also be ~1, up to cosmic variance)")

# --- 4. non-Gaussian imprint -------------------------------------------------------------
if variant != "gaussian"
    println("\n=== 4. non-Gaussian imprint: skewness S3(R) ===")
    km_g, _ = make_k_grid(N_GRID, L_BOX)
    # Back to the delta_hat convention generate_field returns: divide out BOTH the field
    # normalization (as in test 3) and the overall z=99 scale C. S3 = <d^3>/<d^2>^2 scales as
    # 1/s under d -> s*d, so a missing factor shows up as an R-independent offset.
    dkn = rfft(Float32.(d_gin)) ./ Float32(C * norm_factor)
    @printf("  %-8s %-12s %-12s %-8s\n", "R", "S3 (ICs)", "S3 (FRMF)", "ratio")
    for R in (1.0, 2.0, 4.0, 8.0)
        s_g = measure_skewness(smooth_field(dkn, km_g, R, N_GRID, L_BOX))
        s_f = measure_skewness(smooth_field(dh,  k_mag, R, N_GRID, L_BOX))
        @printf("  %-8.1f %-12.5f %-12.5f %-8.4f\n", R, s_g, s_f, s_g/s_f)
    end
    println("  ratio ~1 => the bispectrum survived the round trip (this is what the BBKS")
    println("  ICs got wrong: their S3 carried a BBKS-built bispectrum, not a tabulated one).")
end
println("\nVERIFY_DONE")
