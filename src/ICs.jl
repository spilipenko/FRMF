module ICs

using FFTW: irfft
using HDF5: h5open
using ..GridField: make_k_grid
using ..PowerSpectrum: power_spectrum

export ng_whitenoise, write_ginnungagap_wn

"""
    ng_whitenoise(delta_hat_ng, A, cosmo, N, L) -> Array{Float32,3}

Deconvolve a PNG (or Gaussian) density field δ̂_NG(k) to produce the effective
white noise field

    η_eff(x) = IFFT[ δ̂_NG(k) / √P(k) ]

that, when fed to an N-body IC code which applies the standard Gaussian transfer
√P(k), reproduces δ̂_NG exactly.

For a Gaussian field (fNL=0), returns the original white noise η(x) exactly.
The distribution is i.i.d. N(0,1) for the Gaussian case; for non-Gaussian fields
it departs from N(0,1) by O(fNL σ_phi).

Implementation note: √P(k) is evaluated on a 10 000-point linear-k LUT over
[k_min, √3 k_Nyq] using the same convention as generate_field.  The k=0 mode
(zero-mean constraint) is set to zero in the output.
"""
function ng_whitenoise(delta_hat_ng::Array{ComplexF32,3},
                        A::Float64, cosmo, N::Int, L::Float64)
    k_mag, _ = make_k_grid(N, L)

    # 1-D LUT for 1/√P(k) over [k_min, √3·k_Nyq]
    k_lo   = Float32(2π / L)
    k_hi   = Float32(sqrt(3.0) * (π * N / L))
    k_step = (k_hi - k_lo) / 9_999f0
    inv_sqrtP = Vector{Float32}(undef, 10_000)
    for j in 1:10_000
        k = Float64(k_lo + (j-1) * k_step)
        inv_sqrtP[j] = Float32(1.0 / sqrt(power_spectrum(k, A, cosmo)))
    end

    deconv = similar(delta_hat_ng)
    @inbounds Threads.@threads :static for i in eachindex(k_mag)
        k = k_mag[i]
        if k > 0f0
            j = clamp(floor(Int, (k - k_lo) / k_step) + 1, 1, 9_999)
            t = (k - k_lo) / k_step - Float32(j - 1)
            isP = inv_sqrtP[j] + t * (inv_sqrtP[j+1] - inv_sqrtP[j])
            deconv[i] = delta_hat_ng[i] * isP
        else
            deconv[i] = zero(ComplexF32)
        end
    end
    return Array{Float32}(irfft(deconv, N))
end

"""
    write_ginnungagap_wn(filename, wn)

Write a white noise field to HDF5 in Ginnungagap format:
  - Single Float32 dataset named "wn" at root, shape (N, N, N)
  - No attributes, no groups beyond the implicit root

The grid size N and box length L must be set in the Ginnungagap .ini file
([WhiteNoiseReader] prefix = <filename>; [Grid] dim1D = N; [Cosmology] boxsizeInMpch = L).
"""
function write_ginnungagap_wn(filename::String, wn::Array{Float32,3})
    h5open(filename, "w") do f
        f["wn"] = wn
    end
end

end # module ICs
