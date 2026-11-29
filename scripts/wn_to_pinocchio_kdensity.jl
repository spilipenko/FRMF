# Convert a ginnungagap white-noise field (HDF5 dataset "wn", the same file the N-body ICs were
# made from) into the delta(k) cube that pinocchio's ExternalKDensityFile option reads, so that
# pinocchio runs on exactly the same realisation -- including the non-Gaussian ones, which no
# random seed can reproduce.
#
#   julia --project=. scripts/wn_to_pinocchio_kdensity.jl <wn.h5> <out.kdens> [box_Mpch] [pk_table]
#
# Normalisation (GenIC.c): kdensity(k) = Nmesh^3 * Box^(-3/2) * sqrt(P(k)) * w(k), with
# <|w(k)|^2> = 1. For a real-space white-noise field of unit variance, the unnormalised forward
# transform W(k) has <|W|^2> = Nmesh^3, so kdensity = (Nmesh/Box)^(3/2) * sqrt(P(k)) * W(k).
# Modes beyond the Nyquist sphere are left at zero, as GenIC does (NYQUIST=1 in pinocchio.h).
#
# Layout: complex float32 pairs at address ((kx*N + ky)*(N/2+1) + kz) -- z is the half axis, kx
# slowest; this is the layout dump_cvector() writes with internal.dump_kdensity=1. Writing a
# Julia array of size (N/2+1, N, N) indexed [kz,ky,kx] in its native column-major order gives
# exactly that byte order.
using HDF5, FFTW, Statistics, Printf

wnfile = ARGS[1]
outfile = ARGS[2]
Box = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 100.0          # Mpc/h
pkfile = length(ARGS) >= 4 ? ARGS[4] : "/home/sergey/work/FRMF-sims/ICs/Pk.input_z0.dat"

# --- P(k) table: k [h/Mpc], P [(Mpc/h)^3], log-log linear interpolation (as pinocchio does) ---
tab = Float64[]
for line in eachline(pkfile)
    (isempty(strip(line)) || startswith(strip(line), "#")) && continue
    v = split(line)
    push!(tab, parse(Float64, v[1])); push!(tab, parse(Float64, v[2]))
end
kt = log.(tab[1:2:end]); pt = log.(tab[2:2:end])
function Pk(k::Float64)
    lk = log(k)
    lk <= kt[1] && return exp(pt[1] + (pt[2]-pt[1])/(kt[2]-kt[1]) * (lk-kt[1]))
    lk >= kt[end] && return exp(pt[end] + (pt[end]-pt[end-1])/(kt[end]-kt[end-1]) * (lk-kt[end]))
    j = searchsortedlast(kt, lk)
    t = (lk - kt[j]) / (kt[j+1] - kt[j])
    exp(pt[j] + t*(pt[j+1] - pt[j]))
end

wn = h5open(wnfile, "r") do f; read(f["wn"]); end
N = size(wn, 1)
@assert size(wn) == (N, N, N)
@printf("%s: N=%d  Box=%g Mpc/h  wn mean=%.3e std=%.5f skew=%.4f\n", basename(wnfile), N, Box,
        mean(wn), std(wn), mean((wn .- mean(wn)).^3)/std(wn)^3)

# forward transform with z as the half axis: A[z,y,x] = wn[x,y,z]
FFTW.set_num_threads(Threads.nthreads())
W = rfft(permutedims(Float64.(wn), (3, 2, 1)))     # W[kz,ky,kx], kz = 0..N/2
Nz2 = N ÷ 2 + 1
@assert size(W) == (Nz2, N, N)

kf = 2π / Box                       # fundamental wavenumber, h/Mpc
knyq = π * N / Box                  # Nyquist
norm = (N / Box)^1.5
out = Array{ComplexF32}(undef, Nz2, N, N)
nz = Ref(0)
@inbounds for ix in 1:N
    kx = kf * (ix-1 <= N÷2 ? ix-1 : ix-1-N)
    for iy in 1:N
        ky = kf * (iy-1 <= N÷2 ? iy-1 : iy-1-N)
        for iz in 1:Nz2
            kz = kf * (iz-1)
            k = sqrt(kx*kx + ky*ky + kz*kz)
            if k == 0.0 || k > knyq
                out[iz,iy,ix] = 0
                nz[] += 1
            else
                out[iz,iy,ix] = ComplexF32(norm * sqrt(Pk(k)) * W[iz,iy,ix])
            end
        end
    end
end
open(outfile, "w") do io; write(io, out); end
@printf("  wrote %s (%.2f GB), %d modes zeroed (k=0 or beyond Nyquist %.3f h/Mpc)\n",
        outfile, filesize(outfile)/2^30, nz[], knyq)

# diagnostic: variance of delta on the grid, sigma_grid^2 = sum |delta_k|^2 / N^6 (Hermitian half-grid)
function gridsigma(out, N, Nz2)
    s = 0.0
    @inbounds for ix in 1:N, iy in 1:N, iz in 1:Nz2
        w = (iz == 1 || iz == Nz2) ? 1.0 : 2.0   # count the conjugate half once
        s += w * abs2(out[iz,iy,ix])
    end
    sqrt(s) / Float64(N)^3
end
@printf("  linear sigma(grid, z=0) = %.4f\n", gridsigma(out, N, Nz2))
