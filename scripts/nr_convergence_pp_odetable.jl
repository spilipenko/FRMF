# scripts/nr_convergence_pp_odetable.jl
# Does sub-grid interpolation of Rmax remove peak-radius's dependence on the filter count n_R?
#
# compute_pp (peak-radius) floors each peak's barrier crossing to the filter grid unless `interpolate=true`. That
# flooring bias is one grid step at worst, and since dlnM = 3*dlnR exactly, one step is one mass
# bin -- so the bias shrinks as 1/n_R and the mass function must drift with n_R. Interpolation
# locates the crossing between grid points, so it should largely remove that drift. This script
# runs both and compares the drift directly; it is a sharper test of the interpolation than the
# mass function at a single n_R, which can always be matched by other means.
#
# n_R values are chosen NESTED: each grid has (n_R - 1) steps over the SAME [R_min, R_max], so
# with steps 14, 28, 56, 112 every coarser grid's radii are a subset of every finer one's, and
# the mass-grid points coincide. Non-nested n_R would change the mass grid arbitrarily and make
# any comparison an interpolation artifact.
#
# The headline metric is the integrated abundance n(>M) above fixed mass cuts, which is
# independent of the binning and so comparable across different n_R directly.
#
# Usage: JULIA_NUM_THREADS=16 julia --project=. scripts/nr_convergence_pp_odetable.jl [out.h5]
#   FRMF_NR_GPU=1 to run on GPU (requires AMDGPU in the environment).

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

const USE_GPU = get(ENV, "FRMF_NR_GPU", "0") == "1"
if USE_GPU
    using AMDGPU
end
to_dev = USE_GPU ? AMDGPU.ROCArray : identity

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "nr_convergence_pp_odetable.h5")
mkpath(dirname(outfile))

const N_RUN = parse(Int, get(ENV, "FRMF_NR_N", "512"))
const L_RUN = parse(Float64, get(ENV, "FRMF_NR_L", "100.0"))
const SEED  = parse(Int, get(ENV, "FRMF_NR_SEED", "1"))
const ZS    = [4.99898, 0.0]
const NRS   = [15, 29, 57, 113]          # steps 14, 28, 56, 112 -- each nests in the next
const INTERP = [true, false]

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)

@printf("peak-radius (ODE table) n_R convergence: N=%d L=%.0f seed=%d, n_R=%s, device=%s, threads=%d\n\n",
        N_RUN, L_RUN, SEED, NRS, USE_GPU ? "gpu" : "cpu", Threads.nthreads()); flush(stdout)

dh, norm, _ = generate_field(N_RUN, L_RUN, A, cosmo; seed=SEED)
cached = (a,b,c,d; seed=0, anti=false) -> (dh, norm, nothing)

res = Dict{Tuple{Bool,Int,Int},Any}()
function flush_results()
    h5open(outfile, "w") do f
        f["z"] = ZS; f["n_R_list"] = NRS; f["interp"] = collect(INTERP)
        for ((itp, nr, iz), r) in res
            g = create_group(f, "$(itp ? "interp" : "floor")_nR$(nr)_z$(iz)")
            g["M"] = r.M; g["n"] = r.n
            at = HDF5.attributes(g)
            at["halos"] = r.halos; at["massfrac"] = r.frac; at["seconds"] = r.t
        end
        at = HDF5.attributes(f)
        at["N"]=N_RUN; at["L"]=L_RUN; at["seed"]=SEED
        at["note"] = "nested n_R (steps 14/28/56/112) over a fixed [R_min,R_max]"
    end
end

for itp in INTERP, nr in NRS, (iz, z) in enumerate(ZS)
    t = @elapsed r = compute_pp(N_RUN, L_RUN, z, cosmo; n_R=nr,
                                barrier=ODETableBarrier(1.0), radius_mode=:rmax,
                                interpolate=itp, Nreal=1, seed=SEED, generator=cached,
                                fftw_threads=8, to_device=to_dev)
    dlnM = log(r.M[end]/r.M[1])/(length(r.M)-1)
    frac = sum(r.n .* r.M) * dlnM / rho_bar_m(cosmo)
    res[(itp, nr, iz)] = (M=r.M, n=r.n, halos=r.n_halos_mean, frac=frac, t=t)
    @printf("  %-6s n_R=%-4d z=%.3f  %5.0f s  halos=%-8.0f massfrac=%.4f\n",
            itp ? "interp" : "floor", nr, z, t, r.n_halos_mean, frac); flush(stdout)
    flush_results()      # write after every run: a long job must not be all-or-nothing
end

println("\nwrote $outfile"); println("NR_DONE")
