# scripts/resolution_test.jl
# Resolution check for the peak-patch family: run P1 and PR4 on the same Gaussian field setup at
# N=256 and N=512, same box L=100, and compare the mass functions at z=5 and z=0.
#
# Each resolution keeps its OWN mass grid. The grid is tied to N through R_min = 3L/N, so N=256
# cannot produce halos below ~5.9e11 h-1 Msun where N=512 reaches ~7.4e10. The curves are
# therefore plotted as-is on their own grids, with no interpolation or re-binning between them:
# peak-patch masses are quantised by the filter grid, which makes interpolation across grids
# unsound. The question the plot answers is whether the two curves lie on top of each other
# wherever both resolutions have halos, with disagreement confined to N=256's low-mass end.
#
# THREE configurations are run, because the obvious two-run comparison is confounded:
#   N=512            the reference.
#   N=256 (seeded)   generate_field draws white noise in REAL space (randn over an N^3 array),
#                    so the same seed at a different N is a completely different realization --
#                    it shares the seed integer, not the modes. Differences against N=512
#                    therefore carry full sample variance, which at z=5 (tens of halos) swamps
#                    any resolution effect. This is what an independently-run low-resolution
#                    box looks like.
#   N=256 (matched)  the N=512 field low-passed to N=256's Nyquist via _truncate_rfft and
#                    rescaled by (256/512)^1.5. Verified to reproduce the N=512 smoothed RMS to
#                    1e-5 at R=3-20, so it holds identical large-scale modes. Sample variance
#                    cancels and the comparison isolates resolution alone. This is the run that
#                    actually answers the question.
#
# Usage: JULIA_NUM_THREADS=16 julia --project=. scripts/resolution_test.jl [out.h5]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "resolution_test.h5")
mkpath(dirname(outfile))

const L_RUN = 100.0
const SEED  = 1
const N_R   = 30
const ZS    = [4.99898, 0.0]
const NS    = [256, 512]
const CFGS  = [(256,"seeded"), (256,"matched"), (512,"ref")]
const METHODS = ["P1", "PR4"]

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)

@printf("Resolution test, Gaussian ICs: L=%.0f seed=%d n_R=%d, threads=%d\n\n",
        L_RUN, SEED, N_R, Threads.nthreads()); flush(stdout)

function run_all()
    n_out = Dict{Tuple{Int,String,String,Int},Vector{Float64}}()
    M_out = Dict{Int,Vector{Float64}}()
    h_out = Dict{Tuple{Int,String,String,Int},Float64}()
    dh512, nf512, _ = generate_field(512, L_RUN, A, cosmo; seed=SEED)
    for (N, cfg) in CFGS
        dh, nf = if cfg == "matched"
            # low-pass the N=512 field to N=256's Nyquist; (N_lo/N_hi)^1.5 restores the
            # amplitude convention (verified against the N=512 smoothed RMS to 1e-5)
            (FRMF.GridField._truncate_rfft(dh512, N) .* Float32((N/512)^1.5),
             Float32(N^1.5 / L_RUN^1.5))
        elseif N == 512
            (dh512, nf512)
        else
            g = generate_field(N, L_RUN, A, cosmo; seed=SEED); (g[1], g[2])
        end
        cached = (a,b,c,d; seed=0, anti=false) -> (dh, nf, nothing)
        for mt in METHODS, (iz,z) in enumerate(ZS)
            t = @elapsed r = if mt == "P1"
                compute_pp(N, L_RUN, z, cosmo; n_R=N_R, barrier=ConstantBarrier(),
                           Nreal=1, seed=SEED, generator=cached, fftw_threads=8)
            else
                compute_pr(N, L_RUN, z, cosmo; n_R=N_R, barrier=ODETableBarrier(1.0),
                           radius_mode=:rmax, Nreal=1, seed=SEED, generator=cached,
                           fftw_threads=8)
            end
            n_out[(N,cfg,mt,iz)] = r.n; h_out[(N,cfg,mt,iz)] = r.n_halos_mean
            M_out[N] = r.M
            @printf("  N=%-4d %-8s %-4s z=%.3f  %5.0f s  halos=%-7.0f M_min=%.3e\n",
                    N, cfg, mt, z, t, r.n_halos_mean, r.M[1]); flush(stdout)
        end
    end
    (n_out, M_out, h_out)
end
n_out, M_out, h_out = run_all()

h5open(outfile, "w") do f
    f["z"] = ZS; f["method_tags"] = METHODS
    f["cfg_N"] = [c[1] for c in CFGS]; f["cfg_tag"] = [c[2] for c in CFGS]
    for N in NS
        g = create_group(f, "M_N$N"); g["M"] = M_out[N]
    end
    for (N, cfg) in CFGS
        g = create_group(f, "$(cfg)_N$(N)")
        for mt in METHODS, iz in 1:length(ZS)
            g["n_$(mt)_z$(iz)"] = n_out[(N,cfg,mt,iz)]
            HDF5.attributes(g)["halos_$(mt)_z$(iz)"] = h_out[(N,cfg,mt,iz)]
        end
    end
    at = HDF5.attributes(f)
    at["L"]=L_RUN; at["seed"]=SEED; at["n_R"]=N_R
    at["note"] = "each N keeps its own mass grid; no interpolation between resolutions. " *
                 "matched = N=512 field low-passed to N=256 Nyquist (sample variance cancels)"
end
println("\nwrote $outfile"); println("RES_DONE")
