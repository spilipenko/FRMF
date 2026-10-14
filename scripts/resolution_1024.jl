# scripts/resolution_1024.jl
# Resolution test of the peak-patch family at N=1024, GPU. Methods P1 and PR4 on Gaussian ICs,
# L=100 h-1 Mpc, z=5 and z=0.
#
# Three configurations, so the comparison is not confounded by sample variance:
#   N=1024              the new high-resolution reference.
#   N=512  mode-matched the N=1024 field low-passed to N=512's Nyquist via _truncate_rfft and
#                       rescaled by (512/1024)^1.5. Shares the N=1024 modes exactly, so the
#                       1024-vs-512 difference is resolution alone.
#   N=512  independent  a native N=512 draw with the same seed. generate_field draws its white
#                       noise in REAL space, so this shares only the seed integer with the
#                       others -- it is a different realization, and the gap between it and the
#                       mode-matched run measures the sample-variance confound directly.
#
# Each N keeps its own mass grid (R_min = 3L/N); no interpolation or re-binning between them.
#
# Usage: JULIA_NUM_THREADS=16 julia --project=. scripts/resolution_1024.jl [out.h5]
#   FRMF_RES_NHI / FRMF_RES_NLO override the pair (default 1024/512) for smoke tests.

using Printf, Statistics, HDF5
using AMDGPU
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "resolution_1024.h5")
mkpath(dirname(outfile))

const NHI   = parse(Int, get(ENV, "FRMF_RES_NHI", "1024"))
const NLO   = parse(Int, get(ENV, "FRMF_RES_NLO", "512"))
const L_RUN = parse(Float64, get(ENV, "FRMF_RES_L", "100.0"))
const SEED  = parse(Int, get(ENV, "FRMF_RES_SEED", "1"))
const N_R   = parse(Int, get(ENV, "FRMF_RES_NR", "30"))
const ZS    = [4.99898, 0.0]
const METHODS = ["P1", "PR4"]
const CFGS  = [(NHI,"hi"), (NLO,"matched"), (NLO,"indep")]

@assert NHI == 2*NLO "the low-pass truncation requires NHI == 2*NLO"

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)

# Read the driver's own counters from sysfs rather than an AMDGPU.jl API: the memory-info
# entry point has moved between AMDGPU versions (2.5.1 here, 2.8.0 on the other host) and this
# works on both. Falls back silently if the card path differs.
function memreport(tag)
    base = "/sys/class/drm/card1/device"
    rd(n) = try parse(Float64, strip(read(joinpath(base, n), String)))/2^30 catch; NaN end
    g, v = rd("mem_info_gtt_used"), rd("mem_info_vram_used")
    rss = try parse(Float64, split(read("/proc/self/statm", String))[2])*4096/2^30 catch; NaN end
    @printf("    [%s] gtt %.1f GiB, vram %.1f GiB, rss %.1f GiB\n", tag, g, v, rss)
    flush(stdout)
end


const PARTDIR = joinpath(@__DIR__, "..", "results", "comparison", "res1024_parts")
unitname(N, cfg, mt, iz) = "$(N)_$(cfg)_$(mt)_z$(iz).h5"
allunits() = [(N, cfg, mt, iz) for (N, cfg) in CFGS for mt in METHODS for iz in 1:length(ZS)]
isdone(u) = isfile(joinpath(PARTDIR, unitname(u...)))

# Field for one configuration. Regenerated per unit rather than held across units: at N=1024
# the rfft alone is 4.3 GiB, and holding it while PR4 allocates contributed to the peak that
# took the host down. Deterministic from the seed, so this costs time, not reproducibility.
function field_for(N, cfg)
    if cfg == "matched"
        dhHI, _, _ = generate_field(NHI, L_RUN, A, cosmo; seed=SEED)
        dh = FRMF.GridField._truncate_rfft(dhHI, N) .* Float32((N/NHI)^1.5)
        dhHI = nothing; GC.gc()
        return (dh, Float32(N^1.5 / L_RUN^1.5))
    else
        dh, nf, _ = generate_field(N, L_RUN, A, cosmo; seed=SEED)
        return (dh, nf)
    end
end

function run_unit(N, cfg, mt, iz)
    mkpath(PARTDIR)
    out = joinpath(PARTDIR, unitname(N, cfg, mt, iz))
    if isfile(out); println("already done: ", basename(out)); return; end
    z = ZS[iz]
    @printf("unit N=%d cfg=%s method=%s z=%.3f\n", N, cfg, mt, z); flush(stdout)
    memreport("start")
    dh, nf = field_for(N, cfg)
    cached = (a,b,c,d; seed=0, anti=false) -> (dh, nf, nothing)
    memreport("field ready")
    t = @elapsed r = if mt == "P1"
        compute_pp(N, L_RUN, z, cosmo; n_R=N_R, barrier=ConstantBarrier(),
                   Nreal=1, seed=SEED, generator=cached, fftw_threads=8, to_device=ROCArray)
    else
        compute_pr(N, L_RUN, z, cosmo; n_R=N_R, barrier=ODETableBarrier(1.0),
                   radius_mode=:rmax, interpolate=true, Nreal=1, seed=SEED,
                   generator=cached, fftw_threads=8, to_device=ROCArray)
    end
    dlnM = log(r.M[end]/r.M[1])/(length(r.M)-1)
    frac = sum(r.n .* r.M) * dlnM / rho_bar_m(cosmo)
    @printf("  N=%-5d %-8s %-4s z=%.3f  %6.0f s  halos=%-8.0f massfrac=%.4f\n",
            N, cfg, mt, z, t, r.n_halos_mean, frac); flush(stdout)
    memreport("done")
    # write to a temp name then rename: a crash mid-write must not leave a half file that the
    # restart would mistake for a finished unit
    tmp = out * ".tmp"
    h5open(tmp, "w") do f
        f["M"] = r.M; f["n"] = r.n
        at = HDF5.attributes(f)
        at["N"]=N; at["cfg"]=cfg; at["method"]=mt; at["iz"]=iz; at["z"]=z
        at["halos"]=r.n_halos_mean; at["massfrac"]=frac; at["seconds"]=t
        at["L"]=L_RUN; at["seed"]=SEED; at["n_R"]=N_R
    end
    mv(tmp, out; force=true)
    println("wrote ", basename(out)); println("UNIT_DONE")
end

function do_status()
    us = allunits(); d = count(isdone, us)
    @printf("units: %d done / %d total\n", d, length(us))
    for u in us
        @printf("  %-6s N=%-5d %-8s %-4s z%d\n", isdone(u) ? "DONE" : "todo",
                u[1], u[2], u[3], u[4])
    end
    d == length(us) && println("ALL_UNITS_DONE")
end

function do_collect(outfile)
    us = allunits(); miss = filter(!isdone, us)
    isempty(miss) || @printf("WARNING: %d unit(s) missing; collecting what exists\n", length(miss))
    Ms = Dict{Int,Vector{Float64}}()
    h5open(outfile, "w") do f
        f["z"] = ZS; f["method_tags"] = METHODS
        f["cfg_N"] = [c[1] for c in CFGS]; f["cfg_tag"] = [c[2] for c in CFGS]
        for u in us
            isdone(u) || continue
            N, cfg, mt, iz = u
            h5open(joinpath(PARTDIR, unitname(u...)), "r") do g
                Ms[N] = read(g["M"])
                gname = "$(cfg)_N$(N)"
                grp = haskey(f, gname) ? f[gname] : create_group(f, gname)
                grp["n_$(mt)_z$(iz)"] = read(g["n"])
                HDF5.attributes(grp)["halos_$(mt)_z$(iz)"] = read(HDF5.attributes(g)["halos"])
            end
        end
        for (N, M) in Ms
            gg = create_group(f, "M_N$N"); gg["M"] = M
        end
        at = HDF5.attributes(f)
        at["L"]=L_RUN; at["seed"]=SEED; at["n_R"]=N_R; at["N_hi"]=NHI; at["N_lo"]=NLO
        at["complete"] = isempty(miss) ? 1 : 0
        at["note"] = "each N on its own mass grid; matched = N_hi field low-passed to N_lo Nyquist"
    end
    println("wrote $outfile"); println("COLLECT_DONE")
end

if isempty(ARGS) || ARGS[1] == "--status"
    do_status()
elseif ARGS[1] == "--unit"
    length(ARGS) >= 2 || error("--unit needs <N>:<cfg>:<method>:<iz>")
    p = split(ARGS[2], ":")
    length(p) == 4 || error("bad unit spec $(ARGS[2])")
    run_unit(parse(Int, p[1]), String(p[2]), String(p[3]), parse(Int, p[4]))
elseif ARGS[1] == "--collect"
    do_collect(length(ARGS) >= 2 ? ARGS[2] :
               joinpath(@__DIR__, "..", "results", "comparison", "resolution_1024.h5"))
else
    error("unknown mode $(ARGS[1])")
end
