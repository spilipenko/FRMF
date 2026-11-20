# scripts/fc_scan.jl
# Scan the barrier height factor f_c for pp x odetable (peak-radius + ODE table) and
# shoreline x odetable, against every simulation variant, to find the value that best reproduces
# the measured mass-function AMPLITUDE.
#
# Motivation. shoreline x odetable is known to need f_c ~ 0.84 to be acceptable, the
# Sheth-Mo-Tormen calibration sqrt(a) = sqrt(0.707) = 0.8408. SMT introduced it as a fit to
# simulations because an ellipsoidal barrier is always >= spherical, so an uncalibrated
# ellipsoidal threshold yields too few halos. BM96 collapse is also ellipsoidal but was never
# calibrated this way -- and was never tested at low mass or high redshift. The question is
# whether the peak-radius machinery needs a smaller correction than the shoreline does, i.e.
# whether pp x odetable's best f_c sits closer to 1.
#
# f_c is a pure barrier-height multiplier (since 2026-10-17): B = f_c * (Delta_c/D) * T(u,s),
# exactly f_c at every cell and redshift. Fitting it under the older convention would have
# absorbed a shape-rescaling artifact and not been comparable with SMT's number.
#
# Same geometry, seeds, n_R and IC models as scripts/total_comparison.jl, so the f_c=1.0 runs
# already there are reused rather than recomputed.
#
# Usage:
#   julia --project=. scripts/fc_scan.jl --status
#   julia --project=. scripts/fc_scan.jl --unit baldi:gaussian:pp_odetable:0.90:1
#   bash scripts/run_fc_scan.sh

using Printf, Statistics, HDF5
const USE_GPU = get(ENV, "FRMF_TC_GPU", "1") == "1"
if USE_GPU
    using AMDGPU
end
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF
to_dev = USE_GPU ? AMDGPU.ROCArray : identity

const OUT     = joinpath(@__DIR__, "..", "results", "comparison", "fc_scan")
const PARTDIR = joinpath(OUT, "parts")
const TOTAL   = joinpath(@__DIR__, "..", "results", "comparison", "total")
const N_R     = parse(Int, get(ENV, "FRMF_TC_NR", "30"))
const N_GRID  = parse(Int, get(ENV, "FRMF_TC_N", "512"))
# 1.00 is reused from results/comparison/total. Overridable so a refinement pass can add
# factors near the located minimum without recomputing the bracket.
const FACTORS = [parse(Float64, x) for x in split(get(ENV, "FRMF_FC_LIST", "0.80,0.90,1.10"), ",")]
# Restrict which methods a pass runs, so the pp x odetable refinement and the
# shoreline x odetable bracketing can use different factor lists.
const ONLY_M = split(get(ENV, "FRMF_FC_METHODS", "shoreline_odetable,pp_odetable"), ",")

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
const A_NORM = normalize_amplitude(cosmo)

struct SimSet; name::String; L::Float64; nreal::Int; z::Vector{Float64}; ics::Vector{String}; end
const SETS = Dict(
    "baldi" => SimSet("baldi", 100.0, 8, [4.99898, 2.99992, 1.49935, 0.0],
                      ["gaussian", "p1e4", "m1e4"]),
    "stahl" => SimSet("stahl", 500.0, 4, [2.99992, 1.49865, 0.0], ["gaussian", "m600"]))
const SETORDER = ["baldi", "stahl"]

function generator_for(ic::String)
    ic == "gaussian" && return (N,L,A,c; seed=42, anti=false) -> generate_field(N,L,A,c; seed=seed)
    if ic == "p1e4"
        F = make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05, n_ng=2)
        return (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F; seed=seed, zero_pad=false)
    elseif ic == "m1e4"
        F = make_fnl_tanh(-1e4, -10.0, cosmo; k0_Mpc=0.05, n_ng=2)
        return (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F; seed=seed, zero_pad=false)
    elseif ic == "m600"
        F = make_fnl_step(-600.0)
        return (N,L,A,c; seed=42, anti=false) -> generate_fk_field(N,L,A,c,F; seed=seed, zero_pad=true)
    end
    error("unknown IC $ic")
end

ftag(f) = @sprintf("%03d", round(Int, 1000f))
unitname(set, ic, m, f, iz) = "$(set)_$(ic)_$(m)_f$(ftag(f))_z$(iz).h5"
function allunits()
    u = Tuple{String,String,String,Float64,Int}[]
    for sn in SETORDER
        S = SETS[sn]
        for ic in S.ics, f in FACTORS
            "shoreline_odetable" in ONLY_M && push!(u, (sn, ic, "shoreline_odetable", f, 0))  # vector z
            if "pp_odetable" in ONLY_M
                for iz in 1:length(S.z); push!(u, (sn, ic, "pp_odetable", f, iz)); end
            end
        end
    end
    u
end
isdone(u) = isfile(joinpath(PARTDIR, unitname(u...)))

function run_unit(set, ic, m, f, iz)
    S = SETS[set]; mkpath(PARTDIR)
    out = joinpath(PARTDIR, unitname(set, ic, m, f, iz))
    isfile(out) && (println("already done: ", basename(out)); return)
    gen = generator_for(ic)
    kw = (n_R=N_R, Nreal=S.nreal, seed=1, generator=gen, fftw_threads=8, to_device=to_dev)
    @printf("unit %s/%s/%s f=%.2f iz=%d\n", set, ic, m, f, iz); flush(stdout)
    t = @elapsed r = if m == "shoreline_odetable"
        compute_shoreline(N_GRID, S.L, S.z, cosmo; barrier=ODETableBarrier(f), kw...)
    else
        compute_pp(N_GRID, S.L, S.z[iz], cosmo; barrier=ODETableBarrier(f),
                   radius_mode=:rmax, interpolate=true, kw...)
    end
    nmat = m == "shoreline_odetable" ? r.n : reshape(r.n, :, 1)
    smat = m == "shoreline_odetable" ? r.n_std : reshape(r.n_std, :, 1)
    zvec = m == "shoreline_odetable" ? S.z : [S.z[iz]]
    @printf("  done in %.0f s\n", t); flush(stdout)
    tmp = out * ".tmp"
    h5open(tmp, "w") do h
        h["M"] = r.M; h["n"] = nmat; h["n_std"] = smat; h["z"] = zvec
        at = HDF5.attributes(h)
        at["set"]=set; at["ic"]=ic; at["method"]=m; at["factor"]=f; at["iz"]=iz
        at["N"]=N_GRID; at["L"]=S.L; at["Nreal"]=S.nreal; at["n_R"]=N_R; at["seconds"]=t
    end
    mv(tmp, out; force=true)
    println("wrote ", basename(out)); println("UNIT_DONE")
end

if isempty(ARGS) || ARGS[1] == "--status"
    us = allunits(); d = count(isdone, us)
    @printf("units: %d done / %d total\n", d, length(us))
    for u in us; isdone(u) || @printf("  todo %s:%s:%s:%.2f:%d\n", u...); end
    d == length(us) && println("ALL_UNITS_DONE")
elseif ARGS[1] == "--unit"
    p = split(ARGS[2], ":"); length(p) == 5 || error("spec <set>:<ic>:<method>:<factor>:<iz>")
    run_unit(String(p[1]), String(p[2]), String(p[3]), parse(Float64, p[4]), parse(Int, p[5]))
else
    error("unknown mode $(ARGS[1])")
end
