# scripts/total_comparison.jl
# All FRMF methods against all current simulation sets, on a single consistent footing.
#
# Methods (12). The first seven go through compute_frmf, which takes a VECTOR of redshifts and
# so covers every z of a set in one pass (the expensive per-scale tensor is computed once per
# realization and reused across z). The last five are catalogue methods and need one pass per z.
#
#   A        exceedance,  constant barrier          compute_frmf(shoreline=false)
#   B        shoreline,   constant barrier          ConstantBarrier()
#   D        shoreline,   ST moving barrier         STBarrier()
#   DD       shoreline,   diffusing barrier         DiffusingBarrier()        (D_B = 0.41)
#   E        shoreline,   Sandvik deformation       DeformationBarrier(1.0)
#   E2       shoreline,   BM96 ODE table            ODETableBarrier(1.0)
#   E2mod    shoreline,   BM96 ODE table rescaled   ODETableBarrier(0.84)
#   P1       peak-patch,  constant barrier          compute_pp
#   PR1..PR4 peak-radius, constant/ESPtau/Sandvik/ODE-table   compute_pr (Rmax interpolated)
#
# Simulation sets. Each FRMF run matches its set's geometry, seeds and IC model exactly, so the
# comparison is against the field the simulation actually evolved:
#   baldi   N=512 L=100, 8 unpaired seeds, z = 4.99898, 2.99992, 1.49935, 0
#           gaussian / fnl_tanh +1e4 / fnl_tanh -1e4, NO zero-padding (as make_ics_baldi_tab.jl)
#   stahl   N=512 L=500, 4 unpaired seeds, z = 2.99992, 1.49865, 0
#           gaussian / fnl_step -600, zero-padded (as make_ics_stahl_tab.jl)
# z=5 is omitted for stahl: at L=500 the mass grid starts at 9.3e12 and the box holds almost
# nothing that massive at that redshift (see stahl_sim_mf_summary.txt).
#
# Everything uses the tabulated P(k), since that is what the simulations were run with, and
# n_R=30 throughout.
#
# Crash safety: one unit per process, each writing its own part file immediately and exiting,
# so memory returns to the OS between units and a failure costs at most the unit in flight.
#
# Usage:
#   julia --project=. scripts/total_comparison.jl --status
#   julia --project=. scripts/total_comparison.jl --unit baldi:gaussian:E2:0
#   julia --project=. scripts/total_comparison.jl --collect
#   bash scripts/run_total_comparison.sh          # driver: all missing units, resumable

using Printf, Statistics, HDF5
const USE_GPU = get(ENV, "FRMF_TC_GPU", "1") == "1"
if USE_GPU
    using AMDGPU
end
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF
to_dev = USE_GPU ? AMDGPU.ROCArray : identity

const OUTDIR  = joinpath(@__DIR__, "..", "results", "comparison", "total")
const PARTDIR = joinpath(OUTDIR, "parts")
const N_R     = parse(Int, get(ENV, "FRMF_TC_NR", "30"))
const N_GRID  = parse(Int, get(ENV, "FRMF_TC_N", "512"))

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
const A_NORM = normalize_amplitude(cosmo)

# --- simulation sets -----------------------------------------------------------------------
struct SimSet
    name::String; L::Float64; nreal::Int; z::Vector{Float64}; ics::Vector{String}
end
const SETS = Dict(
    "baldi" => SimSet("baldi", 100.0, 8, [4.99898, 2.99992, 1.49935, 0.0],
                      ["gaussian", "p1e4", "m1e4"]),
    "stahl" => SimSet("stahl", 500.0, 4, [2.99992, 1.49865, 0.0],
                      ["gaussian", "m600"]),
)
const SETORDER = ["baldi", "stahl"]

# IC generators. zero_pad matches how each set's simulation ICs were actually generated.
function generator_for(set::String, ic::String)
    if ic == "gaussian"
        return (N, L, A, c; seed=42, anti=false) -> generate_field(N, L, A, c; seed=seed)
    elseif ic == "p1e4"
        F = make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05, n_ng=2)
        return (N, L, A, c; seed=42, anti=false) ->
            generate_fk_field(N, L, A, c, F; seed=seed, zero_pad=false)
    elseif ic == "m1e4"
        F = make_fnl_tanh(-1e4, -10.0, cosmo; k0_Mpc=0.05, n_ng=2)
        return (N, L, A, c; seed=42, anti=false) ->
            generate_fk_field(N, L, A, c, F; seed=seed, zero_pad=false)
    elseif ic == "m600"
        F = make_fnl_step(-600.0)
        return (N, L, A, c; seed=42, anti=false) ->
            generate_fk_field(N, L, A, c, F; seed=seed, zero_pad=true)
    end
    error("unknown IC $ic")
end

# --- methods -------------------------------------------------------------------------------
const FRMF_METHODS = ["A", "B", "D", "DD", "E", "E2", "E2mod"]
const CAT_METHODS  = ["P1", "PR1", "PR2", "PR3", "PR4"]
const METHODS = vcat(FRMF_METHODS, CAT_METHODS)
isfrmf(m) = m in FRMF_METHODS

function run_frmf(m, S, gen)
    kw = (n_R=N_R, Nreal=S.nreal, seed=1, generator=gen, fftw_threads=8, to_device=to_dev)
    m == "A"     && return compute_frmf(N_GRID, S.L, S.z, cosmo; shoreline=false, kw...)
    m == "B"     && return compute_frmf(N_GRID, S.L, S.z, cosmo; barrier=ConstantBarrier(), kw...)
    m == "D"     && return compute_frmf(N_GRID, S.L, S.z, cosmo; barrier=STBarrier(), kw...)
    m == "DD"    && return compute_frmf(N_GRID, S.L, S.z, cosmo; barrier=DiffusingBarrier(), kw...)
    m == "E"     && return compute_frmf(N_GRID, S.L, S.z, cosmo; barrier=DeformationBarrier(1.0), kw...)
    m == "E2"    && return compute_frmf(N_GRID, S.L, S.z, cosmo; barrier=ODETableBarrier(1.0), kw...)
    m == "E2mod" && return compute_frmf(N_GRID, S.L, S.z, cosmo; barrier=ODETableBarrier(0.84), kw...)
    error("unknown frmf method $m")
end

function run_cat(m, S, gen, z)
    kw = (n_R=N_R, Nreal=S.nreal, seed=1, generator=gen, fftw_threads=8, to_device=to_dev)
    m == "P1"  && return compute_pp(N_GRID, S.L, z, cosmo; barrier=ConstantBarrier(), kw...)
    pr(b) = compute_pr(N_GRID, S.L, z, cosmo; barrier=b, radius_mode=:rmax, interpolate=true, kw...)
    m == "PR1" && return pr(ConstantBarrier())
    m == "PR2" && return pr(ESPTauBarrier())
    m == "PR3" && return pr(DeformationBarrier(1.0))
    m == "PR4" && return pr(ODETableBarrier(1.0))
    error("unknown catalogue method $m")
end

# --- unit bookkeeping ----------------------------------------------------------------------
unitname(set, ic, m, iz) = "$(set)_$(ic)_$(m)_z$(iz).h5"
function allunits()
    u = Tuple{String,String,String,Int}[]
    for sn in SETORDER
        S = SETS[sn]
        for ic in S.ics, m in METHODS
            if isfrmf(m); push!(u, (sn, ic, m, 0))
            else; for iz in 1:length(S.z); push!(u, (sn, ic, m, iz)); end
            end
        end
    end
    u
end
isdone(u) = isfile(joinpath(PARTDIR, unitname(u...)))

function run_unit(set, ic, m, iz)
    haskey(SETS, set) || error("unknown set $set")
    S = SETS[set]; mkpath(PARTDIR)
    out = joinpath(PARTDIR, unitname(set, ic, m, iz))
    isfile(out) && (println("already done: ", basename(out)); return)
    gen = generator_for(set, ic)
    @printf("unit %s/%s/%s iz=%d  (N=%d L=%.0f Nreal=%d n_R=%d, %s)\n",
            set, ic, m, iz, N_GRID, S.L, S.nreal, N_R, USE_GPU ? "gpu" : "cpu"); flush(stdout)
    t = @elapsed r = isfrmf(m) ? run_frmf(m, S, gen) : run_cat(m, S, gen, S.z[iz])
    nmat = isfrmf(m) ? r.n : reshape(r.n, :, 1)
    zvec = isfrmf(m) ? S.z : [S.z[iz]]
    @printf("  done in %.0f s\n", t); flush(stdout)
    tmp = out * ".tmp"
    h5open(tmp, "w") do f
        f["M"] = r.M; f["n"] = nmat; f["z"] = zvec
        at = HDF5.attributes(f)
        at["set"]=set; at["ic"]=ic; at["method"]=m; at["iz"]=iz
        at["N"]=N_GRID; at["L"]=S.L; at["Nreal"]=S.nreal; at["n_R"]=N_R; at["seconds"]=t
        at["dim_order"] = "n[mass, redshift]"
    end
    mv(tmp, out; force=true)
    println("wrote ", basename(out)); println("UNIT_DONE")
end

function do_status()
    us = allunits(); d = count(isdone, us)
    @printf("units: %d done / %d total\n", d, length(us))
    for sn in SETORDER
        sub = filter(u -> u[1] == sn, us)
        @printf("  %-6s %d/%d\n", sn, count(isdone, sub), length(sub))
    end
    for u in us; isdone(u) || @printf("  todo %s/%s/%s z%d\n", u...); end
    d == length(us) && println("ALL_UNITS_DONE")
end

function do_collect()
    us = allunits(); miss = filter(!isdone, us)
    isempty(miss) || @printf("WARNING: %d unit(s) missing; collecting what exists\n", length(miss))
    for sn in SETORDER
        S = SETS[sn]
        out = joinpath(OUTDIR, "frmf_$(sn).h5")
        h5open(out, "w") do f
            f["z"] = S.z; f["method_tags"] = METHODS; f["ic_tags"] = S.ics
            Mref = Float64[]
            for ic in S.ics, m in METHODS
                nz = length(S.z); acc = fill(NaN, 0, 0)
                for iz in (isfrmf(m) ? [0] : collect(1:nz))
                    p = joinpath(PARTDIR, unitname(sn, ic, m, iz)); isfile(p) || continue
                    h5open(p, "r") do g
                        M = read(g["M"]); n = read(g["n"])
                        isempty(Mref) && (Mref = M)
                        isempty(acc) && (acc = fill(NaN, length(M), nz))
                        if isfrmf(m); acc[:, :] = n else acc[:, iz] = n[:, 1] end
                    end
                end
                isempty(acc) && continue
                grp = haskey(f, ic) ? f[ic] : create_group(f, ic)
                grp["n_$m"] = acc
            end
            isempty(Mref) || (f["M"] = Mref)
            at = HDF5.attributes(f)
            at["N"]=N_GRID; at["L"]=S.L; at["Nreal"]=S.nreal; at["n_R"]=N_R
            at["complete"] = isempty(filter(u -> u[1]==sn, miss)) ? 1 : 0
        end
        println("wrote ", out)
    end
    println("COLLECT_DONE")
end

if isempty(ARGS) || ARGS[1] == "--status"
    do_status()
elseif ARGS[1] == "--unit"
    p = split(ARGS[2], ":"); length(p) == 4 || error("unit spec <set>:<ic>:<method>:<iz>")
    run_unit(String(p[1]), String(p[2]), String(p[3]), parse(Int, p[4]))
elseif ARGS[1] == "--collect"
    do_collect()
else
    error("unknown mode $(ARGS[1])")
end
