# scripts/total_comparison.jl
# All 3 methods x 6 barriers against all current simulation sets, on one consistent footing.
#
# The 3 x 6 grid. Every combination of method and barrier is a valid FRMF estimator:
#
#   methods  exceedance   compute_exceedance (Press-Schechter cloud-in-cloud x2)
#            shoreline    compute_shoreline  (first-upcrossing)
#            pp           compute_pp         (peak-radius, Rmax interpolated)
#   barriers constant, st, diffusing, deformation, esptau, odetable
#            (ConstantBarrier / STBarrier / DiffusingBarrier / DeformationBarrier /
#             ESPTauBarrier / ODETableBarrier)
#
# exceedance and shoreline take a VECTOR of redshifts and cover every z of a set in one pass
# (the expensive per-scale tensor is computed once per realization and reused across z); pp is
# a catalogue method and needs one pass per z.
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
#   julia --project=. scripts/total_comparison.jl --unit baldi:gaussian:exceedance_odetable:0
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
const BARRIERS     = ["constant", "st", "diffusing", "deformation", "esptau", "odetable"]
const FRMF_METHODS = ["exceedance", "shoreline"]            # vector-z, one pass per combo
const CAT_METHODS  = ["pp"]                                  # per-z catalogue method
const COMBOS = [m * "_" * b for m in vcat(FRMF_METHODS, CAT_METHODS) for b in BARRIERS]
isfrmf_combo(c) = any(m -> startswith(c, m * "_"), FRMF_METHODS)

# Sheth-Mo-Tormen height calibration sqrt(a) = sqrt(0.707) = 0.8408, applied to the three
# ellipsoidal barriers (deformation / esptau / odetable) in the FIELD-COUNTING methods
# (exceedance and shoreline). Without it an ellipsoidal barrier is always >= the constant
# barrier and yields too few halos. The peak-patch method (compute_pp) counts peaks rather
# than the whole cell population, so it does not need this calibration and keeps factor=1.0.
const ELL_FACTOR = 0.84

function barrier_for(name::String, factor::Float64)
    name == "constant"    && return ConstantBarrier()
    name == "st"          && return STBarrier()
    name == "diffusing"   && return DiffusingBarrier()
    name == "deformation" && return DeformationBarrier(factor)
    name == "esptau"      && return ESPTauBarrier(0.5, factor)
    name == "odetable"    && return ODETableBarrier(factor)
    error("unknown barrier $name")
end

function run_frmf(method::String, barrier::String, S, gen)
    b = barrier_for(barrier, ELL_FACTOR)
    kw = (n_R=N_R, Nreal=S.nreal, seed=1, generator=gen, fftw_threads=8, to_device=to_dev,
          barrier=b)
    method == "exceedance" && return compute_exceedance(N_GRID, S.L, S.z, cosmo; kw...)
    method == "shoreline"  && return compute_shoreline(N_GRID, S.L, S.z, cosmo; kw...)
    error("unknown frmf method $method")
end

function run_cat(barrier::String, S, gen, z)
    b = barrier_for(barrier, 1.0)
    kw = (n_R=N_R, Nreal=S.nreal, seed=1, generator=gen, fftw_threads=8, to_device=to_dev)
    return compute_pp(N_GRID, S.L, z, cosmo; barrier=b, radius_mode=:rmax, interpolate=true,
                      kw...)
end

# --- unit bookkeeping ----------------------------------------------------------------------
unitname(set, ic, combo, iz) = "$(set)_$(ic)_$(combo)_z$(iz).h5"
function allunits()
    u = Tuple{String,String,String,Int}[]
    for sn in SETORDER
        S = SETS[sn]
        for ic in S.ics, combo in COMBOS
            if isfrmf_combo(combo); push!(u, (sn, ic, combo, 0))
            else; for iz in 1:length(S.z); push!(u, (sn, ic, combo, iz)); end
            end
        end
    end
    u
end
isdone(u) = isfile(joinpath(PARTDIR, unitname(u...)))

function run_unit(set, ic, combo, iz)
    haskey(SETS, set) || error("unknown set $set")
    S = SETS[set]; mkpath(PARTDIR)
    out = joinpath(PARTDIR, unitname(set, ic, combo, iz))
    isfile(out) && (println("already done: ", basename(out)); return)
    gen = generator_for(set, ic)
    method, barrier = String.(split(combo, "_", limit=2))
    @printf("unit %s/%s/%s iz=%d  (N=%d L=%.0f Nreal=%d n_R=%d, %s)\n",
            set, ic, combo, iz, N_GRID, S.L, S.nreal, N_R, USE_GPU ? "gpu" : "cpu"); flush(stdout)
    t = @elapsed r = isfrmf_combo(combo) ? run_frmf(method, barrier, S, gen) :
                                           run_cat(barrier, S, gen, S.z[iz])
    nmat = isfrmf_combo(combo) ? r.n : reshape(r.n, :, 1)
    zvec = isfrmf_combo(combo) ? S.z : [S.z[iz]]
    @printf("  done in %.0f s\n", t); flush(stdout)
    tmp = out * ".tmp"
    h5open(tmp, "w") do f
        f["M"] = r.M; f["n"] = nmat; f["z"] = zvec
        at = HDF5.attributes(f)
        at["set"]=set; at["ic"]=ic; at["method"]=method; at["barrier"]=barrier
        at["combo"]=combo; at["iz"]=iz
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
            f["z"] = S.z; f["method_tags"] = COMBOS; f["ic_tags"] = S.ics
            f["method_names"] = vcat(FRMF_METHODS, CAT_METHODS); f["barrier_names"] = BARRIERS
            Mref = Float64[]
            for ic in S.ics, combo in COMBOS
                nz = length(S.z); acc = fill(NaN, 0, 0)
                for iz in (isfrmf_combo(combo) ? [0] : collect(1:nz))
                    p = joinpath(PARTDIR, unitname(sn, ic, combo, iz)); isfile(p) || continue
                    h5open(p, "r") do g
                        M = read(g["M"]); n = read(g["n"])
                        isempty(Mref) && (Mref = M)
                        isempty(acc) && (acc = fill(NaN, length(M), nz))
                        if isfrmf_combo(combo); acc[:, :] = n else acc[:, iz] = n[:, 1] end
                    end
                end
                isempty(acc) && continue
                grp = haskey(f, ic) ? f[ic] : create_group(f, ic)
                grp["n_$combo"] = acc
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
    p = split(ARGS[2], ":"); length(p) == 4 || error("unit spec <set>:<ic>:<combo>:<iz>")
    run_unit(String(p[1]), String(p[2]), String(p[3]), parse(Int, p[4]))
elseif ARGS[1] == "--collect"
    do_collect()
else
    error("unknown mode $(ARGS[1])")
end
