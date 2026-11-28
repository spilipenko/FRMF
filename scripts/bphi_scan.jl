# scripts/bphi_scan.jl
# Measure b_phi = dln n / dln sigma_8 for every method x barrier (3 x 6), on the Baldi variants.
#
# Definition: Desjacques, Jeong & Schmidt 1711.06745 Eq. (1.3),
#     b_phi = 2 dln n_h / dln A_s = dln n_h / dln sigma_8
# and Eq. (1.5) relates it to the Lagrangian bias, b_phi = b_1^L * delta_c.
#
# The grid matches scripts/total_comparison.jl: methods exceedance / shoreline / pp crossed with
# barriers constant / st / diffusing / deformation / esptau / odetable. See the Barrier
# docstrings (and analyze_bphi.jl) for which barriers carry explicit sigma_8 dependence.
#
# IMPORTANT for the non-Gaussian variants: sigma_8 is changed by rebuilding the field through
# generate_fk_field at the new amplitude, NOT by rescaling an existing field. The physical
# d/dln A_s holds f_NL fixed, so phi -> (1+e) phi and the f_NL phi^2 term scales as (1+e)^2.
# A uniform rescale of delta would scale both together and change S_3 by 1/(1+e) instead.
#
# Nreal=4 rather than 8: the +d and -d runs share white noise, so cosmic variance cancels in the
# ratio and the derivative is already precise per realization. This is a derivative, not an
# absolute mass function.
#
# Usage:
#   julia --project=. scripts/bphi_scan.jl --status
#   julia --project=. scripts/bphi_scan.jl --unit <variant>:<dln>:<combo>:<iz>
#   bash scripts/run_bphi_scan.sh

using Printf, Statistics, HDF5
const USE_GPU = get(ENV, "FRMF_TC_GPU", "1") == "1"
if USE_GPU
    using AMDGPU
end
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF
to_dev = USE_GPU ? AMDGPU.ROCArray : identity

const OUT     = joinpath(@__DIR__, "..", "results", "comparison", "bphi")
const PARTDIR = joinpath(OUT, "parts")
const N_GRID  = parse(Int, get(ENV, "FRMF_BP_N", "512"))
const L_BOX   = 100.0
const N_R     = 30
const NREAL   = parse(Int, get(ENV, "FRMF_BP_NREAL", "4"))
const ZS      = [4.99898, 2.99992, 1.49935, 0.0]
const ICS     = ["gaussian", "p1e4", "m1e4"]

const BARRIERS     = ["constant", "st", "diffusing", "deformation", "esptau", "odetable"]
const FRMF_METHODS = ["exceedance", "shoreline"]
const CAT_METHODS  = ["pp"]
const COMBOS = [m * "_" * b for m in vcat(FRMF_METHODS, CAT_METHODS) for b in BARRIERS]
isfrmf_combo(c) = any(m -> startswith(c, m * "_"), FRMF_METHODS)

# main ladder: +-0.05 for every variant and combo.
const DMAIN = [-0.05, 0.05]

const TABLE = load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat"))
function cosmo_for(dln)
    c0 = planck2015()
    cs = CosmologyParams(c0.Omega_m, c0.Omega_b, c0.h, c0.n_s, c0.sigma8*exp(dln), c0.Delta_c)
    with_pk_table(cs, TABLE)
end
function generator_for(ic, cosmo, A)
    ic == "gaussian" && return (N,L,Aa,c; seed=42, anti=false) -> generate_field(N,L,Aa,c; seed=seed)
    F = ic == "p1e4" ? make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05, n_ng=2) :
                       make_fnl_tanh(-1e4, -10.0, cosmo; k0_Mpc=0.05, n_ng=2)
    return (N,L,Aa,c; seed=42, anti=false) -> generate_fk_field(N,L,Aa,c,F; seed=seed, zero_pad=false)
end

# Sheth-Mo-Tormen height calibration sqrt(a)=sqrt(0.707)=0.8408, applied to the three ellipsoidal
# barriers (deformation/esptau/odetable) in the field-counting methods (exceedance/shoreline),
# matching total_comparison.jl. peak-patch counts peaks and keeps factor=1.0.
const ELL_FACTOR = 0.84

# Extra fc-tagged combos (the fc-scan best fits) with a custom barrier factor. The tag encodes
# the factor ("f095" = 0.95, "f060" = 0.60). isfrmf_combo decides the method path from the method
# prefix (pp = catalogue, shoreline = field-counting), exactly as for the standard combos.
const EXTRA_COMBOS = Dict(
    "pp_odetable_f095"        => ("pp",        "odetable", 0.95),
    "shoreline_odetable_f060" => ("shoreline", "odetable", 0.60),
)

function barrier_for(name::String, factor::Float64)
    name == "constant"    && return ConstantBarrier()
    name == "st"          && return STBarrier()
    name == "diffusing"   && return DiffusingBarrier()
    name == "deformation" && return DeformationBarrier(factor)
    name == "esptau"      && return ESPTauBarrier(0.5, factor)
    name == "odetable"    && return ODETableBarrier(factor)
    error("unknown barrier $name")
end

dtag(d) = replace(@sprintf("%+.2f", d), "." => "p", "+" => "P", "-" => "M")
unitname(ic, d, combo, iz) = "$(ic)_$(dtag(d))_$(combo)_z$(iz).h5"
function allunits()
    u = Tuple{String,Float64,String,Int}[]
    for ic in ICS, d in DMAIN, combo in COMBOS
        if isfrmf_combo(combo); push!(u, (ic, d, combo, 0))
        else; for iz in 1:length(ZS); push!(u, (ic, d, combo, iz)); end; end
    end
    for ic in ICS, d in DMAIN, combo in keys(EXTRA_COMBOS)
        if isfrmf_combo(combo); push!(u, (ic, d, combo, 0))
        else; for iz in 1:length(ZS); push!(u, (ic, d, combo, iz)); end; end
    end
    u
end
isdone(u) = isfile(joinpath(PARTDIR, unitname(u...)))

function run_unit(ic, d, combo, iz)
    mkpath(PARTDIR)
    out = joinpath(PARTDIR, unitname(ic, d, combo, iz))
    isfile(out) && (println("already done: ", basename(out)); return)
    cosmo = cosmo_for(d); A = normalize_amplitude(cosmo)
    gen = generator_for(ic, cosmo, A)
    method, barrier, factor = if haskey(EXTRA_COMBOS, combo)
        EXTRA_COMBOS[combo]
    else
        m, b = String.(split(combo, "_", limit=2))
        (m, b, isfrmf_combo(combo) ? ELL_FACTOR : 1.0)
    end
    b = barrier_for(barrier, factor)
    kw = (n_R=N_R, Nreal=NREAL, seed=1, generator=gen, fftw_threads=8, to_device=to_dev)
    @printf("unit %s dln=%+.2f (sigma8=%.5f) %s iz=%d\n", ic, d, cosmo.sigma8, combo, iz); flush(stdout)
    t = @elapsed r = if method == "exceedance"
        compute_exceedance(N_GRID, L_BOX, ZS, cosmo; barrier=b, kw...)
    elseif method == "shoreline"
        compute_shoreline(N_GRID, L_BOX, ZS, cosmo; barrier=b, kw...)
    else
        compute_pp(N_GRID, L_BOX, ZS[iz], cosmo; barrier=b, radius_mode=:rmax,
                   interpolate=true, kw...)
    end
    nmat = isfrmf_combo(combo) ? r.n : reshape(r.n, :, 1)
    zvec = isfrmf_combo(combo) ? ZS : [ZS[iz]]
    @printf("  done in %.0f s\n", t); flush(stdout)
    tmp = out * ".tmp"
    h5open(tmp, "w") do f
        f["M"] = r.M; f["n"] = nmat; f["z"] = zvec
        at = HDF5.attributes(f)
        at["ic"]=ic; at["dln_sigma8"]=d; at["sigma8"]=cosmo.sigma8
        at["method"]=method; at["barrier"]=barrier; at["combo"]=combo; at["iz"]=iz
        at["N"]=N_GRID; at["L"]=L_BOX; at["Nreal"]=NREAL; at["n_R"]=N_R; at["seconds"]=t
    end
    mv(tmp, out; force=true)
    println("wrote ", basename(out)); println("UNIT_DONE")
end

if isempty(ARGS) || ARGS[1] == "--status"
    us = allunits(); d = count(isdone, us)
    @printf("units: %d done / %d total\n", d, length(us))
    for u in us; isdone(u) || @printf("  todo %s:%.2f:%s:%d\n", u[1], u[2], u[3], u[4]); end
    d == length(us) && println("ALL_UNITS_DONE")
elseif ARGS[1] == "--unit"
    p = split(ARGS[2], ":"); length(p) == 4 || error("unit spec <ic>:<dln>:<combo>:<iz>")
    run_unit(String(p[1]), parse(Float64, p[2]), String(p[3]), parse(Int, p[4]))
else
    error("unknown mode $(ARGS[1])")
end
