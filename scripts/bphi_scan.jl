# scripts/bphi_scan.jl
# Measure b_phi = dln n / dln sigma_8 for every FRMF method, on the Baldi variants.
#
# Definition: Desjacques, Jeong & Schmidt 1711.06745 Eq. (1.3),
#     b_phi = 2 dln n_h / dln A_s = dln n_h / dln sigma_8
# and Eq. (1.5) relates it to the Lagrangian bias, b_phi = b_1^L * delta_c.
#
# Why this discriminates our barriers. That paper's central claim (their Sec. 3.1, Eq. 3.10) is
# that the consistency relation holds if and only if the collapse barrier carries no EXPLICIT
# sigma_8 dependence. Sorting our methods on that criterion:
#   should satisfy : B, P1, PR1 (constant barrier); E, PR3 (Sandvik); E2, PR4, PR4(0.95)
#                    (ODE table) -- these depend on the density and tidal shear only
#   should violate : D (B_ST depends on sigma_R), D+D (scatter ~ sqrt(D_B) sigma_R),
#                    PR2 (ESP-tau: B = delta_c + beta~ sigma_0 tau)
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
#   julia --project=. scripts/bphi_scan.jl --unit <variant>:<dln>:<method>:<iz>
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

const FRMF_M = ["A", "B", "D", "DD", "E", "E2", "E2mod"]
const CAT_M  = ["P1", "PR1", "PR2", "PR3", "PR4", "PR4f095"]
isfrmf(m) = m in FRMF_M

# main ladder: +-0.05 for every variant and method.
const DMAIN = [-0.05, 0.05]
# convergence sub-study: the headline method on the Gaussian variant only, several steps, so the
# step choice is validated against data rather than assumed.
const DCONV = [-0.20, -0.10, -0.02, 0.02, 0.10, 0.20]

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

dtag(d) = replace(@sprintf("%+.2f", d), "." => "p", "+" => "P", "-" => "M")
unitname(ic, d, m, iz) = "$(ic)_$(dtag(d))_$(m)_z$(iz).h5"
function allunits()
    u = Tuple{String,Float64,String,Int}[]
    for ic in ICS, d in DMAIN, m in vcat(FRMF_M, CAT_M)
        if isfrmf(m); push!(u, (ic, d, m, 0))
        else; for iz in 1:length(ZS); push!(u, (ic, d, m, iz)); end; end
    end
    for d in DCONV, iz in 1:length(ZS)      # convergence: gaussian x PR4f095 only
        push!(u, ("gaussian", d, "PR4f095", iz))
    end
    u
end
isdone(u) = isfile(joinpath(PARTDIR, unitname(u...)))

function run_unit(ic, d, m, iz)
    mkpath(PARTDIR)
    out = joinpath(PARTDIR, unitname(ic, d, m, iz))
    isfile(out) && (println("already done: ", basename(out)); return)
    cosmo = cosmo_for(d); A = normalize_amplitude(cosmo)
    gen = generator_for(ic, cosmo, A)
    kw = (n_R=N_R, Nreal=NREAL, seed=1, generator=gen, fftw_threads=8, to_device=to_dev)
    @printf("unit %s dln=%+.2f (sigma8=%.5f) %s iz=%d\n", ic, d, cosmo.sigma8, m, iz); flush(stdout)
    t = @elapsed r = if m == "A"
        compute_frmf(N_GRID, L_BOX, ZS, cosmo; shoreline=false, kw...)
    elseif m == "B";     compute_frmf(N_GRID, L_BOX, ZS, cosmo; barrier=ConstantBarrier(), kw...)
    elseif m == "D";     compute_frmf(N_GRID, L_BOX, ZS, cosmo; barrier=STBarrier(), kw...)
    elseif m == "DD";    compute_frmf(N_GRID, L_BOX, ZS, cosmo; barrier=DiffusingBarrier(), kw...)
    elseif m == "E";     compute_frmf(N_GRID, L_BOX, ZS, cosmo; barrier=DeformationBarrier(1.0), kw...)
    elseif m == "E2";    compute_frmf(N_GRID, L_BOX, ZS, cosmo; barrier=ODETableBarrier(1.0), kw...)
    elseif m == "E2mod"; compute_frmf(N_GRID, L_BOX, ZS, cosmo; barrier=ODETableBarrier(0.84), kw...)
    elseif m == "P1";    compute_pp(N_GRID, L_BOX, ZS[iz], cosmo; barrier=ConstantBarrier(), kw...)
    else
        b = m == "PR1" ? ConstantBarrier() : m == "PR2" ? ESPTauBarrier() :
            m == "PR3" ? DeformationBarrier(1.0) : m == "PR4" ? ODETableBarrier(1.0) :
                         ODETableBarrier(0.95)
        compute_pr(N_GRID, L_BOX, ZS[iz], cosmo; barrier=b, radius_mode=:rmax,
                   interpolate=true, kw...)
    end
    nmat = isfrmf(m) ? r.n : reshape(r.n, :, 1)
    zvec = isfrmf(m) ? ZS : [ZS[iz]]
    @printf("  done in %.0f s\n", t); flush(stdout)
    tmp = out * ".tmp"
    h5open(tmp, "w") do f
        f["M"] = r.M; f["n"] = nmat; f["z"] = zvec
        at = HDF5.attributes(f)
        at["ic"]=ic; at["dln_sigma8"]=d; at["sigma8"]=cosmo.sigma8; at["method"]=m; at["iz"]=iz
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
    p = split(ARGS[2], ":"); length(p) == 4 || error("spec <ic>:<dln>:<method>:<iz>")
    run_unit(String(p[1]), parse(Float64, p[2]), String(p[3]), parse(Int, p[4]))
else
    error("unknown mode $(ARGS[1])")
end
