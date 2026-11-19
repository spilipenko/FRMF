# scripts/bphi_sim.jl
# b_phi = dln n/dln sigma_8 measured from the N-body ladder, next to the FRMF prediction.
#
# The simulated ladder is a +-delta pair of runs per (variant, seed) sharing white noise, so the
# derivative is taken box-by-box and only then averaged: cosmic variance cancels inside a pair
# but not between pairs, and averaging n first would throw that cancellation away.
#
# The grid matches scripts/total_comparison.jl: methods exceedance / shoreline / pp crossed with
# barriers constant / st / diffusing / deformation / esptau / odetable.
#
# Usage: julia --project=. scripts/bphi_sim.jl [variant ...]      (default: m1e4 p1e4)

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

const DIR   = joinpath(@__DIR__, "..", "results", "comparison", "bphi")
const SIM   = joinpath(DIR, "sim")
const DLN   = 0.05
const MINC  = parse(Int, get(ENV, "FRMF_BP_SIMMINC", "50"))   # halos per bin, per side
const VARIANTS = isempty(ARGS) ? ["m1e4", "p1e4"] : ARGS
const BARRIERS     = ["constant", "st", "diffusing", "deformation", "esptau", "odetable"]
const METHOD_NAMES = ["exceedance", "shoreline", "pp"]
const COMBOS = [m * "_" * b for m in METHOD_NAMES for b in BARRIERS]
# The handful of reference combos shown column-by-column in the per-bin table.
const HEADLINE = ["exceedance_constant", "shoreline_constant", "shoreline_odetable", "pp_odetable"]

simfile(v, s) = joinpath(SIM, "sim_baldi_tab_fnl_tanh_$(v)_$(s).h5")

"""b_phi per (z, mass bin) from the simulated ladder, plus the per-bin box count."""
function sim_bphi(v)
    fm, fp = simfile(v, "s8M050"), simfile(v, "s8P050")
    (isfile(fm) && isfile(fp)) || return nothing
    M, z, nm, cm, sm = h5open(fm,"r") do h
        read(h["M"]), read(h["z"]), read(h["n_sim"]), read(h["counts_sim"]), read(h["seeds"])
    end
    np, cp, sp = h5open(fp,"r") do h
        read(h["n_sim"]), read(h["counts_sim"]), read(h["seeds"])
    end
    # Pair boxes by seed; an unpaired seed carries no derivative and is dropped.
    common = intersect(sm, sp)
    isempty(common) && return nothing
    im = [findfirst(==(s), sm) for s in common]
    ip = [findfirst(==(s), sp) for s in common]
    nz, nM = size(nm, 2), size(nm, 3)
    b    = fill(NaN, nz, nM)
    bstd = fill(NaN, nz, nM)
    npair = zeros(Int, nz, nM)
    for iz in 1:nz, iM in 1:nM
        vals = Float64[]
        for (a, c) in zip(im, ip)
            (cm[a,iz,iM] >= MINC && cp[c,iz,iM] >= MINC) || continue
            (nm[a,iz,iM] > 0 && np[c,iz,iM] > 0) || continue
            push!(vals, (log(np[c,iz,iM]) - log(nm[a,iz,iM])) / (2DLN))
        end
        npair[iz,iM] = length(vals)
        isempty(vals) && continue
        b[iz,iM] = mean(vals)
        length(vals) > 1 && (bstd[iz,iM] = std(vals)/sqrt(length(vals)))
    end
    (M=M, z=z, b=b, bstd=bstd, npair=npair, seeds=collect(common))
end

# FRMF prediction on the same grid.
frmf = isfile(joinpath(DIR,"bphi.h5")) ? h5open(joinpath(DIR,"bphi.h5"),"r") : nothing
const COSMO  = with_pk_table(planck2015(),
                   load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
const A_NORM = normalize_amplitude(COSMO)
nu2m1(M, z) = (dc = delta_c(z, COSMO);
               [(dc / sigma_R(R_from_mass(Mi, COSMO), A_NORM, COSMO))^2 - 1 for Mi in M])

out = joinpath(DIR, "bphi_sim_summary.txt")
open(out, "w") do io
    @printf(io, "b_phi = dln n/dln sigma_8 from the N-body ladder (delta ln sigma_8 = %.2f)\n", DLN)
    @printf(io, "Per-box derivative inside each +-pair, then averaged; bins with < %d halos on\n", MINC)
    println(io, "either side are dropped. nu^2-1 is the Press-Schechter reference at the GAUSSIAN")
    println(io, "cosmology -- an anchor on these non-Gaussian variants, not a prediction.")
    println(io, "Grid: 3 methods (exceedance / shoreline / pp) x 6 barriers (constant / st / diffusing /")
    println(io, "      deformation / esptau / odetable).\n")
    for v in VARIANTS
        r = sim_bphi(v)
        if r === nothing; @printf(io, "=== %s: no complete +/- pair yet ===\n\n", v); continue; end
        @printf(io, "=== %s  (%d paired box(es): seeds %s) ===\n",
                v, length(r.seeds), join(r.seeds, ","))
        for iz in 1:length(r.z)
            any(isfinite, r.b[iz,:]) || continue
            @printf(io, "\n  z = %.3f\n", r.z[iz])
            @printf(io, "  %-12s %10s %8s %10s", "M [h-1 Msun]", "b_phi(sim)", "+-", "nu^2-1")
            for m in HEADLINE; @printf(io, " %9s", m); end
            println(io)
            ref = nu2m1(r.M, r.z[iz])
            for iM in eachindex(r.M)
                isfinite(r.b[iz,iM]) || continue
                @printf(io, "  %-12.3e %10.2f %8s %10.2f", r.M[iM], r.b[iz,iM],
                        isfinite(r.bstd[iz,iM]) ? @sprintf("%.2f", r.bstd[iz,iM]) : "-", ref[iM])
                for m in HEADLINE
                    k = "$(v)/$(m)/z$(iz)"
                    if frmf !== nothing && haskey(frmf, k)
                        fv = read(frmf[k])
                        @printf(io, " %9s", isfinite(fv[iM]) ? @sprintf("%.2f", fv[iM]) : "-")
                    else; @printf(io, " %9s", "."); end
                end
                println(io)
            end
        end
        println(io)
        # One headline number per redshift: the median over bins both sim and FRMF populate.
        @printf(io, "  --- median over bins measured in BOTH sim and method ---\n")
        @printf(io, "  %-22s", "combo")
        for z in r.z; @printf(io, " %8s", @sprintf("z=%.2f", z)); end
        @printf(io, " %8s %8s\n", "SIM", "nu^2-1")
        for iz in 1:length(r.z)
            any(isfinite, r.b[iz,:]) || continue
            @printf(io, "  %-22.3f", r.z[iz])
            for combo in COMBOS
                k = "$(v)/$(combo)/z$(iz)"
                if frmf !== nothing && haskey(frmf, k)
                    fv = read(frmf[k])
                    ok = [i for i in eachindex(r.M) if isfinite(r.b[iz,i]) && isfinite(fv[i])]
                    @printf(io, " %8s", isempty(ok) ? "-" : @sprintf("%.2f", median(fv[ok])))
                else; @printf(io, " %8s", "."); end
            end
            okall = [i for i in eachindex(r.M) if isfinite(r.b[iz,i])]
            @printf(io, " %8.2f %8.2f\n", median(r.b[iz,okall]),
                    median(nu2m1(r.M, r.z[iz])[okall]))
        end
        println(io)
    end
    # Overall score: mean |ln(method/sim)| over every (variant, z) cell with z >= 1, each cell
    # being the median over the bins both measured. z=0 is excluded -- b_phi passes through zero
    # there, so a ratio is meaningless however good the agreement is.
    println(io, "\n\n=== overall agreement: mean |ln(combo/sim)| over (variant, z>=1) cells ===")
    println(io, "Lower is better. z=0 excluded: b_phi crosses zero there, so ratios are unstable.")
    score = Dict{String,Vector{Float64}}()
    for v in VARIANTS
        r = sim_bphi(v); r === nothing && continue
        for iz in 1:length(r.z)
            r.z[iz] >= 1.0 || continue
            any(isfinite, r.b[iz,:]) || continue
            for combo in COMBOS
                k = "$(v)/$(combo)/z$(iz)"
                (frmf !== nothing && haskey(frmf, k)) || continue
                fv = read(frmf[k])
                ok = [i for i in eachindex(r.M) if isfinite(r.b[iz,i]) && isfinite(fv[i])]
                isempty(ok) && continue
                sv, mv = median(r.b[iz,ok]), median(fv[ok])
                (sv > 0 && mv > 0) || continue
                push!(get!(score, combo, Float64[]), abs(log(mv/sv)))
            end
        end
    end
    @printf(io, "\n  %-22s %8s %8s   %s\n", "combo", "score", "cells", "ratios per cell")
    for (combo, v) in sort(collect(score), by = x -> mean(x[2]))
        @printf(io, "  %-22s %8.3f %8d   %s\n", combo, mean(v), length(v),
                join([@sprintf("%.2f", exp(x)) for x in v], " "))
    end
    println(io, "\n  (ratios printed as exp|ln|, i.e. always >= 1: the factor by which the")
    println(io, "   combo and the simulation differ, in whichever direction)")
end
frmf === nothing || close(frmf)
print(read(out, String))
println("\nwrote ", out)
