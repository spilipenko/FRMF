# scripts/plot_bphi.jl
# Figures from results/comparison/bphi/bphi.h5 (written by scripts/analyze_bphi.jl).
#
#   bphi_methods.pdf      b_phi(M) for every combo; rows = PNG variant, cols = redshift
#   bphi_residual.pdf     b_phi - (nu^2-1), i.e. departure from the consistency relation
#
# Line colour = barrier (6), line style = method (solid exceedance, dashed shoreline,
# dotted pp). The barriers with an explicit sigma_8 dependence (st, diffusing) -- which
# 1711.06745 Eq. (3.10) predicts break the relation -- are named in the suptitle.
#
# Usage: julia --project=. scripts/plot_bphi.jl

using Printf, Statistics, HDF5, PythonPlot
const plt = PythonPlot.pyplot

const DIR = get(ENV, "FRMF_BP_OUT",
                joinpath(@__DIR__, "..", "results", "comparison", "bphi"))
const F   = joinpath(DIR, "bphi.h5")
const METHOD_NAMES = ["exceedance", "shoreline", "pp"]
const BARRIERS     = ["constant", "st", "diffusing", "deformation", "esptau", "odetable"]
const COMBOS = [m * "_" * b for m in METHOD_NAMES for b in BARRIERS]
const BARRIER_LABEL = Dict("constant"=>"constant", "st"=>"ST", "diffusing"=>"diffusing",
                           "deformation"=>"deformation", "esptau"=>"ESPτ", "odetable"=>"ODE table")
const BARRIER_COL = Dict("constant"=>"#1f77b4", "st"=>"#2a7f3f", "diffusing"=>"#8c564b",
                         "deformation"=>"#e08214", "esptau"=>"#9467bd", "odetable"=>"#c2381f")
const METHOD_STYLE = Dict("exceedance"=>"-", "shoreline"=>"--", "pp"=>":")
const VIOLATORS = ["st", "diffusing"]
const ICS   = ["gaussian", "p1e4", "m1e4"]
const TITLE = Dict("gaussian"=>"Gaussian",
                   "p1e4"=>"\$f_{\\rm NL}\$ tanh \$+10^4\$",
                   "m1e4"=>"\$f_{\\rm NL}\$ tanh \$-10^4\$")

isfile(F) || error("missing $F -- run scripts/analyze_bphi.jl first")
h  = h5open(F, "r")
M  = read(h["M"]); ZS = read(h["z"])
const DLN = HDF5.attributes(h)["dln_sigma8"][]
get_b(ic, combo, iz) = haskey(h, "$(ic)/$(combo)/z$(iz)") ? read(h["$(ic)/$(combo)/z$(iz)"]) : nothing
ref(iz) = read(h["nu2m1/z$(iz)"])

# Load simulation data
const SIMDIR = joinpath(DIR, "sim")
const SIM_VARIANTS = ["m1e4", "p1e4"]
const SIM_DLN = 0.05

function load_sim_data(variant::String)
    fm = joinpath(SIMDIR, "sim_baldi_tab_fnl_tanh_$(variant)_s8M050.h5")
    fp = joinpath(SIMDIR, "sim_baldi_tab_fnl_tanh_$(variant)_s8P050.h5")
    (isfile(fm) && isfile(fp)) || return nothing
    M_m, z_m, n_m, counts_m, seeds_m = h5open(fm, "r") do h
        read(h["M"]), read(h["z"]), read(h["n_sim"]), read(h["counts_sim"]), read(h["seeds"])
    end
    M_p, z_p, n_p, counts_p, seeds_p = h5open(fp, "r") do h
        read(h["M"]), read(h["z"]), read(h["n_sim"]), read(h["counts_sim"]), read(h["seeds"])
    end
    common_seeds = intersect(seeds_m, seeds_p)
    isempty(common_seeds) && return nothing
    im = [findfirst(==(s), seeds_m) for s in common_seeds]
    ip = [findfirst(==(s), seeds_p) for s in common_seeds]
    nz, nM = length(z_m), length(M_m)
    b_sim = fill(NaN, nz, nM); bstd_sim = fill(NaN, nz, nM)
    MINC = 50
    for iz in 1:nz, iM in 1:nM
        vals = Float64[]
        for (a, c) in zip(im, ip)
            (counts_m[a, iz, iM] >= MINC && counts_p[c, iz, iM] >= MINC) || continue
            (n_m[a, iz, iM] > 0 && n_p[c, iz, iM] > 0) || continue
            push!(vals, (log(n_p[c, iz, iM]) - log(n_m[a, iz, iM])) / (2 * SIM_DLN))
        end
        isempty(vals) && continue
        b_sim[iz, iM] = mean(vals)
        length(vals) > 1 && (bstd_sim[iz, iM] = std(vals) / sqrt(length(vals)))
    end
    return (M=M_m, z=z_m, b=b_sim, bstd=bstd_sim)
end

const SIM_DATA = Dict{String,Any}()
for v in SIM_VARIANTS
    d = load_sim_data(v)
    d !== nothing && (SIM_DATA[v] = d)
end
println("Loaded simulation data for variants: ", join(keys(SIM_DATA), ", "))

function ylim_from(vals)
    v = filter(isfinite, vals); isempty(v) && return nothing
    lo, hi = quantile(v, 0.01), quantile(v, 0.99); pad = 0.12 * max(hi - lo, 1e-3)
    (lo - pad, hi + pad)
end

function panelgrid(fname, valfn, ylab, title_extra; zeroline=false, withref=true)
    fig = plt.figure(figsize=(19.0, 11.0))
    for (ir, ic) in enumerate(ICS), iz in 1:length(ZS)
        ax = fig.add_subplot(3, 4, (ir - 1) * 4 + iz)
        curves = [(combo, valfn(b, iz)) for combo in COMBOS
                  for b in (get_b(ic, combo, iz),) if b !== nothing && any(isfinite, valfn(b, iz))]
        shown = [i for i in eachindex(M) if any(c -> isfinite(c[2][i]), curves)]
        zeroline && ax.axhline(0.0, color="k", lw=0.9, alpha=0.6)
        pool = Float64[]
        if withref && !isempty(shown)
            r = ref(iz)[shown]
            ax.plot(M[shown], r, "k--", lw=1.6, label="\$\\nu^2-1\$ (PS)")
            append!(pool, r)
        end
        for (combo, v) in curves
            append!(pool, v)
            method, barrier = String.(split(combo, "_", limit=2))
            # Label only the exceedance row (first occurrence of each barrier), so the legend
            # carries six barrier entries; the line style encodes the method.
            lbl = method == "exceedance" ? BARRIER_LABEL[barrier] : nothing
            ax.plot(M, v, METHOD_STYLE[method], color=BARRIER_COL[barrier], lw=1.5,
                    marker="o", ms=2.5, label=lbl)
        end
        if haskey(SIM_DATA, ic)
            sim = SIM_DATA[ic]
            sim_iz = argmin(abs.(ZS[iz] .- sim.z))
            if abs(sim.z[sim_iz] - ZS[iz]) < 0.02
                valid = [i for i in eachindex(sim.M) if isfinite(sim.b[sim_iz, i])]
                if !isempty(valid)
                    b_vals = sim.b[sim_iz, valid]
                    b_errs = [isfinite(e) ? e : 0.0 for e in sim.bstd[sim_iz, valid]]
                    if !withref
                        b_vals = b_vals .- ref(iz)[valid]
                    end
                    append!(pool, b_vals)
                    ax.errorbar(sim.M[valid], b_vals, yerr=b_errs, fmt="s", color="black",
                               markersize=6, markerfacecolor="white", markeredgewidth=1.5,
                               capsize=3, lw=1.2, label="Simulation ($(length(valid)) bins)",
                               zorder=10)
                end
            end
        end
        yl = ylim_from(pool); yl === nothing || ax.set_ylim(yl...)
        isempty(shown) || ax.set_xlim(0.7 * M[minimum(shown)], 1.4 * M[maximum(shown)])
        ax.set_xscale("log")
        ir == 1 && ax.set_title(@sprintf("z = %.2f", ZS[iz]), fontsize=12)
        iz == 1 && ax.set_ylabel("$(TITLE[ic])\n$(ylab)", fontsize=11)
        ir == 3 && ax.set_xlabel("\$M\$  [\$h^{-1}M_\\odot\$]", fontsize=11)
        ax.grid(alpha=0.25)
        (ir == 1 && iz == length(ZS)) && ax.legend(fontsize=7, ncol=2, loc="best")
    end
    fig.suptitle("\$b_\\phi=\\mathrm{d}\\ln n/\\mathrm{d}\\ln\\sigma_8\$, symmetric difference at " *
                 "\$\\delta\\ln\\sigma_8=$(DLN)\$$(title_extra)\n" *
                 "line style: solid = exceedance, dashed = shoreline, dotted = pp;  " *
                 "explicit-\$\\sigma_8\$ barriers: " * join(VIOLATORS, ", "),
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = joinpath(DIR, fname)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(replace(out, ".pdf" => ".png"), bbox_inches="tight", dpi=110)
    plt.close(fig); println("wrote ", out)
end

panelgrid("bphi_methods.pdf", (b, iz) -> b, "\$b_\\phi\$", "")
panelgrid("bphi_residual.pdf", (b, iz) -> b .- ref(iz), "\$b_\\phi-(\\nu^2-1)\$",
          "  --  residual against the consistency relation"; zeroline=true, withref=false)

close(h)
println("BPHI_PLOT_DONE")
