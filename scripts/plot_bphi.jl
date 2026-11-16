# scripts/plot_bphi.jl
# Figures from results/comparison/bphi/bphi.h5 (written by scripts/analyze_bphi.jl).
#
#   bphi_methods.pdf      b_phi(M) for every method; rows = PNG variant, cols = redshift
#   bphi_residual.pdf     b_phi - (nu^2-1), i.e. departure from the consistency relation
#   bphi_convergence.pdf  step-size check: b_phi vs dln sigma_8, gaussian x PR4(0.95)
#
# Usage: julia --project=. scripts/plot_bphi.jl

using Printf, Statistics, HDF5, PythonPlot
const plt = PythonPlot.pyplot

const DIR = get(ENV, "FRMF_BP_OUT",
                joinpath(@__DIR__, "..", "results", "comparison", "bphi"))
const F   = joinpath(DIR, "bphi.h5")
const FRMF_M  = ["A", "B", "D", "DD", "E", "E2", "E2mod"]
const CAT_M   = ["P1", "PR1", "PR2", "PR3", "PR4", "PR4f095"]
const METHODS = vcat(FRMF_M, CAT_M)
const LABEL = Dict("A"=>"A (exceedance)", "B"=>"B (shoreline)", "D"=>"D (ST barrier)",
                   "DD"=>"D+D (diffusing)", "E"=>"E (Sandvik)", "E2"=>"E2 (ODE table)",
                   "E2mod"=>"E2 (0.84)", "P1"=>"P1", "PR1"=>"PR1", "PR2"=>"PR2",
                   "PR3"=>"PR3", "PR4"=>"PR4", "PR4f095"=>"PR4 (\$f_c\$=0.95)")
const COL = Dict("A"=>"#7f7f7f", "B"=>"#1f77b4", "D"=>"#2a7f3f", "DD"=>"#8c564b",
                 "E"=>"#e08214", "E2"=>"#c2381f", "E2mod"=>"#d98cb3",
                 "P1"=>"#7f7f7f", "PR1"=>"#1f77b4", "PR2"=>"#2a7f3f",
                 "PR3"=>"#e08214", "PR4"=>"#c2381f", "PR4f095"=>"#7b2d8e")
# The methods whose barrier carries an explicit sigma_8 dependence, so 1711.06745 Eq. (3.10)
# predicts they break the consistency relation. Drawn dashed, so the figure states the
# prediction instead of leaving it to the caption.
const VIOLATORS = ["D", "DD", "PR2"]
const ICS   = ["gaussian", "p1e4", "m1e4"]
const TITLE = Dict("gaussian"=>"Gaussian",
                   "p1e4"=>"\$f_{\\rm NL}\$ tanh \$+10^4\$",
                   "m1e4"=>"\$f_{\\rm NL}\$ tanh \$-10^4\$")
style(m) = m in VIOLATORS ? "--" : "-"

isfile(F) || error("missing $F -- run scripts/analyze_bphi.jl first")
h  = h5open(F, "r")
M  = read(h["M"]); ZS = read(h["z"])
const DLN = HDF5.attributes(h)["dln_sigma8"][]
get_b(ic, m, iz) = haskey(h, "$(ic)/$(m)/z$(iz)") ? read(h["$(ic)/$(m)/z$(iz)"]) : nothing
ref(iz) = read(h["nu2m1/z$(iz)"])

# Load simulation data
const SIMDIR = joinpath(DIR, "sim")
const SIM_VARIANTS = ["m1e4", "p1e4"]
const SIM_DLN = 0.05  # delta ln sigma_8 for simulation ladder

function load_sim_data(variant::String)
    # Load the two sigma_8 variants for this PNG model
    fm = joinpath(SIMDIR, "sim_baldi_tab_fnl_tanh_$(variant)_s8M050.h5")
    fp = joinpath(SIMDIR, "sim_baldi_tab_fnl_tanh_$(variant)_s8P050.h5")
    (isfile(fm) && isfile(fp)) || return nothing
    
    # Read low and high sigma_8 data
    M_m, z_m, n_m, counts_m, seeds_m = h5open(fm, "r") do h
        read(h["M"]), read(h["z"]), read(h["n_sim"]), read(h["counts_sim"]), read(h["seeds"])
    end
    M_p, z_p, n_p, counts_p, seeds_p = h5open(fp, "r") do h
        read(h["M"]), read(h["z"]), read(h["n_sim"]), read(h["counts_sim"]), read(h["seeds"])
    end
    
    # Match seeds between the two files
    common_seeds = intersect(seeds_m, seeds_p)
    isempty(common_seeds) && return nothing
    
    im = [findfirst(==(s), seeds_m) for s in common_seeds]
    ip = [findfirst(==(s), seeds_p) for s in common_seeds]
    
    nz, nM = length(z_m), length(M_m)
    b_sim = fill(NaN, nz, nM)
    bstd_sim = fill(NaN, nz, nM)
    
    MINC = 50  # minimum halo count per bin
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
    if d !== nothing
        SIM_DATA[v] = d
    end
end
println("Loaded simulation data for variants: ", join(keys(SIM_DATA), ", "))
# Symmetric y-limits from the plotted data only, so one noisy bin cannot flatten the figure.
function ylim_from(vals)
    v = filter(isfinite, vals); isempty(v) && return nothing
    lo, hi = quantile(v, 0.01), quantile(v, 0.99); pad = 0.12 * max(hi - lo, 1e-3)
    (lo - pad, hi + pad)
end

function panelgrid(fname, valfn, ylab, title_extra; zeroline=false, withref=true)
    fig = plt.figure(figsize=(19.0, 11.0))
    for (ir, ic) in enumerate(ICS), iz in 1:length(ZS)
        ax = fig.add_subplot(3, 4, (ir - 1) * 4 + iz)
        curves = [(m, valfn(b, iz)) for m in METHODS
                  for b in (get_b(ic, m, iz),) if b !== nothing && any(isfinite, valfn(b, iz))]
        # Only the bins some method actually populates. Beyond them nu^2-1 keeps climbing with
        # no data to compare against, and letting it set the scale flattens every measurement.
        shown = [i for i in eachindex(M) if any(c -> isfinite(c[2][i]), curves)]
        zeroline && ax.axhline(0.0, color="k", lw=0.9, alpha=0.6)
        pool = Float64[]
        if withref && !isempty(shown)
            r = ref(iz)[shown]
            ax.plot(M[shown], r, "k--", lw=1.6, label="\$\\nu^2-1\$ (PS)")
            append!(pool, r)
        end
        for (m, v) in curves
            append!(pool, v)
            ax.plot(M, v, style(m), color=COL[m], lw=1.7, marker="o", ms=3, label=LABEL[m])
        end
        # Add simulation data if available for this IC
        if haskey(SIM_DATA, ic)
            sim = SIM_DATA[ic]
            # Match to the nearest simulated snapshot (FRMF z-grid and the simulation
            # snapshot redshifts agree to ~0.004, e.g. z=5: 4.99898 vs 4.9956)
            sim_iz = argmin(abs.(ZS[iz] .- sim.z))
            if abs(sim.z[sim_iz] - ZS[iz]) < 0.02
                # Find bins with valid simulation data
                valid = [i for i in eachindex(sim.M) if isfinite(sim.b[sim_iz, i])]
                if !isempty(valid)
                    b_vals = sim.b[sim_iz, valid]
                    b_errs = sim.bstd[sim_iz, valid]
                    # Replace NaN errors with 0 for plotting
                    b_errs = [isfinite(e) ? e : 0.0 for e in b_errs]
                    
                    # For residual plot, subtract reference
                    if !withref
                        b_vals = b_vals .- ref(iz)[valid]
                    end
                    
                    append!(pool, b_vals)
                    ax.errorbar(sim.M[valid], b_vals, yerr=b_errs, fmt="s", 
                               color="black", markersize=6, markerfacecolor="white",
                               markeredgewidth=1.5, capsize=3, lw=1.2, 
                               label="Simulation ($(length(valid)) bins)", zorder=10)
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
                 "\$\\delta\\ln\\sigma_8=$(DLN)\$$(title_extra)" *
                 "   (dashed method curves: barrier has explicit \$\\sigma_8\$ dependence)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = joinpath(DIR, fname)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(replace(out, ".pdf" => ".png"), bbox_inches="tight", dpi=110)
    plt.close(fig); println("wrote ", out)
end

panelgrid("bphi_methods.pdf", (b, iz) -> b, "\$b_\\phi\$", "")
panelgrid("bphi_residual.pdf", (b, iz) -> b .- ref(iz), "\$b_\\phi-(\\nu^2-1)\$",
          "  --  residual against the consistency relation"; zeroline=true, withref=false)

# ---------------------------------------------------------------- step-size convergence
if haskey(h, "conv")
    tag(d) = replace(@sprintf("%+.2f", d), "." => "p", "+" => "P", "-" => "M")
    steps = [d for d in [0.02, 0.05, 0.10, 0.20] if haskey(h, "conv/$(tag(d))/z1")]
    if !isempty(steps)
        fig = plt.figure(figsize=(18.0, 4.4))
        for iz in 1:length(ZS)
            ax = fig.add_subplot(1, length(ZS), iz)
            xs = Float64[]; md = Float64[]; lo = Float64[]; hi = Float64[]
            for d in steps
                k = "conv/$(tag(d))/z$(iz)"; haskey(h, k) || continue
                v = filter(isfinite, read(h[k])); isempty(v) && continue
                push!(xs, d); push!(md, median(v))
                push!(lo, quantile(v, 0.16)); push!(hi, quantile(v, 0.84))
            end
            isempty(xs) && continue
            ax.fill_between(xs, lo, hi, color="#7b2d8e", alpha=0.18,
                            label="16-84% across mass bins")
            ax.plot(xs, md, "-o", color="#7b2d8e", lw=1.8, label="median \$b_\\phi\$")
            b0 = get_b("gaussian", "PR4f095", iz)
            if b0 !== nothing && any(isfinite, b0)
                ax.axhline(median(filter(isfinite, b0)), color="k", ls=":", lw=1.2,
                           label="adopted \$\\delta=$(DLN)\$")
            end
            ax.set_xscale("log"); ax.set_xlabel("\$\\delta\\ln\\sigma_8\$", fontsize=11)
            ax.set_title(@sprintf("z = %.2f", ZS[iz]), fontsize=12); ax.grid(alpha=0.25)
            if iz == 1; ax.set_ylabel("\$b_\\phi\$", fontsize=11); ax.legend(fontsize=8); end
        end
        fig.suptitle("Step-size convergence of the symmetric difference: " *
                     "Gaussian \$\\times\$ PR4(\$f_c=0.95\$)", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        out = joinpath(DIR, "bphi_convergence.pdf")
        fig.savefig(out, bbox_inches="tight"); plt.close(fig); println("wrote ", out)
    end
end
close(h)
