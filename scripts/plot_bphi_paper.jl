# scripts/plot_bphi_paper.jl
# Paper-style b_phi = dln n / dln sigma_8 comparison figures, matching plot_mf_paper.jl's
# layout. Three figures: the Gaussian variant and the two Baldi PNG variants.
#
# Layout (no global title, no redshift labels -- the caption carries those):
#   3 columns = the three methods (exceedance / shoreline / peak-patch).
#   row 1 (normal)  b_phi at z=0
#   row 2 (1/3)     b_phi - reference at z=0
#   row 3 (normal)  b_phi at the high redshift (z=5, or z=3 for the negative-f_NL variant)
#   row 4 (1/3)     b_phi - reference at the high redshift
# The reference is nu^2-1 (the Press-Schechter / consistency-relation value) for the Gaussian
# variant, and the N-body sigma_8 ladder for the two PNG variants. Six barrier curves per
# panel, plus the reference (grey dotted for nu^2-1; black points + scatter band for the
# simulation). The three ellipsoidal barriers are at factor=0.84 in the field-counting
# methods (orange) and factor=1.0 in peak-patch (red/brown), matching the mass-function figures.
#
# b_phi can be negative and crosses zero at z ~ 1, so the residual rows plot the DIFFERENCE
# b_phi - reference (not a ratio). The main rows share a y-range set by the reference curve
# (min-3 .. max+3) so methods that blow up are clipped; the residual rows use [-3, 3].
#
# Usage: julia --project=. scripts/plot_bphi_paper.jl

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

const DIR    = joinpath(@__DIR__, "..", "results", "comparison", "bphi")
const SIMDIR = joinpath(DIR, "sim")
const SIM_DLN = 0.05

const METHOD_NAMES = ["exceedance", "shoreline", "pp"]
const METHOD_LABEL = Dict("exceedance"=>"Exceedance", "shoreline"=>"Shoreline",
                          "pp"=>"Peak-patch")
const BARRIERS     = ["constant", "st", "diffusing", "deformation", "esptau", "odetable"]
const BARRIER_LABEL = Dict("constant"=>"constant", "st"=>"SMT barrier",
                           "diffusing"=>"diffusing", "deformation"=>"deformation",
                           "esptau"=>"ESP\u03C4", "odetable"=>"ODE table")
const COMBOS = [m * "_" * b for m in METHOD_NAMES for b in BARRIERS]
# The three ellipsoidal barriers are at factor=0.84 in the field-counting methods
# (exceedance/shoreline) and at factor=1.0 in peak-patch, so -- exactly as in the mass-function
# figures -- the 0.84 versions are drawn ORANGE and the 1.0 versions keep red/brown.
const ORANGE = "#e69f00"
const ELL_BARRIERS = ["deformation", "esptau", "odetable"]
const BAR_STYLE = Dict(
    "constant"    => ("-",               1.0, "#7f7f7f", 3),
    "st"          => ("--",              1.6, "#1f77b4", 2),
    "diffusing"   => (":",               1.6, "#2ca02c", 2),
    "deformation" => ("-.",              1.0, "#d62728", 3),
    "esptau"      => ((0, (3,1,1,1,1,1)), 1.0, "#d62728", 3),
    "odetable"    => ("-.",              1.6, "#8c564b", 2),
)

style_for(method, barrier) = begin
    ls, lw, c, zo = BAR_STYLE[barrier]
    (barrier in ELL_BARRIERS && method != "pp") && (c = ORANGE)
    (ls, lw, c, zo)
end

const ZS = [4.99898, 2.99992, 1.49935, 0.0]   # iz 1..4: z=5 -> 1, z=0 -> 4

# (ic, output PDF, high-redshift index into ZS). The negative-f_NL variant (m1e4) has only
# ~2 well-sampled bins at z=5, so it is plotted at z=3 instead.
const CASES = [
    ("gaussian", "bphi_gaussian.pdf", 1),   # z=5
    ("p1e4",     "bphi_p1e4.pdf",     1),   # z=5
    ("m1e4",     "bphi_m1e4.pdf",     2),   # z=3
]

ok(x) = isfinite(x)

# log-axis ticks at 1, 2, 5 per decade
function xticks_125(xmin, xmax)
    lo = floor(Int, log10(xmin)); hi = ceil(Int, log10(xmax))
    t = Float64[]
    for d in lo:hi, m in (1.0, 2.0, 5.0)
        v = m * 10.0^d
        (xmin <= v <= xmax) && push!(t, v)
    end
    t
end

# FRMF b_phi for one variant, plus the nu^2-1 reference.
function load_bphi(ic)
    h5open(joinpath(DIR, "bphi.h5"), "r") do f
        d = Dict{Any,Any}(:M => read(f["M"]), :z => read(f["z"]))
        for combo in COMBOS
            for iz in 1:4
                k = "$(ic)/$(combo)/z$(iz)"
                haskey(f, k) && (d[(combo, iz)] = read(f[k]))
            end
        end
        for iz in 1:4
            d[(:nu2m1, iz)] = read(f["nu2m1/z$(iz)"])
        end
        d
    end
end

# N-body b_phi from the +/- sigma_8 ladder (per-box derivative, then averaged), NaN where empty.
function load_sim_bphi(variant)
    fm = joinpath(SIMDIR, "sim_baldi_tab_fnl_tanh_$(variant)_s8M050.h5")
    fp = joinpath(SIMDIR, "sim_baldi_tab_fnl_tanh_$(variant)_s8P050.h5")
    (isfile(fm) && isfile(fp)) || return nothing
    M_m, z_m, n_m, c_m, s_m = h5open(fm, "r") do h
        read(h["M"]), read(h["z"]), read(h["n_sim"]), read(h["counts_sim"]), read(h["seeds"])
    end
    M_p, z_p, n_p, c_p, s_p = h5open(fp, "r") do h
        read(h["M"]), read(h["z"]), read(h["n_sim"]), read(h["counts_sim"]), read(h["seeds"])
    end
    common = intersect(s_m, s_p)
    isempty(common) && return nothing
    im = [findfirst(==(s), s_m) for s in common]
    ip = [findfirst(==(s), s_p) for s in common]
    nz, nM = size(n_m, 2), size(n_m, 3)
    b = fill(NaN, nz, nM); bstd = fill(NaN, nz, nM)
    for iz in 1:nz, iM in 1:nM
        vals = Float64[]
        for (a, c) in zip(im, ip)
            (c_m[a,iz,iM] >= 50 && c_p[c,iz,iM] >= 50) || continue
            (n_m[a,iz,iM] > 0 && n_p[c,iz,iM] > 0) || continue
            push!(vals, (log(n_p[c,iz,iM]) - log(n_m[a,iz,iM])) / (2*SIM_DLN))
        end
        isempty(vals) && continue
        b[iz,iM] = mean(vals)
        length(vals) > 1 && (bstd[iz,iM] = std(vals)/sqrt(length(vals)))
    end
    (M=M_m, z=z_m, b=b, bstd=bstd)
end

function make_figure(ic, outfile, iz_hi)
    F = load_bphi(ic)
    M = F[:M]
    sim = ic == "gaussian" ? nothing : load_sim_bphi(ic)

    # mass range where the FRMF b_phi is defined for at least one combo (any redshift)
    xs = [M[i] for i in eachindex(M) if any(c -> any(iz -> ok(F[(c,iz)][i]), 1:4), COMBOS)]
    xlo = minimum(xs)/1.4; xhi = maximum(xs)*1.4
    xt  = xticks_125(xlo, xhi)

    # reference curve at the two plotted redshifts
    refs = Dict{Int,Vector{Float64}}()
    for iz in (iz_hi, 4)
        refs[iz] = ic == "gaussian" ? F[(:nu2m1, iz)] :
                   sim.b[argmin(abs.(sim.z .- ZS[iz])), :]
    end

    fig = plt.figure(figsize=(10.0, 11.0))
    gs = fig.add_gridspec(4, 3, height_ratios=[3, 1, 3, 1], hspace=0.07, wspace=0.10)

    for (bi, iz) in enumerate([4, iz_hi])     # z=0 first (top), high-z second (bottom)
        row_mf, row_ratio = 2*(bi-1), 2*(bi-1) + 1
        R = refs[iz]
        ref_min = minimum(filter(ok, R))
        # The Gaussian nu^2-1 reference climbs steeply beyond M ~ 1e14, where the methods have
        # no scanned data, so cap the shared y-max at its value there instead of its global max.
        ref_max = ic == "gaussian" ? R[argmin(abs.(M .- 1e14))] : maximum(filter(ok, R))
        y_max = ref_max + 3
        (ic == "gaussian" && iz == 1) && (y_max = min(y_max, 20.0))   # Gaussian z=5 cap
        for (col, method) in enumerate(METHOD_NAMES)
            ax = fig.add_subplot(gs[row_mf, col-1])
            if ic == "gaussian"
                ax.plot(M, R, color="#999999", lw=1.0, ls=":", zorder=3, label="\$\\nu^2-1\$")
            else
                jz = argmin(abs.(sim.z .- ZS[iz]))
                ax.fill_between(M, sim.b[jz,:] .- sim.bstd[jz,:], sim.b[jz,:] .+ sim.bstd[jz,:],
                                color="black", alpha=0.22, lw=0, zorder=1)
                ax.plot(M, sim.b[jz,:], color="black", lw=1.6, ls="-", marker="o", ms=4,
                        zorder=2, label="simulation")
            end
            for b in BARRIERS
                combo = "$(method)_$(b)"
                haskey(F, (combo, iz)) || continue
                ls, lw, c, zo = style_for(method, b)
                ax.plot(M, F[(combo, iz)], color=c, lw=lw, ls=ls, zorder=zo,
                        label=BARRIER_LABEL[b])
            end
            ax.axhline(0.0, color="gray", lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_xlim(xlo, xhi); ax.set_xticks(xt)
            ax.set_ylim(ref_min - 3, y_max)
            bi == 1 && ax.set_title(METHOD_LABEL[method], fontsize=11)
            col == 1 && ax.set_ylabel("\$b_\\phi = \\mathrm{d}\\ln n/\\mathrm{d}\\ln\\sigma_8\$",
                                       fontsize=10)
            plt.setp(ax.get_xticklabels(), visible=false)
            col > 1 && plt.setp(ax.get_yticklabels(), visible=false)
            ax.tick_params(axis="both", labelsize=8)
            if bi == 1 && col == 3
                # fake 0.84 entries (empty lines) so the legend can label the orange
                # exceedance/shoreline variants; nothing is drawn on this peak-patch panel
                for b in ELL_BARRIERS
                    ls, lw, _, _ = BAR_STYLE[b]
                    ax.plot([], [], color=ORANGE, lw=lw, ls=ls,
                            label="$(BARRIER_LABEL[b]) (0.84)")
                end
                ax.legend(fontsize=7, ncol=2, loc="lower left", frameon=false, handlelength=2.4)
            end

            axr = fig.add_subplot(gs[row_ratio, col-1], sharex=ax)
            axr.axhline(0.0, color="gray", lw=0.8, ls=":")
            for b in BARRIERS
                combo = "$(method)_$(b)"
                haskey(F, (combo, iz)) || continue
                v = F[(combo, iz)]
                d = [ (ok(v[i]) && ok(R[i])) ? v[i] - R[i] : NaN for i in eachindex(M) ]
                ls, lw, c, zo = style_for(method, b)
                axr.plot(M, d, color=c, lw=lw, ls=ls, zorder=zo)
            end
            axr.set_xscale("log")
            axr.set_ylim(-3, 3)
            col == 1 && axr.set_ylabel("\$b_\\phi - b_\\phi^{\\rm ref}\$", fontsize=10)
            bi == 2 && axr.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$", fontsize=10)
            axr.tick_params(axis="both", labelsize=8)
            col > 1 && plt.setp(axr.get_yticklabels(), visible=false)
            bi == 1 && plt.setp(axr.get_xticklabels(), visible=false)
        end
    end

    fig.savefig(joinpath(DIR, outfile), bbox_inches="tight")
    plt.close(fig)
    println("wrote ", outfile)
end

for (ic, outfile, iz_hi) in CASES
    make_figure(ic, outfile, iz_hi)
end
println("PLOT_DONE")
