# scripts/plot_mf_paper.jl
# Paper-style mass-function comparison figures: the four simulation variants, one PDF each.
#
# Layout (no global title, no redshift labels -- the caption carries those):
#   3 columns = the three methods (exceedance / shoreline / peak-radius).
#   row 1 (normal)  n(M) at z=0
#   row 2 (1/3)     n(M)/n_sim at z=0
#   row 3 (normal)  n(M) at the highest redshift (z=5 Baldi, z=3 Stahl)
#   row 4 (1/3)     n(M)/n_sim at that redshift
#   Six barrier curves per panel, plus the simulation (points + scatter band) and the
#   Sheth-Tormen analytical reference. Legend on the top-right panel.
#
# Units are the simulation units: M [h^-1 M_sun], n(M) [h^3 Mpc^-3 dln M^-1].
# The SMT analytical reference is shown only on the Gaussian figure; for the non-Gaussian
# variants it would be a Gaussian baseline, not a prediction for that model.
#
# Deliberate barrier convention. The three ellipsoidal barriers (deformation / esptau /
# odetable) are plotted at the Sheth-Mo-Tormen height calibration factor=0.84 = sqrt(0.707)
# for the field-counting methods (exceedance and shoreline), because an uncalibrated
# ellipsoidal barrier is always >= the constant barrier and yields too few halos. The
# peak-patch method counts peaks rather than the whole cell population, so it does not need
# this calibration and is plotted at factor=1.0. See scripts/total_comparison.jl's ELL_FACTOR.
#
# Usage: julia --project=. scripts/plot_mf_paper.jl

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

const T = joinpath(@__DIR__, "..", "results", "comparison", "total")

const METHOD_NAMES = ["exceedance", "shoreline", "pp"]
const METHOD_LABEL = Dict("exceedance"=>"Exceedance", "shoreline"=>"Shoreline",
                          "pp"=>"Peak-patch")
const BARRIERS     = ["constant", "st", "diffusing", "deformation", "esptau", "odetable"]
const BARRIER_LABEL = Dict("constant"=>"constant", "st"=>"SMT barrier",
                           "diffusing"=>"diffusing", "deformation"=>"deformation",
                           "esptau"=>"ESP\u03C4", "odetable"=>"ODE table")
# (linestyle, linewidth, color, zorder). Thin lines (lw 1.0) are drawn above medium ones
# (lw 1.6) so they are not hidden. "SMT barrier" is the Sheth-Tormen moving barrier; the
# grey dotted "SMT analytical" is the analytic Sheth-Tormen mass function reference.
const BAR_STYLE = Dict(
    "constant"    => ("-",               1.0, "#7f7f7f", 3),
    "st"          => ("--",              1.6, "#1f77b4", 2),
    "diffusing"   => (":",               1.6, "#2ca02c", 2),
    "deformation" => ("-.",              1.0, "#d62728", 3),
    "esptau"      => ((0, (3,1,1,1,1,1)), 1.0, "#d62728", 3),
    "odetable"    => ("-.",              1.6, "#8c564b", 2),
)

const COSMO = with_pk_table(planck2015(),
                  load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
const A_NORM = normalize_amplitude(COSMO)

ok(x) = isfinite(x) && x > 0

# (set, ic, simulation file, output PDF). The two rows are z=0 and the highest z of the set
# (Baldi z=5; Stahl z=3, since the L=500 box holds almost nothing massive enough at z=5).
const CASES = [
    ("baldi", "gaussian", "sim_baldi_tab_gaussian.h5",     "mf_baldi_gaussian.pdf"),
    ("baldi", "p1e4",     "sim_baldi_tab_fnl_tanh_p1e4.h5", "mf_baldi_p1e4.pdf"),
    ("baldi", "m1e4",     "sim_baldi_tab_fnl_tanh_m1e4.h5", "mf_baldi_m1e4.pdf"),
    ("stahl", "m600",     "sim_stahl_tab_fnl_step_m600.h5", "mf_stahl_m600.pdf"),
]

function load_frmf(set, ic)
    h5open(joinpath(T, "frmf_$(set).h5"), "r") do f
        d = Dict{Any,Any}(:z => read(f["z"]), :M => read(f["M"]))
        for combo in read(f["method_tags"])
            haskey(f[ic], "n_$combo") && (d[combo] = read(f[ic]["n_$combo"]))
        end
        d
    end
end

function load_sim(simfile)
    h5open(joinpath(T, simfile), "r") do f
        (M=read(f["M"]), z=read(f["z"]), n=read(f["n_sim"]))
    end
end

# simulation mean and box-to-box 1-sigma scatter across the boxes, NaN where empty.
function sim_mean_std(n_sim, js, M)
    sm = fill(NaN, length(M)); sd = fill(NaN, length(M))
    for i in eachindex(M)
        v = [x for x in n_sim[:, js, i] if ok(x)]
        isempty(v) && continue
        sm[i] = mean(v)
        length(v) > 1 && (sd[i] = std(v))
    end
    (sm, sd)
end

function make_figure(set, ic, simfile, outfile)
    F = load_frmf(set, ic)
    S = load_sim(simfile)
    M = F[:M]; zf = F[:z]
    @assert maximum(abs.(S.M .- M)) < 1e-6 * maximum(M) "mass grids differ for $set/$ic"

    fig = plt.figure(figsize=(10.0, 11.0))
    gs = fig.add_gridspec(4, 3, height_ratios=[3, 1, 3, 1], hspace=0.07, wspace=0.10)

    for (bi, izf) in enumerate([length(zf), 1])
        row_mf, row_ratio = 2*(bi-1), 2*(bi-1) + 1
        js = argmin(abs.(S.z .- zf[izf]))
        sm, sd = sim_mean_std(S.n, js, M)
        xs = [M[i] for i in eachindex(M) if ok(sm[i])]
        nsmt = [smt_hmf(M[i], zf[izf], A_NORM, COSMO) for i in eachindex(M)]

        for (col, method) in enumerate(METHOD_NAMES)
            ax = fig.add_subplot(gs[row_mf, col-1])
            ax.fill_between(M, sm .- sd, sm .+ sd, color="black", alpha=0.22, lw=0, zorder=1)
            ax.plot(M, sm, color="black", lw=1.6, ls="-", marker="o", ms=4, zorder=2,
                    label="simulation")
            ic == "gaussian" &&
                ax.plot(M, nsmt, color="#999999", lw=1.0, ls=":", zorder=3,
                        label="SMT analytical")
            for b in BARRIERS
                combo = "$(method)_$(b)"
                haskey(F, combo) || continue
                ls, lw, c, zo = BAR_STYLE[b]
                ax.plot(M, F[combo][:, izf], color=c, lw=lw, ls=ls, zorder=zo,
                        label=BARRIER_LABEL[b])
            end
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_ylim(1e-9, 1e-1)
            isempty(xs) || ax.set_xlim(minimum(xs)/1.4, maximum(xs)*1.4)
            bi == 1 && ax.set_title(METHOD_LABEL[method], fontsize=11)
            col == 1 && ax.set_ylabel("\$n(M)\\ [h^3{\\rm Mpc}^{-3}{\\rm dln}M^{-1}]\$", fontsize=10)
            plt.setp(ax.get_xticklabels(), visible=false)
            col > 1 && plt.setp(ax.get_yticklabels(), visible=false)
            ax.tick_params(axis="both", labelsize=8)
            if bi == 1 && col == 3
                ax.legend(fontsize=7, ncol=2, loc="lower left", frameon=false, handlelength=2.4)
            end

            axr = fig.add_subplot(gs[row_ratio, col-1], sharex=ax)
            axr.axhline(1.0, color="gray", lw=0.8, ls=":")
            for b in BARRIERS
                combo = "$(method)_$(b)"
                haskey(F, combo) || continue
                v = F[combo][:, izf]
                r = [ (ok(v[i]) && ok(sm[i])) ? v[i]/sm[i] : NaN for i in eachindex(M) ]
                ls, lw, c, zo = BAR_STYLE[b]
                axr.plot(M, r, color=c, lw=lw, ls=ls, zorder=zo)
            end
            axr.set_xscale("log"); axr.set_yscale("log")
            axr.set_ylim(0.05, 20.0)
            col == 1 && axr.set_ylabel("\$n/n_{\\rm sim}\$", fontsize=10)
            bi == 2 && axr.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$", fontsize=10)
            axr.tick_params(axis="both", labelsize=8)
            col > 1 && plt.setp(axr.get_yticklabels(), visible=false)
            bi == 1 && plt.setp(axr.get_xticklabels(), visible=false)
        end
    end

    fig.savefig(joinpath(T, outfile), bbox_inches="tight")
    plt.close(fig)
    println("wrote ", outfile)
end

for (set, ic, simfile, outfile) in CASES
    make_figure(set, ic, simfile, outfile)
end
println("PLOT_DONE")
