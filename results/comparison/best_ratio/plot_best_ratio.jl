# results/comparison/best_ratio/plot_best_ratio.jl
# Final comparison of the best FRMF methods against the analytic PNG approximations and the
# simulations: the non-Gaussian response n_NG / n_G.
#
# Layout (3 columns x 2 rows = 6 panels):
#   columns = PNG variants (Baldi f_NL=+1e4, Baldi f_NL=-1e4, Stahl f_NL,0=-600)
#   rows    = redshift: high-z (z=5 for Baldi, z=3 for Stahl) and z=0
#
# Curves per panel:
#   simulation                  black points + box-to-box scatter band (as in the MF figures)
#   peak-patch + ODE table      thick red   (barrier-height factor f_c = 0.95)
#   shoreline + ODE table       thick blue  (f_c = 0.84, the old "E2mod" value)
#   shoreline + ODE table       thick green (f_c = 0.60)
#   LV / MVJ / Grossi           thin grey   (LoVerde / Matarrese-Verde-Jimenez / Grossi)
#
# The FRMF f_c values are already-computed nodes in results/comparison/fc_scan/parts, run with
# Nreal = 8 (Baldi) / 4 (Stahl) -- the same realization counts as the simulations -- so nothing
# is recomputed here. f_c=0.95 is the global best fit for pp x odetable (scripts/fit_fc.jl), and
# the shoreline is shown at both its old 0.84 (SMT sqrt(0.707)) and the fc-scan fit 0.6.
#
# y-ranges: the high-z panels each auto-scale to their own simulation + FRMF curves (the analytic
# approximations can blow up far outside that range and are simply clipped), and carry their own
# y tick labels because the scales differ. The z=0 row is fixed to [0.5, 3.5] for comparability.
#
# Usage: julia --project=. results/comparison/best_ratio/plot_best_ratio.jl

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot
include(joinpath(@__DIR__, "..", "..", "..", "src", "FRMF.jl"))
using .FRMF

const T     = joinpath(@__DIR__, "..", "total")     # simulation mass functions
const PARTS = joinpath(@__DIR__, "..", "fc_scan", "parts")
const OUT   = @__DIR__

const COSMO = with_pk_table(planck2015(),
                  load_pk_table(joinpath(@__DIR__, "..", "..", "..", "results", "Planck_z99.dat")))
const A_NORM = normalize_amplitude(COSMO)

# FRMF redshift lists (scripts/total_comparison.jl); Stahl omits the z=5 snapshot because the
# L=500 box holds almost nothing massive enough there.
const SET_Z = Dict("baldi" => [4.99898, 2.99992, 1.49935, 0.0],
                   "stahl" => [2.99992, 1.49865, 0.0])

# (set, NG ic, NG sim file, Gaussian sim file, high-z, column title)
const CASES = [
  ("baldi", "p1e4", "sim_baldi_tab_fnl_tanh_p1e4.h5", "sim_baldi_tab_gaussian.h5", 5.0,
   "Baldi, \$f_{\\rm NL}\$ tanh \$+10^4\$"),
  ("baldi", "m1e4", "sim_baldi_tab_fnl_tanh_m1e4.h5", "sim_baldi_tab_gaussian.h5", 5.0,
   "Baldi, \$f_{\\rm NL}\$ tanh \$-10^4\$"),
  ("stahl", "m600", "sim_stahl_tab_fnl_step_m600.h5", "sim_stahl_tab_gaussian.h5", 3.0,
   "Stahl, \$f_{{\\rm NL},0}=-600\$"),
]

# Best FRMF estimators: method => (f_c, colour, label)
const FRMF = [
  ("pp_odetable",        0.95, "#d62728", "peak-patch + ODE table (\$f_c=0.95\$)"),
  ("shoreline_odetable", 0.84, "#1f77b4", "shoreline + ODE table (\$f_c=0.84\$)"),
  ("shoreline_odetable", 0.60, "#2ca02c", "shoreline + ODE table (\$f_c=0.6\$)"),
]

# Analytic approximations: name => (fn, linestyle)
const ANA = [("LV",      ratio_lv_running,     "--"),
             ("MVJ",     ratio_mvj_running,    ":"),
             ("Grossi",  ratio_grossi_running, "-.")]

ok(x) = isfinite(x) && x > 0

Fk_for(ic) = ic == "p1e4" ? make_fnl_tanh( 1e4,  10.0, COSMO; k0_Mpc=0.05, n_ng=2) :
             ic == "m1e4" ? make_fnl_tanh(-1e4, -10.0, COSMO; k0_Mpc=0.05, n_ng=2) :
                            make_fnl_step(-600.0)

# Perturbative in S_3*sigma; break down for |f_NL| = 1e4 at high z, so evaluate through a guard.
function ana_eval(fn, M, z, Fk)
    v = try fn(M, z, Fk, A_NORM, COSMO) catch; NaN end
    (isfinite(v) && 1e-4 < v < 1e4) ? v : NaN
end

ftag(f) = @sprintf("%03d", round(Int, 1000f))

# Load one fc_scan part and return (M, n) at the redshift closest to ztgt.
function load_frmf_n(set, ic, method, factor, ztgt)
    if method == "pp_odetable"
        iz   = argmin(abs.(SET_Z[set] .- ztgt))
        path = joinpath(PARTS, "$(set)_$(ic)_$(method)_f$(ftag(factor))_z$(iz).h5")
        h5open(path, "r") do h
            return (M=read(h["M"]), n=vec(read(h["n"])))
        end
    else
        path = joinpath(PARTS, "$(set)_$(ic)_$(method)_f$(ftag(factor))_z0.h5")
        h5open(path, "r") do h
            z  = read(h["z"]); iz = argmin(abs.(z .- ztgt))
            return (M=read(h["M"]), n=vec(read(h["n"])[:, iz]))
        end
    end
end

function simdat(f)
    h5open(joinpath(T, f), "r") do h
        (M=read(h["M"]), z=read(h["z"]), n=read(h["n_sim"]),
         c=read(h["counts_sim"]), seeds=read(h["seeds"]))
    end
end

# Per-seed ratio, then box-to-box mean and scatter (std, matching the MF figures, not SE).
function sim_ratio(SN, SG, ztgt)
    jn = argmin(abs.(SN.z .- ztgt)); jg = argmin(abs.(SG.z .- ztgt))
    common = intersect(SN.seeds, SG.seeds)
    ing = [findfirst(==(s), SN.seeds) for s in common]
    ig  = [findfirst(==(s), SG.seeds) for s in common]
    M  = SN.M
    sr = fill(NaN, length(M)); sd = fill(NaN, length(M))
    for i in eachindex(M)
        v = [(ok(SG.n[ig[k], jg, i]) && ok(SN.n[ing[k], jn, i])) ?
             SN.n[ing[k], jn, i] / SG.n[ig[k], jg, i] : NaN for k in eachindex(common)]
        w = filter(isfinite, v)
        isempty(w) && continue
        sr[i] = mean(w)
        length(w) > 1 && (sd[i] = std(w))
    end
    (sr, sd)
end

# FRMF ratio n_NG / n_G at a given (method, f_c, redshift).
function frmf_ratio(set, ic, method, f_c, ztgt)
    rng = load_frmf_n(set, ic, method, f_c, ztgt)
    rg  = load_frmf_n(set, "gaussian", method, f_c, ztgt)
    M   = rng.M
    r = [ (ok(rng.n[i]) && ok(rg.n[i])) ? rng.n[i] / rg.n[i] : NaN for i in eachindex(M) ]
    (r, M)
end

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

fig = plt.figure(figsize=(13.5, 6.2))
gs  = fig.add_gridspec(2, 3, hspace=0.10, wspace=0.32)

axes_list = Any[]
for (col, (set, ic, fng, fg, zhi, title)) in enumerate(CASES)
    SN = simdat(fng); SG = simdat(fg)
    Fk = Fk_for(ic)

    # x-range shared between the two rows of this column, set by the simulated ratio.
    xs = Float64[]
    for ztgt in (zhi, 0.0)
        sr0, _ = sim_ratio(SN, SG, ztgt)
        append!(xs, [SN.M[i] for i in eachindex(SN.M) if ok(sr0[i])])
    end
    xlo = isempty(xs) ? SN.M[1]/1.4   : minimum(xs)/1.4
    xhi = isempty(xs) ? SN.M[end]*1.4 : maximum(xs)*1.4

    for (row, ztgt) in enumerate([zhi, 0.0])
        ax = fig.add_subplot(gs[row-1, col-1])
        push!(axes_list, ax)
        sr, sd = sim_ratio(SN, SG, ztgt)
        M = SN.M

        # simulation: scatter band + mean, as in the MF figures
        lo = [isnan(sr[i]) ? NaN : max(sr[i] - sd[i], 1e-30) for i in eachindex(M)]
        hi = sr .+ sd
        ax.fill_between(M, lo, hi, color="black", alpha=0.22, lw=0, zorder=1)
        ax.plot(M, sr, color="black", lw=1.6, ls="-", marker="o", ms=4, zorder=2,
                label="simulation")

        # best FRMF curves (thick); masked to the mass range where the simulation has a
        # finite ratio, so the tiny-Gaussian-denominator blow-up at high mass is not shown
        rfr = Vector{Float64}[]
        for (method, f_c, c, lab) in FRMF
            r, _ = frmf_ratio(set, ic, method, f_c, ztgt)
            rm = [ ok(sr[i]) ? r[i] : NaN for i in eachindex(M) ]
            push!(rfr, rm)
            ax.plot(M, rm, color=c, lw=2.6, ls="-", zorder=4, label=lab)
        end

        # analytic approximations (thin grey); drawn above the thick FRMF curves so they
        # remain visible where the curves overlap
        for (nm, fn, ls) in ANA
            v = [ana_eval(fn, M[i], ztgt, Fk) for i in eachindex(M)]
            ax.plot(M, v, color="#666666", lw=1.2, ls=ls, zorder=5, label=nm)
        end

        ax.axhline(1.0, color="gray", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(xlo, xhi); ax.set_xticks(xticks_125(xlo, xhi))
        if ztgt == 0.0
            ax.set_ylim(0.5, 3.5)
        else
            ys = filter(ok, vcat(sr, rfr...))   # sim + FRMF set the high-z range
            isempty(ys) || ax.set_ylim(minimum(ys)/2, maximum(ys)*2)
        end

        ax.text(0.04, 0.94, "\$z=$(ztgt == 0.0 ? "0" : (ztgt == 5.0 ? "5" : "3"))\$",
                transform=ax.transAxes, fontsize=9, va="top")
        row == 1 && ax.set_title(title, fontsize=11)
        col == 1 && ax.set_ylabel("\$n_{\\rm NG}/n_{\\rm G}\$", fontsize=10)
        row == 2 && ax.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$", fontsize=10)
        plt.setp(ax.get_xticklabels(), visible=(row == 2))
        ax.tick_params(axis="both", labelsize=8)
    end
end

h, l = axes_list[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=4,
           fontsize=7.5, frameon=false, handlelength=2.4)

out_pdf = joinpath(OUT, "best_ratio.pdf")
out_png = joinpath(OUT, "best_ratio.png")
fig.savefig(out_pdf, bbox_inches="tight")
fig.savefig(out_png, bbox_inches="tight", dpi=110)
plt.close(fig)
println("wrote ", out_pdf)
println("PLOT_DONE")
