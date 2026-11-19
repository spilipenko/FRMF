# scripts/plot_total_comparison.jl
# One figure per simulation variant (5 in total): Baldi gaussian/+1e4/-1e4, Stahl gaussian/-600.
#
# Layout, 4 rows x 3 columns:
#   columns  exceedance | shoreline | pp (peak-radius)
#   row 1    n(M) at z1 (z=5 Baldi, z=3 Stahl -- L=500 has no z=5 halos inside the mass grid)
#   row 2    n(M) at z=0
#   row 3    n(M)/n_sim at z1
#   row 4    n(M)/n_sim at z0
# Six barrier curves per panel (color-coded), plus the simulation and the PS/SMT Gaussian curves.
#
# Usage: julia --project=. scripts/plot_total_comparison.jl [outdir]

using HDF5, Printf, Statistics
using PythonPlot
const plt = PythonPlot.pyplot
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

const T = joinpath(@__DIR__, "..", "results", "comparison", "total")
outdir = length(ARGS) >= 1 ? ARGS[1] : T
mkpath(outdir)

const METHOD_NAMES = ["exceedance", "shoreline", "pp"]
const BARRIERS     = ["constant", "st", "diffusing", "deformation", "esptau", "odetable"]
const BARRIER_LABEL = Dict("constant"=>"constant", "st"=>"ST", "diffusing"=>"diffusing",
                           "deformation"=>"deformation", "esptau"=>"ESPτ", "odetable"=>"ODE table")
const BARRIER_COL = Dict("constant"=>"#1f77b4", "st"=>"#2a7f3f", "diffusing"=>"#8c564b",
                         "deformation"=>"#e08214", "esptau"=>"#9467bd", "odetable"=>"#c2381f")
const METHOD_LABEL = Dict("exceedance"=>"exceedance", "shoreline"=>"shoreline", "pp"=>"peak-radius (pp)")

# Analytic reference mass functions. Both are GAUSSIAN predictions, so on the non-Gaussian
# panels they are the Gaussian baseline rather than a prediction for that model -- the analytic
# non-Gaussian predictions (LV/MVJ/Grossi) live on the response figures, where they belong.
const COSMO = with_pk_table(planck2015(),
                  load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
const A_NORM = normalize_amplitude(COSMO)

# (set, ic, simulation file, pretty title)
const CASES = [
  ("baldi","gaussian","sim_baldi_tab_gaussian.h5",          "Baldi, Gaussian"),
  ("baldi","p1e4",    "sim_baldi_tab_fnl_tanh_p1e4.h5",     "Baldi, \$f_{\\rm NL}\$ tanh \$+10^4\$"),
  ("baldi","m1e4",    "sim_baldi_tab_fnl_tanh_m1e4.h5",     "Baldi, \$f_{\\rm NL}\$ tanh \$-10^4\$"),
  ("stahl","gaussian","sim_stahl_tab_gaussian.h5",          "Stahl, Gaussian"),
  ("stahl","m600",    "sim_stahl_tab_fnl_step_m600.h5",     "Stahl, \$f_{\\rm NL,0}=-600\$"),
]

ok(x) = isfinite(x) && x > 0
mask(v) = [ok(x) ? x : NaN for x in v]

frmf_cache = Dict{String,Any}()
function frmf_for(set)
    get!(frmf_cache, set) do
        h5open(joinpath(T, "frmf_$(set).h5"), "r") do f
            d = Dict{Any,Any}(:z => read(f["z"]), :M => read(f["M"]))
            for ic in read(f["ic_tags"])
                haskey(f, ic) || continue
                for combo in read(f["method_tags"])
                    haskey(f[ic], "n_$combo") && (d[(ic, combo)] = read(f[ic]["n_$combo"]))
                end
            end
            d
        end
    end
end

function simdata(file)
    h5open(joinpath(T, file), "r") do f
        (M=read(f["M"]), z=read(f["z"]), n=read(f["n_sim"]), c=read(f["counts_sim"]))
    end
end

nfig = 0
for (set, ic, simfile, title) in CASES
    isfile(joinpath(T, "frmf_$(set).h5")) || (println("skip $set/$ic: no FRMF data"); continue)
    F = frmf_for(set); S = simdata(simfile)
    M = F[:M]; zf = F[:z]
    @assert maximum(abs.(S.M .- M)) < 1e-6*maximum(M) "mass grids differ for $set/$ic"
    izf = [1, length(zf)]                       # z1 (highest) and z0 (last)
    izs = [argmin(abs.(S.z .- zf[i])) for i in izf]

    fig = plt.figure(figsize=(16.5, 18.0))
    # rows 1-2: n(M); rows 3-4: n/n_sim. One column per method family.
    for (row, (iz_f, iz_s)) in enumerate([(izf[1], izs[1]), (izf[2], izs[2])])
        sm = [ (v=filter(ok, S.n[:,iz_s,i]); isempty(v) ? NaN : mean(v)) for i in eachindex(M) ]
        se = [ (v=filter(ok, S.n[:,iz_s,i]); length(v)>1 ? std(v)/sqrt(length(v)) : NaN)
               for i in eachindex(M) ]
        for (col, method) in enumerate(METHOD_NAMES)
            ax = fig.add_subplot(4, 3, (row-1)*3 + col)
            nps  = [ps_hmf(M[i], zf[iz_f], A_NORM, COSMO) for i in eachindex(M)]
            nsmt = [smt_hmf(M[i], zf[iz_f], A_NORM, COSMO) for i in eachindex(M)]
            ax.errorbar(M, mask(sm), yerr=se, color="black", lw=1.8, ls="--", marker="s", ms=4,
                        capsize=2, zorder=10, label="simulation")
            ax.plot(M, mask(nps),  color="#555555", lw=1.3, ls="--", label="PS (Gaussian)")
            ax.plot(M, mask(nsmt), color="#555555", lw=1.3, ls=":",  label="SMT (Gaussian)")
            for b in BARRIERS
                combo = "$(method)_$(b)"
                haskey(F, (ic, combo)) || continue
                ax.plot(M, mask(F[(ic, combo)][:, iz_f]), color=BARRIER_COL[b], lw=1.7,
                        marker="o", ms=3, label=BARRIER_LABEL[b])
            end
            ax.set_xscale("log"); ax.set_yscale("log")
            dat = vcat(filter(ok, sm),
                       [x for b in BARRIERS if haskey(F,(ic,"$(method)_$(b)"))
                          for x in filter(ok, F[(ic,"$(method)_$(b)")][:,iz_f])])
            if !isempty(dat)
                ax.set_ylim(max(minimum(dat), maximum(dat)*1e-7), maximum(dat)*3)
                xs = [M[i] for i in eachindex(M) if ok(sm[i])]
                isempty(xs) || ax.set_xlim(minimum(xs)/2, maximum(xs)*2)
            end
            ax.set_title(@sprintf("\$z=%.2f\$,  %s", zf[iz_f], METHOD_LABEL[method]), fontsize=10)
            ax.grid(true, which="major", alpha=0.25)
            col == 1 && ax.set_ylabel("\$n(M)\\ [h^3{\\rm Mpc}^{-3}{\\rm dln}M^{-1}]\$")
            if row == 1 && col == 3; ax.legend(fontsize=7, ncol=2, loc="best"); end

            ax2 = fig.add_subplot(4, 3, (row+1)*3 + col)
            ax2.axhline(1.0, color="black", lw=1.0, ls=":")
            ax2.fill_between(M, mask(1 .- se./sm), mask(1 .+ se./sm), color="black", alpha=0.15, lw=0)
            for b in BARRIERS
                combo = "$(method)_$(b)"
                haskey(F, (ic, combo)) || continue
                v = F[(ic, combo)][:, iz_f]
                r = [ (ok(v[i]) && ok(sm[i])) ? v[i]/sm[i] : NaN for i in eachindex(M) ]
                ax2.plot(M, r, color=BARRIER_COL[b], lw=1.7, marker="o", ms=3, label=BARRIER_LABEL[b])
            end
            ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_ylim(0.05, 20.0)
            let xs = [M[i] for i in eachindex(M) if ok(sm[i])]
                isempty(xs) || ax2.set_xlim(minimum(xs)/2, maximum(xs)*2)
            end
            ax2.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
            col == 1 && ax2.set_ylabel("\$n\\,/\\,n_{\\rm sim}\$")
            ax2.grid(true, which="major", alpha=0.25)
        end
    end
    fig.suptitle("$title  --  3 methods x 6 barriers vs simulation", fontsize=13)
    fig.tight_layout()
    d = joinpath(outdir, "total_$(set)_$(ic).pdf")
    fig.savefig(d, bbox_inches="tight")
    fig.savefig(joinpath(outdir, "total_$(set)_$(ic).png"), bbox_inches="tight", dpi=110)
    plt.close(fig)
    println("  wrote ", basename(d)); global nfig += 1
end

# numbers: median ratio to the simulation, every combo x every case x (z1, z0)
println("\nMedian ratio to the simulation (bins with >=50 simulated halos):")
for (set, ic, simfile, title) in CASES
    isfile(joinpath(T, "frmf_$(set).h5")) || continue
    F = frmf_for(set); S = simdata(simfile); M = F[:M]; zf = F[:z]
    izf = [1, length(zf)]
    @printf("\n%s\n  %-8s", title, "z")
    for m in METHOD_NAMES, b in BARRIERS; @printf(" %-8s", "$(m[1])/$(b)"); end
    @printf(" %-8s %-8s\n", "PS", "SMT")
    for i in izf
        iz_s = argmin(abs.(S.z .- zf[i]))
        sm = [ (v=filter(ok, S.n[:,iz_s,j]); isempty(v) ? NaN : mean(v)) for j in eachindex(M) ]
        tt = [ sum(S.c[:,iz_s,j]) for j in eachindex(M) ]
        good = [j for j in eachindex(M) if ok(sm[j]) && tt[j] >= 50]
        @printf("  %-8.2f", zf[i])
        for m in METHOD_NAMES, b in BARRIERS
            combo = "$(m)_$(b)"
            if !haskey(F,(ic,combo)); @printf(" %-8s", "-"); continue; end
            v = F[(ic,combo)][:, i]
            w = filter(isfinite, [ (ok(v[j]) && ok(sm[j])) ? v[j]/sm[j] : NaN for j in good ])
            @printf(" %-8s", isempty(w) ? "-" : @sprintf("%.3f", median(w)))
        end
        for fn in (ps_hmf, smt_hmf)
            w = filter(isfinite, [ ok(sm[j]) ? fn(M[j], zf[i], A_NORM, COSMO)/sm[j] : NaN
                                   for j in good ])
            @printf(" %-8s", isempty(w) ? "-" : @sprintf("%.3f", median(w)))
        end
        println()
    end
end
println("\n$nfig figure(s) written"); println("PLOT_DONE")
