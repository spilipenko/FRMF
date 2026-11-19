# scripts/plot_total_ratio.jl
# Non-Gaussian response n_NG/n_G for every method x barrier, against the simulated response.
# One figure per PNG variant (3: Baldi +1e4, Baldi -1e4, Stahl -600); the Gaussian sets are the
# denominators, so they have no figure of their own.
#
# Layout matches scripts/plot_total_comparison.jl, 4 rows x 3 columns:
#   columns  exceedance | shoreline | pp
#   row 1    n_NG/n_G at z1,   row 2  at z0
#   row 3    (n_NG/n_G)_method / (n_NG/n_G)_simulation at z1,   row 4  at z0
# z1 = 5 for Baldi, 3 for Stahl.
#
# Each method's ratio uses ITS OWN Gaussian run as denominator, and the simulated ratio is
# formed PER SEED and then averaged -- both variants share seeds, so large-scale modes are
# common to numerator and denominator and cancel. A ratio of separately-averaged mass functions
# would not get that cancellation.
#
# Usage: julia --project=. scripts/plot_total_ratio.jl [outdir]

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

# (set, NG ic, NG sim file, Gaussian sim file, title)
const CASES = [
  ("baldi","p1e4","sim_baldi_tab_fnl_tanh_p1e4.h5","sim_baldi_tab_gaussian.h5",
   "Baldi, \$f_{\\rm NL}\$ tanh \$+10^4\$"),
  ("baldi","m1e4","sim_baldi_tab_fnl_tanh_m1e4.h5","sim_baldi_tab_gaussian.h5",
   "Baldi, \$f_{\\rm NL}\$ tanh \$-10^4\$"),
  ("stahl","m600","sim_stahl_tab_fnl_step_m600.h5","sim_stahl_tab_gaussian.h5",
   "Stahl, \$f_{\\rm NL,0}=-600\$"),
]

# Analytic predictions for the response. These models are scale-dependent, so the RUNNING
# variants (which integrate the bispectrum against the actual F(k)) are the right ones.
const COSMO = with_pk_table(planck2015(),
                  load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
const A_NORM = normalize_amplitude(COSMO)
Fk_for(ic) = ic == "p1e4" ? make_fnl_tanh(1e4, 10.0, COSMO; k0_Mpc=0.05, n_ng=2) :
             ic == "m1e4" ? make_fnl_tanh(-1e4, -10.0, COSMO; k0_Mpc=0.05, n_ng=2) :
                            make_fnl_step(-600.0)
const ANA = [("LV",      ratio_lv_running,     "#444444", "--"),
             ("MVJ",     ratio_mvj_running,    "#444444", ":"),
             ("Grossi",  ratio_grossi_running, "#444444", "-.")]

# Perturbative in S_3*sigma; break down for |f_NL| = 1e4 at high z. Evaluate through a guard.
function ana_eval(fn, M, z, Fk)
    v = try fn(M, z, Fk, A_NORM, COSMO) catch; NaN end
    (isfinite(v) && 1e-4 < v < 1e4) ? v : NaN
end
function s3sigma(M, z, Fk)
    R = R_from_mass(M, COSMO); sg = sigma_R(R, A_NORM, COSMO)
    S3 = try reduced_skewness_s3_running(R, Fk, A_NORM, COSMO) catch; NaN end
    abs(S3) * sg / growth_factor(z, COSMO)
end

ok(x) = isfinite(x) && x > 0
mask(v) = [ok(x) ? x : NaN for x in v]

frmf_cache = Dict{String,Any}()
function frmf_for(set)
    get!(frmf_cache, set) do
        d = Dict{Any,Any}()
        h5open(joinpath(T, "frmf_$(set).h5"), "r") do f
            d[:z] = read(f["z"]); d[:M] = read(f["M"])
            for ic in read(f["ic_tags"])
                haskey(f, ic) || continue
                for combo in read(f["method_tags"])
                    haskey(f[ic], "n_$combo") && (d[(ic, combo)] = read(f[ic]["n_$combo"]))
                end
            end
        end
        d
    end
end
simdat(f) = h5open(joinpath(T,f),"r") do h
    (M=read(h["M"]), z=read(h["z"]), n=read(h["n_sim"]), c=read(h["counts_sim"]),
     seeds=read(h["seeds"]))
end

for (set, ic, fng, fg, title) in CASES
    isfile(joinpath(T,"frmf_$(set).h5")) || continue
    F = frmf_for(set); M = F[:M]; zf = F[:z]
    SN = simdat(fng); SG = simdat(fg)
    common = intersect(SN.seeds, SG.seeds)
    ing = [findfirst(==(s), SN.seeds) for s in common]
    ig  = [findfirst(==(s), SG.seeds) for s in common]
    izf = [1, length(zf)]

    fig = plt.figure(figsize=(16.5, 18.0))
    for (row, iz_f) in enumerate(izf)
        jn = argmin(abs.(SN.z .- zf[iz_f])); jg = argmin(abs.(SG.z .- zf[iz_f]))
        sr = fill(NaN, length(M)); se = fill(NaN, length(M))
        for i in eachindex(M)
            v = [ (ok(SG.n[ig[k],jg,i]) && ok(SN.n[ing[k],jn,i])) ?
                  SN.n[ing[k],jn,i]/SG.n[ig[k],jg,i] : NaN for k in eachindex(common) ]
            w = filter(isfinite, v); isempty(w) && continue
            sr[i] = mean(w); length(w) > 1 && (se[i] = std(w)/sqrt(length(w)))
        end
        tot = [ min(sum(SN.c[:,jn,i]), sum(SG.c[:,jg,i])) for i in eachindex(M) ]
        Fk = Fk_for(ic)
        ana = Dict{String,Vector{Float64}}()
        for (nm, fn, c, ls) in ANA
            v = [ ana_eval(fn, M[i], zf[iz_f], Fk) for i in eachindex(M) ]
            ana[nm] = v
        end

        for (col, method) in enumerate(METHOD_NAMES)
            ax = fig.add_subplot(4, 3, (row-1)*3 + col)
            ax.errorbar(M, mask(sr), yerr=se, color="black", lw=1.8, ls="--", marker="s", ms=4,
                        capsize=2, zorder=10, label="simulation")
            for b in BARRIERS
                combo = "$(method)_$(b)"
                (haskey(F,(ic,combo)) && haskey(F,("gaussian",combo))) || continue
                r = [ (ok(F[(ic,combo)][i,iz_f]) && ok(F[("gaussian",combo)][i,iz_f])) ?
                      F[(ic,combo)][i,iz_f]/F[("gaussian",combo)][i,iz_f] : NaN
                      for i in eachindex(M) ]
                ax.plot(M, mask(r), color=BARRIER_COL[b], lw=1.7, marker="o", ms=3,
                        label=BARRIER_LABEL[b])
            end
            for (nm, fn, c, ls) in ANA
                ax.plot(M, mask(ana[nm]), color=c, lw=1.3, ls=ls, label=nm)
            end
            ax.set_xscale("log"); ax.set_yscale("log")
            dat = vcat(filter(ok, sr),
                       [x for b in BARRIERS if haskey(F,(ic,"$(method)_$(b)")) && haskey(F,("gaussian","$(method)_$(b)"))
                          for x in filter(ok, F[(ic,"$(method)_$(b)")][:,iz_f] ./ F[("gaussian","$(method)_$(b)")][:,iz_f])])
            isempty(dat) || ax.set_ylim(minimum(dat)/3, maximum(dat)*3)
            xs = [M[i] for i in eachindex(M) if ok(sr[i]) && tot[i] >= 50]
            isempty(xs) || ax.set_xlim(minimum(xs)/2, maximum(xs)*2)
            ax.set_title(@sprintf("\$z=%.2f\$,  %s", zf[iz_f], METHOD_LABEL[method]), fontsize=10)
            ax.grid(true, which="major", alpha=0.25)
            col == 1 && ax.set_ylabel("\$n_{\\rm NG}/n_{\\rm G}\$")
            if row == 1 && col == 3; ax.legend(fontsize=7, ncol=2, loc="best"); end

            ax2 = fig.add_subplot(4, 3, (row+1)*3 + col)
            ax2.axhline(1.0, color="black", lw=1.0, ls=":")
            ax2.fill_between(M, mask(1 .- se./sr), mask(1 .+ se./sr), color="black", alpha=0.15, lw=0)
            for b in BARRIERS
                combo = "$(method)_$(b)"
                (haskey(F,(ic,combo)) && haskey(F,("gaussian",combo))) || continue
                rr = [ (ok(F[(ic,combo)][i,iz_f]) && ok(F[("gaussian",combo)][i,iz_f]) && ok(sr[i])) ?
                       (F[(ic,combo)][i,iz_f]/F[("gaussian",combo)][i,iz_f])/sr[i] : NaN
                       for i in eachindex(M) ]
                ax2.plot(M, rr, color=BARRIER_COL[b], lw=1.7, marker="o", ms=3,
                         label=BARRIER_LABEL[b])
            end
            for (nm, fn, c, ls) in ANA
                v = ana[nm]
                ax2.plot(M, [ (ok(v[i]) && ok(sr[i])) ? v[i]/sr[i] : NaN for i in eachindex(M) ],
                         color=c, lw=1.3, ls=ls, label=nm)
            end
            ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_ylim(0.1, 10.0)
            isempty(xs) || ax2.set_xlim(minimum(xs)/2, maximum(xs)*2)
            ax2.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
            col == 1 && ax2.set_ylabel("ratio / simulated ratio")
            ax2.grid(true, which="major", alpha=0.25)
        end
    end
    fig.suptitle("$title  --  non-Gaussian response \$n_{\\rm NG}/n_{\\rm G}\$, 3 methods x 6 barriers vs simulation",
                 fontsize=13)
    fig.tight_layout()
    d = joinpath(outdir, "ratio_$(set)_$(ic).pdf")
    fig.savefig(d, bbox_inches="tight")
    fig.savefig(joinpath(outdir, "ratio_$(set)_$(ic).png"), bbox_inches="tight", dpi=110)
    plt.close(fig)
    println("  wrote ", basename(d))
end

# how well each combo reproduces the simulated response, per bin, on well-sampled bins only
println("\nMedian of (combo response)/(simulated response), bins with >=100 halos in both:")
for (set, ic, fng, fg, title) in CASES
    isfile(joinpath(T,"frmf_$(set).h5")) || continue
    F = frmf_for(set); M = F[:M]; zf = F[:z]
    SN = simdat(fng); SG = simdat(fg)
    common = intersect(SN.seeds, SG.seeds)
    ing = [findfirst(==(s), SN.seeds) for s in common]; ig = [findfirst(==(s), SG.seeds) for s in common]
    @printf("\n%s\n  %-8s", title, "z")
    for m in METHOD_NAMES, b in BARRIERS; @printf(" %-8s", "$(m[1])/$(b)"); end
    for (nm,_,_,_) in ANA; @printf(" %-8s", nm); end; println()
    for iz in (1, length(zf))
        jn = argmin(abs.(SN.z .- zf[iz])); jg = argmin(abs.(SG.z .- zf[iz]))
        sr = fill(NaN, length(M))
        for i in eachindex(M)
            v = [ (ok(SG.n[ig[k],jg,i]) && ok(SN.n[ing[k],jn,i])) ?
                  SN.n[ing[k],jn,i]/SG.n[ig[k],jg,i] : NaN for k in eachindex(common) ]
            w = filter(isfinite, v); isempty(w) || (sr[i] = mean(w))
        end
        good = [i for i in eachindex(M) if ok(sr[i]) &&
                sum(SN.c[:,jn,i]) >= 100 && sum(SG.c[:,jg,i]) >= 100]
        @printf("  %-8.2f", zf[iz])
        for m in METHOD_NAMES, b in BARRIERS
            combo = "$(m)_$(b)"
            if !(haskey(F,(ic,combo)) && haskey(F,("gaussian",combo))); @printf(" %-8s","-"); continue; end
            v = filter(isfinite, [ (ok(F[(ic,combo)][i,iz]) && ok(F[("gaussian",combo)][i,iz])) ?
                 (F[(ic,combo)][i,iz]/F[("gaussian",combo)][i,iz])/sr[i] : NaN for i in good ])
            @printf(" %-8s", isempty(v) ? "-" : @sprintf("%.3f", median(v)))
        end
        Fk = Fk_for(ic)
        for (nm, fn, _, _) in ANA
            v = filter(isfinite, [ ana_eval(fn, M[i], zf[iz], Fk)/sr[i] for i in good ])
            @printf(" %-8s", isempty(v) ? "-" : @sprintf("%.3f", median(v)))
        end
        println()
    end
end

# Aggregate over the three high-redshift cases, where the response actually discriminates.
println("\nExpansion parameter |S3|*sigma/D(z) at z1 (LV is quoted valid for <~ 0.1):")
for (set, ic, fng, fg, title) in CASES
    isfile(joinpath(T,"frmf_$(set).h5")) || continue
    F = frmf_for(set); M = F[:M]; zf = F[:z]; Fk = Fk_for(ic)
    v = [s3sigma(M[i], zf[1], Fk) for i in eachindex(M)]
    w = filter(isfinite, v)
    @printf("  %-28s z=%.2f: %.2f - %.2f\n", title, zf[1], minimum(w), maximum(w))
end

println("\nAggregate at z1 (MEAN |ln(combo/sim)| over the PNG variants a combo covers; lower = better):")
agg = Dict{String,Float64}(); nvar = Dict{String,Int}()
for (set, ic, fng, fg, title) in CASES
    isfile(joinpath(T,"frmf_$(set).h5")) || continue
    F = frmf_for(set); M = F[:M]; zf = F[:z]
    SN = simdat(fng); SG = simdat(fg)
    common = intersect(SN.seeds, SG.seeds)
    ing = [findfirst(==(s), SN.seeds) for s in common]; ig = [findfirst(==(s), SG.seeds) for s in common]
    jn = argmin(abs.(SN.z .- zf[1])); jg = argmin(abs.(SG.z .- zf[1]))
    sr = fill(NaN, length(M))
    for i in eachindex(M)
        v = [ (ok(SG.n[ig[k],jg,i]) && ok(SN.n[ing[k],jn,i])) ?
              SN.n[ing[k],jn,i]/SG.n[ig[k],jg,i] : NaN for k in eachindex(common) ]
        w = filter(isfinite, v); isempty(w) || (sr[i] = mean(w))
    end
    good = [i for i in eachindex(M) if ok(sr[i]) &&
            sum(SN.c[:,jn,i]) >= 100 && sum(SG.c[:,jg,i]) >= 100]
    for m in METHOD_NAMES, b in BARRIERS
        combo = "$(m)_$(b)"
        (haskey(F,(ic,combo)) && haskey(F,("gaussian",combo))) || continue
        v = filter(isfinite, [ (ok(F[(ic,combo)][i,1]) && ok(F[("gaussian",combo)][i,1])) ?
             (F[(ic,combo)][i,1]/F[("gaussian",combo)][i,1])/sr[i] : NaN for i in good ])
        isempty(v) || (agg[combo] = get(agg, combo, 0.0) + abs(log(median(v))); nvar[combo] = get(nvar, combo, 0) + 1)
    end
    Fk = Fk_for(ic)
    for (nm, fn, _, _) in ANA
        v = filter(x -> isfinite(x) && x > 0,
                   [ ana_eval(fn, M[i], zf[1], Fk)/sr[i] for i in good ])
        isempty(v) || (agg[nm] = get(agg, nm, 0.0) + abs(log(median(v))); nvar[nm] = get(nvar, nm, 0) + 1)
    end
end
for (m, v) in sort([(k, agg[k]/nvar[k]) for k in keys(agg)], by=x->x[2])
    @printf("  %-22s %.3f   (%d variant%s)\n", m, v, nvar[m], nvar[m]==1 ? "" : "s")
end
println("\nPLOT_DONE")
