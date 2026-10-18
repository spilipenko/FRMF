# scripts/plot_total_ratio.jl
# Non-Gaussian response n_NG/n_G for every method, against the simulated response.
# One figure per PNG variant (3: Baldi +1e4, Baldi -1e4, Stahl -600); the Gaussian sets are the
# denominators, so they have no figure of their own.
#
# Layout matches scripts/plot_total_comparison.jl, 2 rows x 4 columns:
#   columns  [ z1 FRMF methods | z1 P* methods | z=0 FRMF methods | z=0 P* methods ]
#   top      n_NG/n_G
#   bottom   (n_NG/n_G)_method / (n_NG/n_G)_simulation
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

const T = joinpath(@__DIR__, "..", "results", "comparison", "total")
const FCDIR = joinpath(@__DIR__, "..", "results", "comparison", "fc_scan", "parts")
outdir = length(ARGS) >= 1 ? ARGS[1] : T
mkpath(outdir)

const FRMF_M = ["A", "B", "D", "DD", "E", "E2", "E2mod"]
const CAT_M  = ["P1", "PR1", "PR2", "PR3", "PR4", "PR4f095"]
const LABEL  = Dict("PR4f095"=>"PR4 (\$f_c\$=0.95)", "A"=>"A (exceedance)", "B"=>"B (shoreline)",
                    "D"=>"D (ST barrier)", "DD"=>"D+D (diffusing)", "E"=>"E (Sandvik)",
                    "E2"=>"E2 (ODE table)", "E2mod"=>"E2 (0.84)", "P1"=>"P1", "PR1"=>"PR1",
                    "PR2"=>"PR2", "PR3"=>"PR3", "PR4"=>"PR4")
const COL = Dict("A"=>"#7f7f7f", "B"=>"#1f77b4", "D"=>"#2a7f3f", "DD"=>"#8c564b",
                 "E"=>"#e08214", "E2"=>"#c2381f", "E2mod"=>"#d98cb3",
                 "P1"=>"#7f7f7f", "PR1"=>"#1f77b4", "PR2"=>"#2a7f3f",
                 "PR3"=>"#e08214", "PR4"=>"#c2381f", "PR4f095"=>"#7b2d8e")

# (set, NG ic, NG sim file, Gaussian sim file, title)
const CASES = [
  ("baldi","p1e4","sim_baldi_tab_fnl_tanh_p1e4.h5","sim_baldi_tab_gaussian.h5",
   "Baldi, \$f_{\\rm NL}\$ tanh \$+10^4\$"),
  ("baldi","m1e4","sim_baldi_tab_fnl_tanh_m1e4.h5","sim_baldi_tab_gaussian.h5",
   "Baldi, \$f_{\\rm NL}\$ tanh \$-10^4\$"),
  ("stahl","m600","sim_stahl_tab_fnl_step_m600.h5","sim_stahl_tab_gaussian.h5",
   "Stahl, \$f_{\\rm NL,0}=-600\$"),
]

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
                for m in vcat(FRMF_M, CAT_M)
                    haskey(f[ic], "n_$m") && (d[(ic,m)] = read(f[ic]["n_$m"]))
                end
                nz = length(d[:z]); acc = nothing
                for iz in 1:nz
                    fp = joinpath(FCDIR, "$(set)_$(ic)_PR4_f950_z$(iz).h5")
                    isfile(fp) || (acc = nothing; break)
                    h5open(fp,"r") do g
                        n = read(g["n"])
                        acc === nothing && (acc = fill(NaN, size(n,1), nz))
                        acc[:, iz] = n[:, 1]
                    end
                end
                acc === nothing || (d[(ic,"PR4f095")] = acc)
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

    fig = plt.figure(figsize=(19.0, 8.6))
    for (col, (iz_f, fam)) in enumerate([(izf[1], :frmf), (izf[1], :cat),
                                         (izf[2], :frmf), (izf[2], :cat)])
        ms = fam === :frmf ? FRMF_M : CAT_M
        jn = argmin(abs.(SN.z .- zf[iz_f])); jg = argmin(abs.(SG.z .- zf[iz_f]))
        # simulated response, paired per seed then averaged
        sr = fill(NaN, length(M)); se = fill(NaN, length(M))
        for i in eachindex(M)
            v = [ (ok(SG.n[ig[k],jg,i]) && ok(SN.n[ing[k],jn,i])) ?
                  SN.n[ing[k],jn,i]/SG.n[ig[k],jg,i] : NaN for k in eachindex(common) ]
            w = filter(isfinite, v); isempty(w) && continue
            sr[i] = mean(w); length(w) > 1 && (se[i] = std(w)/sqrt(length(w)))
        end
        tot = [ min(sum(SN.c[:,jn,i]), sum(SG.c[:,jg,i])) for i in eachindex(M) ]

        ax = fig.add_subplot(2, 4, col)
        ax.errorbar(M, mask(sr), yerr=se, color="black", lw=1.8, ls="--", marker="s", ms=4,
                    capsize=2, zorder=10, label="simulation")
        for m in ms
            (haskey(F,(ic,m)) && haskey(F,("gaussian",m))) || continue
            r = [ (ok(F[(ic,m)][i,iz_f]) && ok(F[("gaussian",m)][i,iz_f])) ?
                  F[(ic,m)][i,iz_f]/F[("gaussian",m)][i,iz_f] : NaN for i in eachindex(M) ]
            ax.plot(M, mask(r), color=COL[m], lw=1.8, marker="o", ms=3, label=LABEL[m])
        end
        ax.set_xscale("log"); ax.set_yscale("log")
        xs = [M[i] for i in eachindex(M) if ok(sr[i]) && tot[i] >= 50]
        isempty(xs) || ax.set_xlim(minimum(xs)/2, maximum(xs)*2)
        ax.set_title(@sprintf("\$z=%.2f\$,  %s", zf[iz_f],
                     fam === :frmf ? "FRMF methods" : "P* methods"), fontsize=10)
        ax.grid(true, which="major", alpha=0.25)
        col == 1 && ax.set_ylabel("\$n_{\\rm NG}/n_{\\rm G}\$")
        ax.legend(fontsize=6.5)

        ax2 = fig.add_subplot(2, 4, col+4)
        ax2.axhline(1.0, color="black", lw=1.0, ls=":")
        ax2.fill_between(M, mask(1 .- se./sr), mask(1 .+ se./sr), color="black", alpha=0.15, lw=0)
        for m in ms
            (haskey(F,(ic,m)) && haskey(F,("gaussian",m))) || continue
            rr = [ (ok(F[(ic,m)][i,iz_f]) && ok(F[("gaussian",m)][i,iz_f]) && ok(sr[i])) ?
                   (F[(ic,m)][i,iz_f]/F[("gaussian",m)][i,iz_f])/sr[i] : NaN for i in eachindex(M) ]
            ax2.plot(M, rr, color=COL[m], lw=1.8, marker="o", ms=3, label=LABEL[m])
        end
        ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_ylim(0.1, 10.0)
        isempty(xs) || ax2.set_xlim(minimum(xs)/2, maximum(xs)*2)
        ax2.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
        col == 1 && ax2.set_ylabel("ratio / simulated ratio")
        ax2.grid(true, which="major", alpha=0.25)
    end
    fig.suptitle("$title  --  non-Gaussian response \$n_{\\rm NG}/n_{\\rm G}\$, all methods vs simulation",
                 fontsize=13)
    fig.tight_layout()
    d = joinpath(outdir, "ratio_$(set)_$(ic).pdf")
    fig.savefig(d, bbox_inches="tight")
    fig.savefig(joinpath(outdir, "ratio_$(set)_$(ic).png"), bbox_inches="tight", dpi=110)
    plt.close(fig)
    println("  wrote ", basename(d))
end

# how well each method reproduces the simulated response, per bin, on well-sampled bins only
println("\nMedian of (method response)/(simulated response), bins with >=100 halos in both:")
for (set, ic, fng, fg, title) in CASES
    isfile(joinpath(T,"frmf_$(set).h5")) || continue
    F = frmf_for(set); M = F[:M]; zf = F[:z]
    SN = simdat(fng); SG = simdat(fg)
    common = intersect(SN.seeds, SG.seeds)
    ing = [findfirst(==(s), SN.seeds) for s in common]; ig = [findfirst(==(s), SG.seeds) for s in common]
    @printf("\n%s\n  %-8s", title, "z")
    for m in vcat(FRMF_M, CAT_M); @printf(" %-8s", m); end; println()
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
        for m in vcat(FRMF_M, CAT_M)
            if !(haskey(F,(ic,m)) && haskey(F,("gaussian",m))); @printf(" %-8s","-"); continue; end
            v = filter(isfinite, [ (ok(F[(ic,m)][i,iz]) && ok(F[("gaussian",m)][i,iz])) ?
                 (F[(ic,m)][i,iz]/F[("gaussian",m)][i,iz])/sr[i] : NaN for i in good ])
            @printf(" %-8s", isempty(v) ? "-" : @sprintf("%.3f", median(v)))
        end
        println()
    end
end

# Aggregate over the three high-redshift cases, where the response actually discriminates.
# sum |ln(method/simulated)| -- symmetric in over- and under-prediction, so a method that
# overshoots one sign and undershoots the other is penalised rather than averaging to 1.
println("\nAggregate at z1 (sum of |ln(method/sim)| over the three PNG variants; lower = better):")
agg = Dict{String,Float64}()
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
    for m in vcat(FRMF_M, CAT_M)
        (haskey(F,(ic,m)) && haskey(F,("gaussian",m))) || continue
        v = filter(isfinite, [ (ok(F[(ic,m)][i,1]) && ok(F[("gaussian",m)][i,1])) ?
             (F[(ic,m)][i,1]/F[("gaussian",m)][i,1])/sr[i] : NaN for i in good ])
        isempty(v) || (agg[m] = get(agg, m, 0.0) + abs(log(median(v))))
    end
end
for (m, v) in sort(collect(agg), by=x->x[2])
    @printf("  %-9s %.3f\n", m, v)
end
println("\nPLOT_DONE")
