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
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

const T = joinpath(@__DIR__, "..", "results", "comparison", "total")
const FCDIR = joinpath(@__DIR__, "..", "results", "comparison", "fc_scan", "parts")
outdir = length(ARGS) >= 1 ? ARGS[1] : T
mkpath(outdir)

const FRMF_M = ["A", "B", "D", "DD", "E", "E2", "E2mod"]
const CAT_M  = ["P1", "PR1", "PR2", "PR3", "PR4", "PR4f095", "PIN"]
# PINOCCHIO V5.1 on the same tabulated ICs, same seeds, binned on the same grid -- the
# "other method" reference. Baldi only: it was not run for the Stahl box.
const PINF = joinpath(@__DIR__, "..", "results", "comparison", "total", "pin_mf_tab.h5")
const PINKEY = Dict("gaussian"=>"baldi_tab_gaussian", "p1e4"=>"baldi_tab_fnl_tanh_p1e4",
                    "m1e4"=>"baldi_tab_fnl_tanh_m1e4")
const LABEL  = Dict("PR4f095"=>"PR4 (\$f_c\$=0.95)", "A"=>"A (exceedance)", "B"=>"B (shoreline)",
                    "D"=>"D (ST barrier)", "DD"=>"D+D (diffusing)", "E"=>"E (Sandvik)",
                    "E2"=>"E2 (ODE table)", "E2mod"=>"E2 (0.84)", "P1"=>"P1", "PR1"=>"PR1",
                    "PR2"=>"PR2", "PR3"=>"PR3", "PR4"=>"PR4", "PIN"=>"PINOCCHIO")
const COL = Dict("A"=>"#7f7f7f", "B"=>"#1f77b4", "D"=>"#2a7f3f", "DD"=>"#8c564b",
                 "E"=>"#e08214", "E2"=>"#c2381f", "E2mod"=>"#d98cb3",
                 "P1"=>"#7f7f7f", "PR1"=>"#1f77b4", "PR2"=>"#2a7f3f",
                 "PR3"=>"#e08214", "PR4"=>"#c2381f", "PR4f095"=>"#7b2d8e", "PIN"=>"#17a2b8")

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
# variants (which integrate the bispectrum against the actual F(k)) are the right ones --
# ratio_lv/mvj/grossi assume a constant f_NL and would describe a different model.
const COSMO = with_pk_table(planck2015(),
                  load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
const A_NORM = normalize_amplitude(COSMO)
Fk_for(ic) = ic == "p1e4" ? make_fnl_tanh(1e4, 10.0, COSMO; k0_Mpc=0.05, n_ng=2) :
             ic == "m1e4" ? make_fnl_tanh(-1e4, -10.0, COSMO; k0_Mpc=0.05, n_ng=2) :
                            make_fnl_step(-600.0)
const ANA = [("LV",      ratio_lv_running,     "#444444", "--"),
             ("MVJ",     ratio_mvj_running,    "#444444", ":"),
             ("Grossi",  ratio_grossi_running, "#444444", "-.")]

# These are perturbative in S_3*sigma and simply break down for |f_NL| = 1e4 at high z: the
# Edgeworth series (LV) is quoted as valid only for |S_3|sigma <~ 0.1, and beyond that the
# formulas return negative or absurd ratios (-40.8, 707, -174 at Baldi z=5). Evaluate through
# a guard so an out-of-range value is dropped rather than plotted or averaged, and report the
# expansion parameter separately so the absence is explained rather than silent.
function ana_eval(fn, M, z, Fk)
    v = try fn(M, z, Fk, A_NORM, COSMO) catch; NaN end
    # reject non-positive AND absurd magnitudes: outside its range the expansion returns things
    # like -40.8 and 707.7, and a single such value otherwise rescales the whole axis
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
                # PINOCCHIO, mean over its 8 seeds, on the shared mass grid
                if set == "baldi" && isfile(PINF) && haskey(PINKEY, ic)
                    h5open(PINF, "r") do g
                        n = read(g[PINKEY[ic]]["n"])          # [seed, z, M]
                        pz = read(g["z"]); nm = size(n, 3)
                        a2 = fill(NaN, nm, length(d[:z]))
                        for jz in 1:length(d[:z])
                            k = argmin(abs.(pz .- d[:z][jz]))
                            for i in 1:nm
                                w = filter(x -> isfinite(x) && x > 0, n[:, k, i])
                                isempty(w) || (a2[i, jz] = sum(w)/length(w))
                            end
                        end
                        d[(ic,"PIN")] = a2
                    end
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
        Fk = Fk_for(ic)
        ana = Dict{String,Vector{Float64}}()
        for (nm, fn, c, ls) in ANA
            v = [ ana_eval(fn, M[i], zf[iz_f], Fk) for i in eachindex(M) ]
            ana[nm] = v
            ax.plot(M, mask(v), color=c, lw=1.3, ls=ls, label=nm)
        end
        ax.set_xscale("log"); ax.set_yscale("log")
        # scale to the simulation and the methods; the analytic curves may run far outside
        # their validity range and must not set the axis
        dat = vcat(filter(ok, sr),
                   [x for m in ms if haskey(F,(ic,m)) && haskey(F,("gaussian",m))
                      for x in filter(ok, F[(ic,m)][:,iz_f] ./ F[("gaussian",m)][:,iz_f])])
        isempty(dat) || ax.set_ylim(minimum(dat)/3, maximum(dat)*3)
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
    for m in vcat(FRMF_M, CAT_M); @printf(" %-8s", m); end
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
        for m in vcat(FRMF_M, CAT_M)
            if !(haskey(F,(ic,m)) && haskey(F,("gaussian",m))); @printf(" %-8s","-"); continue; end
            v = filter(isfinite, [ (ok(F[(ic,m)][i,iz]) && ok(F[("gaussian",m)][i,iz])) ?
                 (F[(ic,m)][i,iz]/F[("gaussian",m)][i,iz])/sr[i] : NaN for i in good ])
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
# sum |ln(method/simulated)| -- symmetric in over- and under-prediction, so a method that
# overshoots one sign and undershoots the other is penalised rather than averaging to 1.
println("\nExpansion parameter |S3|*sigma/D(z) at z1 (LV is quoted valid for <~ 0.1):")
for (set, ic, fng, fg, title) in CASES
    isfile(joinpath(T,"frmf_$(set).h5")) || continue
    F = frmf_for(set); M = F[:M]; zf = F[:z]; Fk = Fk_for(ic)
    v = [s3sigma(M[i], zf[1], Fk) for i in eachindex(M)]
    w = filter(isfinite, v)
    @printf("  %-28s z=%.2f: %.2f - %.2f\n", title, zf[1], minimum(w), maximum(w))
end

println("\nAggregate at z1 (MEAN |ln(method/sim)| over the PNG variants a method covers;")
println("lower = better. PINOCCHIO covers only the two Baldi variants, so a sum would")
println("flatter it against methods that also carry Stahl -- hence the mean.)")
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
    for m in vcat(FRMF_M, CAT_M)
        (haskey(F,(ic,m)) && haskey(F,("gaussian",m))) || continue
        v = filter(isfinite, [ (ok(F[(ic,m)][i,1]) && ok(F[("gaussian",m)][i,1])) ?
             (F[(ic,m)][i,1]/F[("gaussian",m)][i,1])/sr[i] : NaN for i in good ])
        isempty(v) || (agg[m] = get(agg, m, 0.0) + abs(log(median(v))); nvar[m] = get(nvar, m, 0) + 1)
    end
    Fk = Fk_for(ic)
    for (nm, fn, _, _) in ANA
        v = filter(x -> isfinite(x) && x > 0,
                   [ ana_eval(fn, M[i], zf[1], Fk)/sr[i] for i in good ])
        isempty(v) || (agg[nm] = get(agg, nm, 0.0) + abs(log(median(v))); nvar[nm] = get(nvar, nm, 0) + 1)
    end
end
for (m, v) in sort([(k, agg[k]/nvar[k]) for k in keys(agg)], by=x->x[2])
    @printf("  %-9s %.3f   (%d variant%s)\n", m, v, nvar[m], nvar[m]==1 ? "" : "s")
end
println("\nPLOT_DONE")
