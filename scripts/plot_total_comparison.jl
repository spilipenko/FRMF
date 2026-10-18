# scripts/plot_total_comparison.jl
# One figure per simulation variant (5 in total): Baldi gaussian/+1e4/-1e4, Stahl gaussian/-600.
#
# Layout, 2 rows x 4 columns:
#   columns  [ z1 FRMF methods | z1 P* methods | z=0 FRMF methods | z=0 P* methods ]
#   top      n(M)
#   bottom   n(M) / n_simulation
# z1 = 5 for Baldi, 3 for Stahl (at L=500 the z=5 snapshot has no halos inside the mass grid).
#
# FRMF methods: A, B, D, D+D, E, E2, E2(0.84)      P* methods: P1, PR1, PR2, PR3, PR4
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

const FRMF_M = ["A", "B", "D", "DD", "E", "E2", "E2mod"]
const CAT_M  = ["P1", "PR1", "PR2", "PR3", "PR4", "PR4f095", "PIN"]
# PINOCCHIO V5.1 on the same tabulated ICs, same seeds, binned on the same grid -- the
# "other method" reference. Baldi only: it was not run for the Stahl box.
const PINF = joinpath(@__DIR__, "..", "results", "comparison", "total", "pin_mf_tab.h5")
const PINKEY = Dict("gaussian"=>"baldi_tab_gaussian", "p1e4"=>"baldi_tab_fnl_tanh_p1e4",
                    "m1e4"=>"baldi_tab_fnl_tanh_m1e4")
# PR4 at f_c = 0.95, the value fitted to the simulated amplitude in results/comparison/fc_scan.
# Read straight from the fc_scan parts rather than duplicated into the total/ collection, so
# there is one copy of those runs and it cannot drift.
const FCDIR = joinpath(@__DIR__, "..", "results", "comparison", "fc_scan", "parts")
# Analytic reference mass functions. Both are GAUSSIAN predictions, so on the non-Gaussian
# panels they are the Gaussian baseline rather than a prediction for that model -- the analytic
# non-Gaussian predictions (LV/MVJ/Grossi) live on the response figures, where they belong.
const COSMO = with_pk_table(planck2015(),
                  load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
const A_NORM = normalize_amplitude(COSMO)
const LABEL  = Dict("PR4f095"=>"PR4 (\$f_c\$=0.95)",
                    "A"=>"A (exceedance)", "B"=>"B (shoreline)", "D"=>"D (ST barrier)",
                    "DD"=>"D+D (diffusing)", "E"=>"E (Sandvik)", "E2"=>"E2 (ODE table)",
                    "E2mod"=>"E2 (0.84)", "P1"=>"P1", "PR1"=>"PR1", "PR2"=>"PR2",
                    "PR3"=>"PR3", "PR4"=>"PR4", "PIN"=>"PINOCCHIO")
const COL = Dict("A"=>"#7f7f7f", "B"=>"#1f77b4", "D"=>"#2a7f3f", "DD"=>"#8c564b",
                 "E"=>"#e08214", "E2"=>"#c2381f", "E2mod"=>"#d98cb3",
                 "P1"=>"#7f7f7f", "PR1"=>"#1f77b4", "PR2"=>"#2a7f3f",
                 "PR3"=>"#e08214", "PR4"=>"#c2381f", "PR4f095"=>"#7b2d8e", "PIN"=>"#17a2b8")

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
                for m in vcat(FRMF_M, CAT_M)
                    haskey(f[ic], "n_$m") && (d[(ic,m)] = read(f[ic]["n_$m"]))
                end
                # PR4 at the fitted factor, assembled from its per-redshift part files
                nz = length(d[:z]); acc = nothing
                for iz in 1:nz
                    fp = joinpath(FCDIR, "$(set)_$(ic)_PR4_f950_z$(iz).h5")
                    isfile(fp) || (acc = nothing; break)
                    h5open(fp, "r") do g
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
    # z1 is the highest redshift the FRMF run covers for this set; z0 the last
    izf = [1, length(zf)]
    izs = [argmin(abs.(S.z .- zf[i])) for i in izf]

    fig = plt.figure(figsize=(19.0, 8.6))
    for (col, (iz_f, iz_s, fam)) in enumerate([(izf[1], izs[1], :frmf), (izf[1], izs[1], :cat),
                                               (izf[2], izs[2], :frmf), (izf[2], izs[2], :cat)])
        ms = fam === :frmf ? FRMF_M : CAT_M
        sm = [ (v=filter(ok, S.n[:,iz_s,i]); isempty(v) ? NaN : mean(v)) for i in eachindex(M) ]
        se = [ (v=filter(ok, S.n[:,iz_s,i]); length(v)>1 ? std(v)/sqrt(length(v)) : NaN)
               for i in eachindex(M) ]
        ax = fig.add_subplot(2, 4, col)
        nps  = [ps_hmf(M[i], zf[iz_f], A_NORM, COSMO) for i in eachindex(M)]
        nsmt = [smt_hmf(M[i], zf[iz_f], A_NORM, COSMO) for i in eachindex(M)]
        ax.errorbar(M, mask(sm), yerr=se, color="black", lw=1.8, ls="--", marker="s", ms=4,
                    capsize=2, zorder=10, label="simulation")
        ax.plot(M, mask(nps),  color="#555555", lw=1.3, ls="--", label="PS (Gaussian)")
        ax.plot(M, mask(nsmt), color="#555555", lw=1.3, ls=":",  label="SMT (Gaussian)")
        for m in ms
            haskey(F, (ic,m)) || continue
            v = F[(ic,m)][:, iz_f]
            ax.plot(M, mask(v), color=COL[m], lw=1.8, marker="o", ms=3, label=LABEL[m])
        end
        ax.set_xscale("log"); ax.set_yscale("log")
        dat = vcat(filter(ok, sm),
                   [x for m in ms if haskey(F,(ic,m)) for x in filter(ok, F[(ic,m)][:,iz_f])])
        if !isempty(dat)
            ax.set_ylim(max(minimum(dat), maximum(dat)*1e-7), maximum(dat)*3)
            xs = [M[i] for i in eachindex(M) if ok(sm[i])]
            isempty(xs) || ax.set_xlim(minimum(xs)/2, maximum(xs)*2)
        end
        ax.set_title(@sprintf("\$z=%.2f\$,  %s", zf[iz_f], fam === :frmf ? "FRMF methods" : "P* methods"),
                     fontsize=10)
        ax.grid(true, which="major", alpha=0.25)
        col == 1 && ax.set_ylabel("\$n(M)\\ [h^3{\\rm Mpc}^{-3}{\\rm dln}M^{-1}]\$")
        ax.legend(fontsize=6.5, ncol=1)

        ax2 = fig.add_subplot(2, 4, col+4)
        ax2.axhline(1.0, color="black", lw=1.0, ls=":")
        ax2.fill_between(M, mask(1 .- se./sm), mask(1 .+ se./sm), color="black", alpha=0.15, lw=0)
        for m in ms
            haskey(F, (ic,m)) || continue
            v = F[(ic,m)][:, iz_f]
            r = [ (ok(v[i]) && ok(sm[i])) ? v[i]/sm[i] : NaN for i in eachindex(M) ]
            ax2.plot(M, r, color=COL[m], lw=1.8, marker="o", ms=3, label=LABEL[m])
        end
        ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_ylim(0.05, 20.0)
        let xs = [M[i] for i in eachindex(M) if ok(sm[i])]
            isempty(xs) || ax2.set_xlim(minimum(xs)/2, maximum(xs)*2)
        end
        ax2.set_xlabel("\$M\\ [h^{-1}M_\\odot]\$")
        col == 1 && ax2.set_ylabel("\$n\\,/\\,n_{\\rm sim}\$")
        ax2.grid(true, which="major", alpha=0.25)
    end
    fig.suptitle("$title  --  all FRMF methods vs simulation", fontsize=13)
    fig.tight_layout()
    d = joinpath(outdir, "total_$(set)_$(ic).pdf")
    fig.savefig(d, bbox_inches="tight")
    # also a PNG: these figures are wide enough that poppler segfaults converting the PDF,
    # so a raster copy is the only way to preview them quickly
    fig.savefig(joinpath(outdir, "total_$(set)_$(ic).png"), bbox_inches="tight", dpi=110)
    plt.close(fig)
    println("  wrote ", basename(d)); global nfig += 1
end

# numbers: median ratio to the simulation, every method x every case x (z1, z0)
println("\nMedian ratio to the simulation (bins with >=50 simulated halos):")
for (set, ic, simfile, title) in CASES
    isfile(joinpath(T, "frmf_$(set).h5")) || continue
    F = frmf_for(set); S = simdata(simfile); M = F[:M]; zf = F[:z]
    izf = [1, length(zf)]
    @printf("\n%s\n  %-8s", title, "z")
    for m in vcat(FRMF_M, CAT_M); @printf(" %-8s", m); end
    @printf(" %-8s %-8s\n", "PS", "SMT")
    for i in izf
        iz_s = argmin(abs.(S.z .- zf[i]))
        sm = [ (v=filter(ok, S.n[:,iz_s,j]); isempty(v) ? NaN : mean(v)) for j in eachindex(M) ]
        tt = [ sum(S.c[:,iz_s,j]) for j in eachindex(M) ]
        good = [j for j in eachindex(M) if ok(sm[j]) && tt[j] >= 50]
        @printf("  %-8.2f", zf[i])
        for m in vcat(FRMF_M, CAT_M)
            if !haskey(F,(ic,m)); @printf(" %-8s", "-"); continue; end
            v = F[(ic,m)][:, i]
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
