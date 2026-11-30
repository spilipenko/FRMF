# scripts/fit_fc_ratio.jl
# Find the barrier height factor f_c that best reproduces the simulated non-Gaussian RESPONSE
# ratio n_NG / n_G, for pp x odetable and shoreline x odetable. This is the ratio-objective
# analogue of scripts/fit_fc.jl (which fits the mass-function AMPLITUDE): the same fc_scan parts
# are reused, recombined as ln(n_NG/n_G) = ln n_NG - ln n_G, so nothing is recomputed and
# scripts/fit_fc.jl's fit_fc.h5 is left untouched.
#
# Metric (log space, as in the amplitude fit):
#     R_i(f_c)  = n_NG,i(f_c) / n_G,i(f_c)
#     chi2(f_c) = sum_i ( ln R_i(f_c) - ln R_sim,i )^2 / sigma_i^2
# with
#     sigma_i^2 = sim^2 + FRMF^2 + interpolation^2,
#     sim  = (SE_R/R_sim)^2 + 1/N_NG + 1/N_G        (box-to-box SE of the per-seed ratio, Poisson)
#     FRMF = (sd_NG/(sqrt(Nreal) n_NG))^2 + (sd_G/(sqrt(Nreal) n_G))^2
#          + 1/N_NG_FRMF + 1/N_G_FRMF               (realization scatter and Poisson, both legs)
#
# The simulated ratio is formed PER SEED and then averaged (both variants share seeds, so the
# large-scale modes cancel inside a pair), exactly as in scripts/plot_total_ratio.jl.
#
# Bin cuts (so sparse bins cannot dominate): >= 100 halos in both the NG and Gaussian bins,
# >= half the boxes occupied in both, M >= 3*M_min, and >= 50 FRMF halos in both legs.
#
# Only the PNG variants carry a ratio (the Gaussian is the denominator), so the subsets are
# (baldi, p1e4), (baldi, m1e4), (stahl, m600) at every redshift.
#
# Usage: julia --project=. scripts/fit_fc_ratio.jl [outdir]

using HDF5, Printf, Statistics, LinearAlgebra

R  = joinpath(@__DIR__, "..", "results", "comparison")
const PARTS_DIR = joinpath(R, "fc_scan", "parts")
T  = joinpath(R, "total"); P = joinpath(R, "fc_scan", "parts"); TP = joinpath(T, "parts")
outdir = length(ARGS) >= 1 ? ARGS[1] : joinpath(R, "fc_scan")
mkpath(outdir)

# Resolution floor (as in fit_fc.jl).
const MCUT = parse(Float64, get(ENV, "FRMF_FIT_MCUT", "3.0"))
# shoreline x odetable also has a genuine f=0.84 run (stored as shoreline_odetable_f840 in parts/).
const F084 = 0.84
const SIMF = Dict(("baldi","gaussian")=>"sim_baldi_tab_gaussian.h5",
                  ("baldi","p1e4")=>"sim_baldi_tab_fnl_tanh_p1e4.h5",
                  ("baldi","m1e4")=>"sim_baldi_tab_fnl_tanh_m1e4.h5",
                  ("stahl","gaussian")=>"sim_stahl_tab_gaussian.h5",
                  ("stahl","m600")=>"sim_stahl_tab_fnl_step_m600.h5")
const SETS = Dict("baldi"=>(L=100.0, nreal=8, ics=["gaussian","p1e4","m1e4"]),
                  "stahl"=>(L=500.0, nreal=4, ics=["gaussian","m600"]))
const NG_ICS = Dict("baldi"=>["p1e4","m1e4"], "stahl"=>["m600"])
ftag(f) = @sprintf("%03d", round(Int, 1000f))
ok(x) = isfinite(x) && x > 0

# f_c = 1.00 comes from the main comparison; the other factors from the scan (as in fit_fc.jl).
function load_method(set, ic, m, f, nz)
    if f == 1.00
        if m == "shoreline_odetable"
            p = joinpath(TP, "$(set)_$(ic)_shoreline_odetable_z0.h5"); isfile(p) || return nothing
            return h5open(p,"r") do h
                (M=read(h["M"]), n=read(h["n"]), s=fill(NaN, size(read(h["n"]))...))
            end
        else
            acc = nothing; Mref = Float64[]
            for iz in 1:nz
                p = joinpath(TP, "$(set)_$(ic)_pp_odetable_z$(iz).h5"); isfile(p) || return nothing
                h5open(p,"r") do h
                    M = read(h["M"]); n = read(h["n"])
                    isempty(Mref) && (Mref = M)
                    acc === nothing && (acc = fill(NaN, length(M), nz))
                    acc[:, iz] = n[:, 1]
                end
            end
            return (M=Mref, n=acc, s=fill(NaN, size(acc)...))
        end
    end
    if m == "shoreline_odetable" && f == F084
        p = joinpath(P, "$(set)_$(ic)_shoreline_odetable_f$(ftag(f))_z0.h5"); isfile(p) || return nothing
        return h5open(p,"r") do h
            (M=read(h["M"]), n=read(h["n"]), s=fill(NaN, size(read(h["n"]))...))
        end
    end
    if m == "shoreline_odetable"
        p = joinpath(P, "$(set)_$(ic)_shoreline_odetable_f$(ftag(f))_z0.h5"); isfile(p) || return nothing
        return h5open(p,"r") do h
            (M=read(h["M"]), n=read(h["n"]), s=read(h["n_std"]))
        end
    else
        acc = nothing; sacc = nothing; Mref = Float64[]
        for iz in 1:nz
            p = joinpath(P, "$(set)_$(ic)_pp_odetable_f$(ftag(f))_z$(iz).h5"); isfile(p) || return nothing
            h5open(p,"r") do h
                M = read(h["M"]); n = read(h["n"]); sd = read(h["n_std"])
                isempty(Mref) && (Mref = M)
                acc === nothing && (acc = fill(NaN, length(M), nz); sacc = fill(NaN, length(M), nz))
                acc[:, iz] = n[:, 1]; sacc[:, iz] = sd[:, 1]
            end
        end
        return (M=Mref, n=acc, s=sacc)
    end
end

quadfit(x, y) = (A = hcat(ones(length(x)), x, x.^2); A \ y)
evalq(c, xq) = c[1] + c[2]*xq + c[3]*xq^2

results = Dict{Any,Any}()
println("Fitting the barrier height factor f_c to the mass-function RATIO n_NG/n_G.")
println("f_c nodes are discovered per subset from the computed runs.\n")

for set in ("baldi","stahl")
    S = SETS[set]
    zf = h5open(joinpath(T, "frmf_$(set).h5"),"r") do h read(h["z"]) end
    nz = length(zf)
    for m in ("pp_odetable","shoreline_odetable")
        # Discover factors from the GAUSSIAN parts (the denominator must exist at every f_c).
        avail = Set{Float64}([1.00])
        for fn in readdir(PARTS_DIR)
            mm = match(Regex("^$(set)_gaussian_$(m)_f(\\d{3,4})_z\\d+\\.h5\$"), fn)
            mm === nothing || push!(avail, parse(Int, mm.captures[1])/1000)
        end
        fl = sort(collect(avail))
        datG = Dict{Float64,Any}()
        for f in fl
            d = load_method(set, "gaussian", m, f, nz); d === nothing || (datG[f] = d)
        end
        haskey(datG, 1.00) || continue
        fl = sort(collect(keys(datG)))
        length(fl) >= 4 || continue
        M = datG[1.00].M
        dlnM = log(M[end]/M[1])/(length(M)-1); V = S.L^3

        for ic in NG_ICS[set]
            datNG = Dict{Float64,Any}()
            for f in fl
                d = load_method(set, ic, m, f, nz); d === nothing || (datNG[f] = d)
            end
            haskey(datNG, 1.00) || continue
            flNG = sort(collect(keys(datNG)))
            fl = sort(intersect(fl, flNG))
            length(fl) >= 4 || continue

            simNG = h5open(joinpath(T, SIMF[(set,ic)]),"r") do h
                (z=read(h["z"]), n=read(h["n_sim"]), c=read(h["counts_sim"]), seeds=read(h["seeds"]))
            end
            simG = h5open(joinpath(T, SIMF[(set,"gaussian")]),"r") do h
                (z=read(h["z"]), n=read(h["n_sim"]), c=read(h["counts_sim"]), seeds=read(h["seeds"]))
            end
            common = intersect(simNG.seeds, simG.seeds)
            ing = [findfirst(==(s), simNG.seeds) for s in common]
            ig  = [findfirst(==(s), simG.seeds)  for s in common]
            nbox = size(simNG.n, 1)

            for iz in 1:nz
                jn = argmin(abs.(simNG.z .- zf[iz])); jg = argmin(abs.(simG.z .- zf[iz]))
                # simulated ratio per seed, then mean and box-to-box SE
                R_sim = fill(NaN, length(M)); SE_R = fill(NaN, length(M))
                for i in eachindex(M)
                    v = [(ok(simG.n[ig[k],jg,i]) && ok(simNG.n[ing[k],jn,i])) ?
                         simNG.n[ing[k],jn,i]/simG.n[ig[k],jg,i] : NaN for k in eachindex(common)]
                    w = filter(isfinite, v)
                    isempty(w) && continue
                    R_sim[i] = mean(w)
                    length(w) > 1 && (SE_R[i] = std(w)/sqrt(length(w)))
                end
                ctNG  = [sum(simNG.c[:,jn,i]) for i in eachindex(M)]
                ctG   = [sum(simG.c[:,jg,i])  for i in eachindex(M)]
                occNG = [count(ok, simNG.n[:,jn,i]) for i in eachindex(M)]
                occG  = [count(ok, simG.n[:,jg,i])  for i in eachindex(M)]

                good = Int[]
                for i in eachindex(M)
                    ok(R_sim[i]) || continue
                    ctNG[i] >= 100 || continue
                    ctG[i]  >= 100 || continue
                    occNG[i] >= nbox/2 || continue
                    occG[i]  >= nbox/2 || continue
                    M[i] >= MCUT*M[1] || continue
                    nfn = datNG[1.00].n[i,iz]; nfg = datG[1.00].n[i,iz]
                    (ok(nfn) && nfn*V*dlnM*S.nreal >= 50) || continue
                    (ok(nfg) && nfg*V*dlnM*S.nreal >= 50) || continue
                    all(f -> ok(datNG[f].n[i,iz]) && ok(datG[f].n[i,iz]), fl) || continue
                    push!(good, i)
                end
                isempty(good) && continue

                x = log.(fl)
                coefs = [quadfit(x, [log(datNG[f].n[i,iz]) - log(datG[f].n[i,iz]) for f in fl])
                         for i in good]
                interr = [maximum(abs(evalq(coefs[q], x[k]) -
                                (log(datNG[fl[k]].n[good[q],iz]) - log(datG[fl[k]].n[good[q],iz])))
                                for k in eachindex(fl)) for q in eachindex(good)]

                sig = Float64[]
                for (q,i) in enumerate(good)
                    srat = SE_R[i]/R_sim[i]                       # sim ratio SE (relative)
                    spoi = sqrt(1/ctNG[i] + 1/ctG[i])             # sim ratio Poisson
                    nfn = datNG[1.00].n[i,iz]; nfg = datG[1.00].n[i,iz]
                    npoN = 1/sqrt(max(nfn*V*dlnM*S.nreal, 1.0))   # FRMF Poisson, NG
                    npoG = 1/sqrt(max(nfg*V*dlnM*S.nreal, 1.0))   # FRMF Poisson, G
                    sdN = haskey(datNG, 0.90) ? datNG[0.90].s[i,iz] : NaN
                    sdG = haskey(datG,  0.90) ? datG[0.90].s[i,iz]  : NaN
                    sreN = (isfinite(sdN) && nfn > 0) ? sdN/(sqrt(S.nreal)*nfn) : 0.0
                    sreG = (isfinite(sdG) && nfg > 0) ? sdG/(sqrt(S.nreal)*nfg) : 0.0
                    push!(sig, sqrt(srat^2 + spoi^2 + sreN^2 + sreG^2 +
                                    npoN^2 + npoG^2 + interr[q]^2))
                end

                fg = exp.(range(log(fl[1]) - 0.4, log(fl[end]) + 0.2, length=701))
                chi2 = [sum(((evalq(coefs[q], log(f)) - log(R_sim[good[q]]))/sig[q])^2
                            for q in eachindex(good)) for f in fg]
                k = argmin(chi2)
                inb = fl[1] - 1e-9 <= fg[k] <= fl[end] + 1e-9
                results[(set,ic,m,iz)] = (f=fg[k], chi2=chi2[k], dof=length(good),
                                          z=zf[iz], nbin=length(good), fg=fg, c2=chi2,
                                          inbracket=inb, lo=fl[1], hi=fl[end])
            end
        end
    end
end

println("Best-fit f_c per subset (ratio objective)")
@printf("%-7s %-9s %-7s %-6s   %-16s   %-16s\n","set","variant","z","bins","pp f_c (chi2/dof)","shore f_c (chi2/dof)")
for set in ("baldi","stahl")
    zf = h5open(joinpath(T, "frmf_$(set).h5"),"r") do h read(h["z"]) end
    for ic in NG_ICS[set]
        for iz in 1:length(zf)
            a = get(results, (set,ic,"pp_odetable",iz), nothing)
            b = get(results, (set,ic,"shoreline_odetable",iz), nothing)
            (a === nothing && b === nothing) && continue
            fmt(r) = r === nothing ? "-" :
                     @sprintf("%.3f%s (%.1f)", r.f, r.inbracket ? "" : "*", r.chi2/max(r.dof,1))
            @printf("%-7s %-9s %-7.2f %-6d   %-16s   %-16s\n", set, ic, zf[iz],
                    a === nothing ? (b===nothing ? 0 : b.nbin) : a.nbin, fmt(a), fmt(b))
        end
    end
end

println("\nCombined fit (all subsets, summed chi2):")
for m in ("pp_odetable","shoreline_odetable")
    fg = nothing; tot = nothing
    for (k,v) in results
        k[3] == m || continue
        fg === nothing && (fg = v.fg; tot = zeros(length(fg)))
        tot .+= v.c2
    end
    fg === nothing && continue
    k = argmin(tot); dof = sum(v.dof for (kk,v) in results if kk[3]==m)
    @printf("  %-18s global f_c = %.3f   chi2/dof = %.1f   (%d bins)\n", m, fg[k], tot[k]/dof, dof)
    sub = [v.f for (kk,v) in results if kk[3]==m]
    nex = count(!v.inbracket for (kk,v) in results if kk[3]==m)
    nex > 0 && @printf("       NOTE: %d subset minima lie outside the computed f_c range (marked *)\n", nex)
    @printf("       spread across subsets: %.3f - %.3f  (median %.3f)\n",
            minimum(sub), maximum(sub), median(sub))
end
h5open(joinpath(outdir, "fit_fc_ratio.h5"), "w") do h
    for (k,v) in results
        g = create_group(h, "$(k[1])_$(k[2])_$(k[4])_$(replace(k[3], "_odetable" => ""))")
        g["f_grid"] = collect(v.fg); g["chi2"] = v.c2
        at = HDF5.attributes(g); at["method"]=k[3]; at["f_best"]=v.f; at["dof"]=v.dof; at["z"]=v.z
    end
end
println("\nwrote ", joinpath(outdir, "fit_fc_ratio.h5")); println("FIT_RATIO_DONE")
