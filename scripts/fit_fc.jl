# scripts/fit_fc.jl
# Find the barrier height factor f_c that best reproduces the simulated mass-function AMPLITUDE,
# for pp x odetable and shoreline x odetable, over every simulation variant and redshift.
#
# Metric (log space, because the mass function spans decades and the errors are multiplicative):
#     r_i(f_c) = ln( n_method,i(f_c) / n_sim,i )
#     chi2(f_c) = sum_i r_i^2 / sigma_i^2
#     sigma_i^2 = (sigma_sim,i/n_sim,i)^2 + (sigma_FRMF,i/n_FRMF,i)^2
# simulation term = box-to-box standard error and Poisson 1/sqrt(N_halos) in quadrature;
# FRMF term = realization scatter n_std/(sqrt(Nreal)*n) and its own Poisson in quadrature.
#
# No ad-hoc redshift weighting: plain inverse-variance chi2 already weights each bin by its
# response to f_c, so bins that barely respond cannot pull the fit. Measured from the
# shoreline x odetable f=1.0/f=0.84 pair, Baldi z=0 holds the most bins (20) but 0.3% of the
# constraining power.
#
# Bin cuts, so sparse bins cannot dominate:
#   N_sim >= 100 halos (summed over boxes), N_FRMF >= 50 (summed over realizations),
#   M >= 3*M_min (the resolution floor measured in the N=1024 test), and at least half the
#   boxes occupied so a NaN-skipping mean is not biased high.
#
# ln n is interpolated quadratically in ln f_c from the four computed factors, then chi2 is
# minimised on a fine grid. The formal error on f_c is meaningless here -- bins are correlated
# (peak-patch masses are quantised by the filter grid) and chi2/dof >> 1 -- so the quoted
# uncertainty is the SPREAD of best-fit f_c across subsets, which also answers the real
# question: does one f_c work at every redshift?
#
# Usage: julia --project=. scripts/fit_fc.jl [outdir]

using HDF5, Printf, Statistics, LinearAlgebra

R  = joinpath(@__DIR__, "..", "results", "comparison")
const PARTS_DIR = joinpath(R, "fc_scan", "parts")
T  = joinpath(R, "total"); P = joinpath(R, "fc_scan", "parts"); TP = joinpath(T, "parts")
outdir = length(ARGS) >= 1 ? ARGS[1] : joinpath(R, "fc_scan")
mkpath(outdir)

const FACTORS = [0.80, 0.90, 1.00, 1.10]
# Resolution floor, in units of the grid's own M_min. 3.0 is where the N=1024 test found N=512
# converged to 2-4%; it is tunable because at L=500 that cut removes every z>=3 bin (M_min there
# is already 9.3e12 and the z=3 mass function barely reaches 3x it).
const MCUT = parse(Float64, get(ENV, "FRMF_FIT_MCUT", "3.0"))
# shoreline x odetable also has a genuine f=0.84 run (formerly the E2mod column of the main
# comparison, now stored as shoreline_odetable_f840 in parts/). Folding it in costs nothing and
# tightens the interpolation exactly where the minimum is expected.
const EXTRA_E2 = 0.84
const SIMF = Dict(("baldi","gaussian")=>"sim_baldi_tab_gaussian.h5",
                  ("baldi","p1e4")=>"sim_baldi_tab_fnl_tanh_p1e4.h5",
                  ("baldi","m1e4")=>"sim_baldi_tab_fnl_tanh_m1e4.h5",
                  ("stahl","gaussian")=>"sim_stahl_tab_gaussian.h5",
                  ("stahl","m600")=>"sim_stahl_tab_fnl_step_m600.h5")
const SETS = Dict("baldi"=>(L=100.0, nreal=8, ics=["gaussian","p1e4","m1e4"]),
                  "stahl"=>(L=500.0, nreal=4, ics=["gaussian","m600"]))
ftag(f) = @sprintf("%03d", round(Int, 1000f))
ok(x) = isfinite(x) && x > 0

# f_c = 1.00 comes from the main comparison; the other factors from the scan.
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
    if m == "shoreline_odetable" && f == EXTRA_E2
        # The f=0.84 node was reused from the old main comparison and carries no n_std column.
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

# quadratic least squares of y on x (= ln f_c), evaluated at xq
function quadfit(x, y)
    A = hcat(ones(length(x)), x, x.^2)
    A \ y
end
evalq(c, xq) = c[1] + c[2]*xq + c[3]*xq^2

results = Dict{Any,Any}()
println("Fitting the barrier height factor f_c to the mass-function amplitude.")
println("f_c nodes are discovered per subset from the computed runs.\n")

for set in ("baldi","stahl"), ic in SETS[set].ics
    S = SETS[set]
    sim = h5open(joinpath(T, SIMF[(set,ic)]),"r") do h
        (M=read(h["M"]), z=read(h["z"]), n=read(h["n_sim"]), c=read(h["counts_sim"]))
    end
    zf = h5open(joinpath(T, "frmf_$(set).h5"),"r") do h read(h["z"]) end
    nz = length(zf)
    for m in ("pp_odetable","shoreline_odetable")
        # Discover every factor actually present for this (set, ic, method) rather than
        # assuming a fixed list: refinement passes add factors near the located minimum, and
        # the fit should use them without being edited.
        avail = Set{Float64}([1.00])
        for fn in readdir(PARTS_DIR)
            mm = match(Regex("^$(set)_$(ic)_$(m)_f(\\d{3,4})_z\\d+\\.h5\$"), fn)
            mm === nothing || push!(avail, parse(Int, mm.captures[1])/1000)
        end
        fl = sort(collect(avail))
        dat = Dict{Float64,Any}()
        for f in fl
            d = load_method(set, ic, m, f, nz); d === nothing || (dat[f] = d)
        end
        haskey(dat, 1.00) || continue
        fl = sort(collect(keys(dat)))
        length(fl) >= 4 || continue
        M = dat[1.00].M
        dlnM = log(M[end]/M[1])/(length(M)-1); V = S.L^3
        for iz in 1:nz
            js = argmin(abs.(sim.z .- zf[iz]))
            sm = [(v=filter(ok, sim.n[:,js,i]); isempty(v) ? NaN : mean(v)) for i in eachindex(M)]
            se = [(v=filter(ok, sim.n[:,js,i]); length(v)>1 ? std(v)/sqrt(length(v)) : NaN)
                  for i in eachindex(M)]
            occ = [count(ok, sim.n[:,js,i]) for i in eachindex(M)]
            ct  = [sum(sim.c[:,js,i]) for i in eachindex(M)]
            nbox = size(sim.n, 1)
            good = Int[]
            for i in eachindex(M)
                ok(sm[i]) || continue
                ct[i] >= 100 || continue
                occ[i] >= nbox/2 || continue
                M[i] >= MCUT*M[1] || continue
                nf = dat[1.00].n[i, iz]
                (ok(nf) && nf*V*dlnM*S.nreal >= 50) || continue
                all(f -> ok(dat[f].n[i, iz]), fl) || continue
                push!(good, i)
            end
            isempty(good) && continue
            x = log.(fl)
            coefs = [quadfit(x, [log(dat[f].n[i,iz]) for f in fl]) for i in good]
            # 2. interpolation error, measured by how well the quadratic reproduces its own
            # nodes. Validated independently against the real f=0.84 shoreline x odetable runs:
            # ~2% at z=3, <0.7% at z<=1.5. Folded into sigma so the fit is not told the model is
            # exact.
            interr = [maximum(abs(evalq(coefs[q], x[k]) - log(dat[fl[k]].n[good[q],iz]))
                              for k in eachindex(fl)) for q in eachindex(good)]
            # sigma_ln per bin
            sig = Float64[]
            for (q,i) in enumerate(good)
                ssim = sqrt((se[i]/sm[i])^2 + 1/ct[i])
                nf = dat[1.00].n[i,iz]
                npo = 1/sqrt(max(nf*V*dlnM*S.nreal, 1.0))
                sd = dat[0.90].s[i,iz]           # realization scatter, from a scanned factor
                sre = (isfinite(sd) && nf > 0) ? sd/(sqrt(S.nreal)*nf) : 0.0
                push!(sig, sqrt(ssim^2 + npo^2 + sre^2 + interr[q]^2))
            end
            fg = exp.(range(log(fl[1]) - 0.4, log(fl[end]) + 0.2, length=701))
            chi2 = [sum(((evalq(coefs[q], log(f)) - log(sm[good[q]]))/sig[q])^2
                        for q in eachindex(good)) for f in fg]
            k = argmin(chi2)
            inb = fl[1] - 1e-9 <= fg[k] <= fl[end] + 1e-9    # inside the COMPUTED bracket?
            results[(set,ic,m,iz)] = (f=fg[k], chi2=chi2[k], dof=length(good),
                                      z=zf[iz], nbin=length(good), fg=fg, c2=chi2,
                                      inbracket=inb, lo=fl[1], hi=fl[end])
        end
    end
end

println("Best-fit f_c per subset (amplitude objective)")
@printf("%-7s %-9s %-7s %-6s   %-16s   %-16s\n","set","variant","z","bins","pp f_c (chi2/dof)","shore f_c (chi2/dof)")
for set in ("baldi","stahl"), ic in SETS[set].ics
    zf = h5open(joinpath(T, "frmf_$(set).h5"),"r") do h read(h["z"]) end
    for iz in 1:length(zf)
        a = get(results, (set,ic,"pp_odetable",iz), nothing); b = get(results, (set,ic,"shoreline_odetable",iz), nothing)
        (a === nothing && b === nothing) && continue
        # a minimum outside the computed factors is extrapolated, and is marked, not quoted
        fmt(r) = r === nothing ? "-" :
                 @sprintf("%.3f%s (%.1f)", r.f, r.inbracket ? "" : "*", r.chi2/max(r.dof,1))
        @printf("%-7s %-9s %-7.2f %-6d   %-16s   %-16s\n", set, ic, zf[iz],
                a === nothing ? (b===nothing ? 0 : b.nbin) : a.nbin, fmt(a), fmt(b))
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
h5open(joinpath(outdir, "fit_fc.h5"), "w") do h
    for (k,v) in results
        # group name = set_ic_iz_<method>, with the method reduced to its method component
        # (the barrier is always odetable in this scan) so it carries no underscore; the full
        # "method_barrier" tag is stored as an attribute.
        g = create_group(h, "$(k[1])_$(k[2])_$(k[4])_$(replace(k[3], "_odetable" => ""))")
        g["f_grid"] = collect(v.fg); g["chi2"] = v.c2
        at = HDF5.attributes(g); at["method"]=k[3]; at["f_best"]=v.f; at["dof"]=v.dof; at["z"]=v.z
    end
end
println("\nwrote ", joinpath(outdir, "fit_fc.h5")); println("FIT_DONE")
