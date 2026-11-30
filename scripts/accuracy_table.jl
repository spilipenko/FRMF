# scripts/accuracy_table.jl
# Accuracy (deviation from simulation) of each method/barrier combination, for the mass
# function (MF) and for the MF ratio n_NG/n_G, aggregated over all models, redshifts and
# mass bins. Outputs a LaTeX table.
#
# 20 rows:
#   18 = the 3x6 method/barrier grid of scripts/total_comparison.jl, with the ellipsoidal
#        barriers (deformation / ESPtau / ODE table) at f_c = 0.84 in the field-counting
#        methods (exceedance / shoreline) and f_c = 1.0 in peak-patch (the MF-plot convention).
#   +2 = peak-patch + ODE table at f_c = 0.95, and shoreline + ODE table at f_c = 0.60
#        (the ratio-objective / amplitude-objective best fits from the fc scan).
#
# Metric: per-bin symmetric deviation factor (>= 1), pooled over every (set, variant,
# redshift, mass bin) that passes the bin cuts, then summarized as median / max / fail%:
#     factor = 10^|log10(method / sim)| = max(method/sim, sim/method)
# so a factor of 2 means a factor-2 disagreement in EITHER direction (2x too high or 2x too
# low). The simulated ratio is formed PER SEED then averaged (shared seeds cancel large-scale
# modes), as in scripts/plot_total_ratio.jl. "fail%" is the percentage of simulation-good bins
# where the method returns no prediction (NaN / guarded).
#
# Bin cuts (the chi2 selection of scripts/fit_fc.jl, adapted to fixed-factor combos):
#   1. simulated MF finite and positive (NaN-skipping box mean > 0);
#   2. >= 100 simulated halos summed over boxes;
#   3. >= half the boxes occupied;
#   4. M >= 3 M_min (MCUT = 3.0, the N=1024 resolution floor);
#   5. the combo's own FRMF has >= 50 halos (n V dlnM Nreal >= 50).
# For the ratio, cuts 1-3 and 5 are applied to BOTH the NG and Gaussian legs.
#
# Usage: julia --project=. scripts/accuracy_table.jl [outdir]

using HDF5, Printf, Statistics
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

R = joinpath(@__DIR__, "..", "results", "comparison")
const T = joinpath(R, "total")
const P = joinpath(R, "fc_scan", "parts")
outdir = length(ARGS) >= 1 ? ARGS[1] : T
mkpath(outdir)

const MCUT = 3.0
const MINHALO = 100  # minimum simulated halos summed over boxes per bin
const SETS = Dict("baldi"=>(L=100.0, nreal=8,  ics=["gaussian","p1e4","m1e4"]),
                  "stahl"=>(L=500.0, nreal=4, ics=["gaussian","m600"]))
const NG_ICS = Dict("baldi"=>["p1e4","m1e4"], "stahl"=>["m600"])
const SIMF = Dict(
    ("baldi","gaussian")=>"sim_baldi_tab_gaussian.h5",
    ("baldi","p1e4")    =>"sim_baldi_tab_fnl_tanh_p1e4.h5",
    ("baldi","m1e4")    =>"sim_baldi_tab_fnl_tanh_m1e4.h5",
    ("stahl","gaussian")=>"sim_stahl_tab_gaussian.h5",
    ("stahl","m600")    =>"sim_stahl_tab_fnl_step_m600.h5")

ok(x) = isfinite(x) && x > 0
# symmetric deviation factor (>= 1): a value of 2 means a factor-2 disagreement in EITHER
# direction (method 2x too high or 2x too low), so under- and over-prediction are treated alike.
factor(a, b) = max(a/b, b/a)
ftag(f) = @sprintf("%03d", round(Int, 1000f))

# ---- analytic ratio approximations (LV / MVJ / Grossi) ------------------------------------
const COSMO = with_pk_table(planck2015(),
                  load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
const A_NORM = normalize_amplitude(COSMO)

Fk_for(ic) = ic == "p1e4" ? make_fnl_tanh( 1e4,  10.0, COSMO; k0_Mpc=0.05, n_ng=2) :
             ic == "m1e4" ? make_fnl_tanh(-1e4, -10.0, COSMO; k0_Mpc=0.05, n_ng=2) :
                            make_fnl_step(-600.0)

function ana_eval(fn, M, z, Fk)
    v = try fn(M, z, Fk, A_NORM, COSMO) catch; NaN end
    (isfinite(v) && 1e-4 < v < 1e4) ? v : NaN
end
const ANA = [("LV", ratio_lv_running), ("MVJ", ratio_mvj_running),
             ("Grossi", ratio_grossi_running)]

# ---- load the 18 standard combos (frmf_*.h5, already at 0.84 / 1.0) ----------------------
frmf = Dict{String,Any}()
for set in ("baldi","stahl")
    h5open(joinpath(T, "frmf_$(set).h5"), "r") do f
        d = Dict{Any,Any}(:z=>read(f["z"]), :M=>read(f["M"]))
        for ic in read(f["ic_tags"])
            dd = Dict{String,Any}()
            for combo in read(f["method_tags"])
                haskey(f[ic], "n_$combo") && (dd[combo] = read(f[ic]["n_$combo"]))
            end
            d[ic] = dd
        end
        frmf[set] = d
    end
end

# ---- the two special combos from the fc scan ----------------------------------------------
function scan_n(set, ic, method, f, iz)
    if method == "pp_odetable"
        p = joinpath(P, "$(set)_$(ic)_pp_odetable_f$(ftag(f))_z$(iz).h5")
        h5open(p, "r") do h; vec(read(h["n"])) end
    else
        p = joinpath(P, "$(set)_$(ic)_shoreline_odetable_f$(ftag(f))_z0.h5")
        h5open(p, "r") do h; read(h["n"])[:, iz] end
    end
end

# ---- simulation data ----------------------------------------------------------------------
simcache = Dict{Tuple{String,String},Any}()
function simdat(set, ic)
    get!(simcache, (set,ic)) do
        h5open(joinpath(T, SIMF[(set,ic)]), "r") do h
            (M=read(h["M"]), z=read(h["z"]), n=read(h["n_sim"]),
             c=read(h["counts_sim"]), seeds=read(h["seeds"]))
        end
    end
end

# ---- combo spec: (label, kind, arg...) -----------------------------------------------------
#   ("std",  method, barrier)          -> frmf[set][ic]["method_barrier"]
#   ("scan", method, factor)           -> fc_scan part (method in {pp_odetable, shoreline_odetable})
function fr_n(spec, set, ic, iz)
    if spec[1] == "std"
        return frmf[set][ic]["$(spec[2])_$(spec[3])"][:, iz]
    else
        return scan_n(set, ic, spec[2], spec[3], iz)
    end
end

const MLABEL = Dict("exceedance"=>"E", "shoreline"=>"S", "pp"=>"PP")
const BLABEL = Dict("constant"=>"const", "st"=>"ST", "diffusing"=>"diff",
                    "deformation"=>"def", "esptau"=>"ESP",
                    "odetable"=>"ODE")

rows = Tuple{String,Tuple{String,String,Any}}[]
for m in ("exceedance","shoreline","pp"), b in ("constant","st","diffusing",
                                                "deformation","esptau","odetable")
    lab = "$(MLABEL[m]) / $(BLABEL[b])"
    (m != "pp" && b in ("deformation","esptau","odetable")) && (lab *= " (0.84)")
    push!(rows, (lab, ("std", m, b)))
end
push!(rows, ("PP / ODE (0.95)", ("scan", "pp_odetable", 0.95)))
push!(rows, ("S / ODE (0.60)", ("scan", "shoreline_odetable", 0.60)))

# ---- deviation accumulation ---------------------------------------------------------------
function mf_devs(spec)
    devs = Float64[]; nnan = 0; ngood = 0
    for set in ("baldi","stahl")
        S = SETS[set]; M = frmf[set][:M]; zf = frmf[set][:z]
        V = S.L^3; dlnM = log(M[end]/M[1])/(length(M)-1); nz = length(zf)
        for ic in S.ics
            sim = simdat(set, ic)
            for iz in 1:nz
                js = argmin(abs.(sim.z .- zf[iz]))
                fn = fr_n(spec, set, ic, iz)
                nbox = size(sim.n, 1)
                for i in eachindex(M)
                    sm = (v = filter(ok, sim.n[:,js,i]); isempty(v) ? NaN : mean(v))
                    ok(sm) || continue
                    sum(sim.c[:,js,i]) >= MINHALO || continue
                    count(ok, sim.n[:,js,i]) >= nbox/2 || continue
                    M[i] >= MCUT*M[1] || continue
                    ngood += 1
                    ok(fn[i]) || (nnan += 1; continue)
                    fn[i]*V*dlnM*S.nreal >= 50 || continue   # sparse (finite but <50), excluded
                    push!(devs, factor(fn[i], sm))
                end
            end
        end
    end
    (devs, nnan, ngood)
end

function ratio_devs(spec)
    devs = Float64[]; nnan = 0; ngood = 0
    for set in ("baldi","stahl")
        S = SETS[set]; M = frmf[set][:M]; zf = frmf[set][:z]
        V = S.L^3; dlnM = log(M[end]/M[1])/(length(M)-1); nz = length(zf)
        simG = simdat(set, "gaussian")
        for ic in NG_ICS[set]
            simN = simdat(set, ic)
            common = intersect(simN.seeds, simG.seeds)
            ing = [findfirst(==(s), simN.seeds) for s in common]
            ig  = [findfirst(==(s), simG.seeds) for s in common]
            nbox = size(simN.n, 1)
            for iz in 1:nz
                jn = argmin(abs.(simN.z .- zf[iz])); jg = argmin(abs.(simG.z .- zf[iz]))
                fnN = fr_n(spec, set, ic, iz)
                fnG = fr_n(spec, set, "gaussian", iz)
                for i in eachindex(M)
                    # per-seed ratio
                    v = [(ok(simG.n[ig[k],jg,i]) && ok(simN.n[ing[k],jn,i])) ?
                         simN.n[ing[k],jn,i]/simG.n[ig[k],jg,i] : NaN for k in eachindex(common)]
                    w = filter(isfinite, v)
                    isempty(w) && continue
                    Rs = mean(w)
                    # bin cuts (both legs)
                    sum(simN.c[:,jn,i]) >= MINHALO && sum(simG.c[:,jg,i]) >= MINHALO || continue
                    count(ok, simN.n[:,jn,i]) >= nbox/2 && count(ok, simG.n[:,jg,i]) >= nbox/2 || continue
                    M[i] >= MCUT*M[1] || continue
                    ngood += 1
                    (ok(fnN[i]) && ok(fnG[i])) || (nnan += 1; continue)
                    fnN[i]*V*dlnM*S.nreal >= 50 && fnG[i]*V*dlnM*S.nreal >= 50 || continue
                    push!(devs, factor(fnN[i]/fnG[i], Rs))
                end
            end
        end
    end
    (devs, nnan, ngood)
end

# Analytic ratio approximations: same simulation cuts (1-4) as the FRMF ratio, with the
# "FRMF >= 50 halos" cut replaced by a finite-prediction guard (they have no FRMF of their own).
function ana_ratio_devs(fn)
    devs = Float64[]; nnan = 0; ngood = 0
    for set in ("baldi","stahl")
        S = SETS[set]; M = frmf[set][:M]; zf = frmf[set][:z]
        simG = simdat(set, "gaussian")
        for ic in NG_ICS[set]
            simN = simdat(set, ic); Fk = Fk_for(ic)
            common = intersect(simN.seeds, simG.seeds)
            ing = [findfirst(==(s), simN.seeds) for s in common]
            ig  = [findfirst(==(s), simG.seeds) for s in common]
            nbox = size(simN.n, 1)
            for iz in 1:length(zf)
                jn = argmin(abs.(simN.z .- zf[iz])); jg = argmin(abs.(simG.z .- zf[iz]))
                for i in eachindex(M)
                    v = [(ok(simG.n[ig[k],jg,i]) && ok(simN.n[ing[k],jn,i])) ?
                         simN.n[ing[k],jn,i]/simG.n[ig[k],jg,i] : NaN for k in eachindex(common)]
                    w = filter(isfinite, v)
                    isempty(w) && continue
                    Rs = mean(w)
                    sum(simN.c[:,jn,i]) >= MINHALO && sum(simG.c[:,jg,i]) >= MINHALO || continue
                    count(ok, simN.n[:,jn,i]) >= nbox/2 && count(ok, simG.n[:,jg,i]) >= nbox/2 || continue
                    M[i] >= MCUT*M[1] || continue
                    ngood += 1
                    ra = ana_eval(fn, M[i], zf[iz], Fk)
                    ok(ra) || (nnan += 1; continue)
                    push!(devs, factor(ra, Rs))
                end
            end
        end
    end
    (devs, nnan, ngood)
end

# ---- b_phi = dln n / dln sigma_8 (Baldi variants only) -------------------------------------
const BPHI = joinpath(R, "bphi", "bphi.h5")
const SIMBPHI = joinpath(R, "bphi", "sim")
const DLN = 0.05
const MINC = 50   # halos per bin, per ladder side (matches bphi_sim.jl / analyze_bphi.jl)

# map a combo spec to its bphi.h5 combo name
function bphi_combo_name(spec)
    spec[1] == "std" && return "$(spec[2])_$(spec[3])"
    return "$(spec[2])_f$(@sprintf("%03d", round(Int, 100*spec[3])))"
end

# FRMF b_phi and nu^2-1 from bphi.h5 (18 combos + the two fc-tagged extras)
const BP = h5open(BPHI, "r") do f
    z = read(f["z"]); M = read(f["M"])
    nu2m1 = [read(f["nu2m1/z$(iz)"]) for iz in 1:length(z)]
    tags = vcat(read(f["method_tags"]), ["pp_odetable_f095", "shoreline_odetable_f060"])
    b = Dict{Tuple{String,String,Int},Vector{Float64}}()
    for ic in ("gaussian","p1e4","m1e4"), combo in tags, iz in 1:length(z)
        p = "$(ic)/$(combo)/z$(iz)"
        haskey(f, p) && (b[(ic, combo, iz)] = read(f[p]))
    end
    (M=M, z=z, nu2m1=nu2m1, b=b)
end

# simulated b_phi from the sigma_8 ladder (per-seed derivative, then averaged over boxes)
const sim_bphi_cache = Dict{String,Any}()
function sim_bphi(v)
    get!(sim_bphi_cache, v) do
        fm = h5open(joinpath(SIMBPHI, "sim_baldi_tab_fnl_tanh_$(v)_s8M050.h5"),"r") do h
            (M=read(h["M"]), z=read(h["z"]), n=read(h["n_sim"]), c=read(h["counts_sim"]), seeds=read(h["seeds"]))
        end
        fp = h5open(joinpath(SIMBPHI, "sim_baldi_tab_fnl_tanh_$(v)_s8P050.h5"),"r") do h
            (n=read(h["n_sim"]), c=read(h["counts_sim"]), seeds=read(h["seeds"]))
        end
        common = intersect(fm.seeds, fp.seeds)
        im = [findfirst(==(s), fm.seeds) for s in common]
        ip = [findfirst(==(s), fp.seeds) for s in common]
        nz, nM = size(fm.n, 2), size(fm.n, 3)
        b = fill(NaN, nz, nM)
        for iz in 1:nz, iM in 1:nM
            vals = Float64[]
            for (a, c) in zip(im, ip)
                (fm.c[a,iz,iM] >= MINC && fp.c[c,iz,iM] >= MINC) || continue
                (fm.n[a,iz,iM] > 0 && fp.n[c,iz,iM] > 0) || continue
                push!(vals, (log(fp.n[c,iz,iM]) - log(fm.n[a,iz,iM])) / (2DLN))
            end
            isempty(vals) || (b[iz,iM] = mean(vals))
        end
        (z=fm.z, b=b)
    end
end

# b_phi deviation |b_phi_method - b_phi_ref|, ref = nu^2-1 (Gaussian) or the sim ladder (PNG).
function bphi_devs(spec)
    combo = bphi_combo_name(spec)
    devs = Float64[]
    for ic in ("gaussian","p1e4","m1e4")
        sb = ic == "gaussian" ? nothing : sim_bphi(ic)
        for iz in 1:length(BP.z)
            haskey(BP.b, (ic, combo, iz)) || continue
            fr = BP.b[(ic, combo, iz)]
            r = ic == "gaussian" ? BP.nu2m1[iz] : sb.b[argmin(abs.(sb.z .- BP.z[iz])), :]
            for i in eachindex(BP.M)
                (isfinite(r[i]) && isfinite(fr[i])) || continue   # b_phi can be negative
                push!(devs, abs(fr[i] - r[i]))
            end
        end
    end
    devs
end

# ---- PINOCCHIO (catalogue method; Baldi variants only, no b_phi) ---------------------------
const PIN_ICNAME = Dict("gaussian"=>"baldi_tab_gaussian",
                        "p1e4"=>"baldi_tab_fnl_tanh_p1e4",
                        "m1e4"=>"baldi_tab_fnl_tanh_m1e4")
const PIN = h5open(joinpath(T, "pin_mf_tab.h5"), "r") do f
    d = Dict{String,Any}()
    for ic in ("gaussian","p1e4","m1e4")
        d[ic] = (n=read(f[PIN_ICNAME[ic]]["n"]), c=read(f[PIN_ICNAME[ic]]["counts"]))
    end
    (z=read(f["z"]), d=d)
end

function pin_mf_devs()
    devs = Float64[]; nnan = 0; ngood = 0
    M = frmf["baldi"][:M]; zf = frmf["baldi"][:z]
    for ic in ("gaussian","p1e4","m1e4")
        pin = PIN.d[ic]; sim = simdat("baldi", ic)
        nbox = size(sim.n, 1)
        for iz in 1:length(zf)
            js = argmin(abs.(sim.z .- zf[iz]))
            for i in eachindex(M)
                sm = (v = filter(ok, sim.n[:,js,i]); isempty(v) ? NaN : mean(v))
                ok(sm) || continue
                sum(sim.c[:,js,i]) >= MINHALO || continue
                count(ok, sim.n[:,js,i]) >= nbox/2 || continue
                M[i] >= MCUT*M[1] || continue
                ngood += 1
                pm = (v = filter(ok, pin.n[:,iz,i]); isempty(v) ? NaN : mean(v))
                ok(pm) || (nnan += 1; continue)
                sum(pin.c[:,iz,i]) >= 50 || continue
                push!(devs, factor(pm, sm))
            end
        end
    end
    (devs, nnan, ngood)
end

function pin_ratio_devs()
    devs = Float64[]; nnan = 0; ngood = 0
    M = frmf["baldi"][:M]; zf = frmf["baldi"][:z]
    simG = simdat("baldi","gaussian"); pinG = PIN.d["gaussian"]
    nbox = size(simG.n, 1)
    for ic in ("p1e4","m1e4")
        simN = simdat("baldi", ic); pinN = PIN.d[ic]
        common = intersect(simN.seeds, simG.seeds)
        ing = [findfirst(==(s), simN.seeds) for s in common]
        ig  = [findfirst(==(s), simG.seeds) for s in common]
        for iz in 1:length(zf)
            jn = argmin(abs.(simN.z .- zf[iz])); jg = argmin(abs.(simG.z .- zf[iz]))
            for i in eachindex(M)
                v = [(ok(simG.n[ig[k],jg,i]) && ok(simN.n[ing[k],jn,i])) ?
                     simN.n[ing[k],jn,i]/simG.n[ig[k],jg,i] : NaN for k in eachindex(common)]
                w = filter(isfinite, v); isempty(w) && continue
                Rs = mean(w)
                sum(simN.c[:,jn,i]) >= MINHALO && sum(simG.c[:,jg,i]) >= MINHALO || continue
                count(ok, simN.n[:,jn,i]) >= nbox/2 && count(ok, simG.n[:,jg,i]) >= nbox/2 || continue
                M[i] >= MCUT*M[1] || continue
                ngood += 1
                pv = [(ok(pinG.n[k,iz,i]) && ok(pinN.n[k,iz,i])) ?
                      pinN.n[k,iz,i]/pinG.n[k,iz,i] : NaN for k in 1:size(pinN.n,1)]
                pw = filter(isfinite, pv); isempty(pw) && (nnan += 1; continue)
                sum(pinN.c[:,iz,i]) >= 50 && sum(pinG.c[:,iz,i]) >= 50 || continue
                push!(devs, factor(mean(pw), Rs))
            end
        end
    end
    (devs, nnan, ngood)
end

# PINOCCHIO b_phi deviation |b_phi_PIN - b_phi_sim| (N-body sigma_8 ladder as reference)
function pin_bphi_devs()
    devs = Float64[]
    PINB = h5open(joinpath(T, "pin_bphi.h5"), "r") do f
        (M=read(f["M"]), z=read(f["z"]),
         b=Dict("p1e4"=>read(f["bphi_p1e4"]), "m1e4"=>read(f["bphi_m1e4"])))
    end
    for ic in ("p1e4","m1e4")
        sb = sim_bphi(ic); pb = PINB.b[ic]
        for iz in 1:length(PINB.z)
            r = sb.b[argmin(abs.(sb.z .- PINB.z[iz])), :]
            for i in eachindex(PINB.M)
                (isfinite(r[i]) && isfinite(pb[iz,i])) || continue
                push!(devs, abs(pb[iz,i] - r[i]))
            end
        end
    end
    devs
end

# ---- output -------------------------------------------------------------------------------
fmtfac(x) = x < 10   ? @sprintf("%.2f", x) :
            x < 100  ? @sprintf("%.1f", x) :
            x < 1000 ? @sprintf("%.0f", x) :
            (s = @sprintf("%.1e", x);
             s = replace(s, "e+0" => "e"); s = replace(s, "e+" => "e");
             s = replace(s, "e-0" => "e-"); s)
# absolute b_phi deviation (a plain number, not a factor)
fmtabs(x) = x < 1    ? @sprintf("%.2f", x) :
            x < 10   ? @sprintf("%.1f", x) :
            x < 100  ? @sprintf("%.0f", x) :
            (s = @sprintf("%.1e", x);
             s = replace(s, "e+0" => "e"); s = replace(s, "e+" => "e");
             s = replace(s, "e-0" => "e-"); s)
# median / max over valid bins, formatted with `fmt`; "fail" = % of reference-defined bins where
# the method returns no prediction (FRMF: NaN; analytic: NaN/guarded).
function stat3(v, nnan, ngood, fmt)
    med = isempty(v) ? "-" : fmt(median(v))
    mx  = isempty(v) ? "-" : fmt(maximum(v))
    fail = ngood > 0 ? @sprintf("%.0f", 100*nnan/ngood) : "-"
    (med, mx, fail)
end

function emit(io)
    println(io, "\\begin{tabular}{lccc}")
    println(io, "\\hline")
    println(io, "method / barrier & MF & MF ratio & \$b_\\phi\$ \\\\")
    println(io, "                & med / max / fail\\% & med / max / fail\\% & med / max \\\\")
    println(io, "\\hline")
    for (label, spec) in rows
        mdevs, mnn, mng = mf_devs(spec)
        rdevs, rnn, rng = ratio_devs(spec)
        bdevs = bphi_devs(spec)
        mmed, mmx, mfail = stat3(mdevs, mnn, mng, fmtfac)
        rmed, rmx, rfail = stat3(rdevs, rnn, rng, fmtfac)
        bmed = isempty(bdevs) ? "-" : fmtabs(median(bdevs))
        bmx  = isempty(bdevs) ? "-" : fmtabs(maximum(bdevs))
        println(io, "$(label) & $(mmed) / $(mmx) / $(mfail) & $(rmed) / $(rmx) / $(rfail) & $(bmed) / $(bmx) \\\\")
    end
    for (nm, fn) in ANA
        rdevs, rnn, rng = ana_ratio_devs(fn)
        rmed, rmx, rfail = stat3(rdevs, rnn, rng, fmtfac)
        println(io, "$(nm) & -- & $(rmed) / $(rmx) / $(rfail) & -- \\\\")
    end
    pdevs, pnn, png = pin_mf_devs()
    rdevs, rnn, rng = pin_ratio_devs()
    pmed, pmx, pfail = stat3(pdevs, pnn, png, fmtfac)
    rmed, rmx, rfail = stat3(rdevs, rnn, rng, fmtfac)
    bdevs = pin_bphi_devs()
    bmed = isempty(bdevs) ? "-" : fmtabs(median(bdevs))
    bmx  = isempty(bdevs) ? "-" : fmtabs(maximum(bdevs))
    println(io, "PINOCCHIO & $(pmed) / $(pmx) / $(pfail) & $(rmed) / $(rmx) / $(rfail) & $(bmed) / $(bmx) \\\\")
    println(io, "\\hline")
    println(io, "\\end{tabular}")
end

emit(stdout)
println()
open(joinpath(outdir, "accuracy_table.tex"), "w") do io; emit(io); end

# report the denominators (method-independent) for the "fail%" column
_, _, mng = mf_devs(("std", "exceedance", "constant"))
_, _, rng = ratio_devs(("std", "exceedance", "constant"))
println("simulation-good bins: MF = $(mng),  MF ratio = $(rng)")
println("wrote ", joinpath(outdir, "accuracy_table.tex"))
println("TABLE_DONE")
