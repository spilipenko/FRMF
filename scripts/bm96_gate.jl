# scripts/bm96_gate.jl
# The S1 acceptance gate for compute_pp_bm96 (PEAKPATCH_BM96_PLAN.md S4): does f(nu) collapse
# across redshift, and is n(M) independent of the number of filter scales?
#
# Geometry N=512, L=100 -- the production box. Chosen because it is the only configuration
# tried in which all THREE adjacent-redshift pairs have a usable nu overlap (nu 2.61-3.20,
# 1.75-2.49, 1.11-1.55), the same overlaps as the Gaussian audit, so the result is directly
# comparable with compute_pp's published numbers. The first attempt used N=256/L=50, where
# only one pair overlaps -- the limit is halo counts at the massive end, i.e. VOLUME, not the
# sigma dynamic range, which is ample even in the small box.
#
# Usage: JULIA_NUM_THREADS=16 julia --project=. scripts/bm96_gate.jl [out.h5]
#   FRMF_GATE_N / FRMF_GATE_L / FRMF_GATE_NREAL / FRMF_GATE_NF override the configuration.

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "bm96_gate.h5")
mkpath(dirname(outfile))

const N_RUN = parse(Int, get(ENV, "FRMF_GATE_N", "512"))
const L_RUN = parse(Float64, get(ENV, "FRMF_GATE_L", "100.0"))
const NREAL = parse(Int, get(ENV, "FRMF_GATE_NREAL", "6"))
const NFS   = [parse(Int, x) for x in split(get(ENV, "FRMF_GATE_NF", "20"), ",")]
const ZS    = [4.99898, 2.99992, 1.49935, 0.0]
const NBINS = 30
# S2: which exclusion variant. :binary = half-exclusion then binary reduction (BM96's adopted
# standard, S4.1.3/Fig. 9d); :full = keep-or-kill (S1, shown to carry its own z dependence);
# :none = no exclusion at all, as an upper bound.
const EXCL  = Symbol(get(ENV, "FRMF_GATE_EXCL", "binary"))
const RMINC = parse(Float64, get(ENV, "FRMF_GATE_RMIN", "0.0"))

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo); rho = rho_bar_m(cosmo)
cell = L_RUN/N_RUN; mcell = rho*cell^3
Mg = mass_from_R.(exp.(range(log(3cell), log(L_RUN/4), length=NBINS)), Ref(cosmo))
dlnM = log(Mg[end]/Mg[1])/(NBINS-1)
edges = vcat(Mg ./ exp(dlnM/2), Mg[end]*exp(dlnM/2))

@printf("BM96 gate: N=%d L=%.0f, %d realizations, filters=%s, exclusion=%s, R_pk_min=%.1f cells\n",
        N_RUN, L_RUN, NREAL, join(NFS, ","), EXCL, RMINC)
@printf("  mass per cell %.3e; 100-cell floor %.3e\n\n", mcell, 100*mcell); flush(stdout)

n_all = fill(NaN, length(NFS), NREAL, length(ZS), NBINS)
c_all = zeros(Int, length(NFS), length(ZS), NBINS)
for (inf, nf) in enumerate(NFS), (iz, z) in enumerate(ZS), r in 1:NREAL
    t = @elapsed o = compute_pp_bm96(N_RUN, L_RUN, z, cosmo; n_filters=nf, Nreal=1, seed=r,
                                     rmax_cells=64, fftw_threads=8,
                                     exclusion=EXCL, R_pk_min_cells=RMINC)
    M = o.catalogs[1].M
    n_all[inf, r, iz, :] = bin_catalog(M, L_RUN^3, Mg)
    for m in M
        i = searchsortedlast(edges, m); 1 <= i <= NBINS && (c_all[inf, iz, i] += 1)
    end
    @printf("  nf=%d r%d z=%.3f  %.0f s  halos=%d\n", nf, r, z, t, length(M)); flush(stdout)
end

ok(x) = isfinite(x) && x > 0
nm(inf, iz) = [ (v = filter(ok, n_all[inf,:,iz,i]); isempty(v) ? NaN : mean(v)) for i in 1:NBINS ]
function fnu(inf, iz; mc=200)
    nu = Float64[]; fv = Float64[]; m = nm(inf, iz)
    for i in 1:NBINS
        (ok(m[i]) && c_all[inf,iz,i] >= mc && Mg[i]/mcell >= 100) || continue
        R = (3Mg[i]/(4pi*rho))^(1/3)
        push!(nu, delta_c(ZS[iz], cosmo)/sigma_R(R, A, cosmo))
        push!(fv, (Mg[i]/rho)*m[i]/abs(sigma_R_deriv_lnM(R, A, cosmo)))
    end
    p = sortperm(nu); (nu[p], fv[p])
end
at(t,x,y) = (t < minimum(x) || t > maximum(x)) ? NaN : begin
    j = clamp(searchsortedlast(x, t), 1, length(x)-1)
    w = (log(t)-log(x[j]))/(log(x[j+1])-log(x[j])); exp(log(y[j])*(1-w)+log(y[j+1])*w) end

println("\n=== GATE 1: f(nu) collapse across redshift (1.000 = redshift-invariant) ===")
println("matched baseline, compute_pp P1 (spherical) same geometry: 0.812 / 0.852 / 0.843")
println("BM96 S1 (full exclusion):                                  0.694 / 0.743 / 0.688\n")
@printf("%-22s %-14s %-12s\n", "pair", "nu overlap", "BM96 S1")
for ip in 1:length(ZS)-1
    x1,y1 = fnu(1, ip); x2,y2 = fnu(1, ip+1)
    if isempty(x1) || isempty(x2); @printf("z=%.2f / z=%.2f     %-14s %-12s\n", ZS[ip],ZS[ip+1],"-","-"); continue; end
    lo = max(minimum(x1), minimum(x2)); hi = min(maximum(x1), maximum(x2))
    if lo < hi
        g = exp.(range(log(lo), log(hi), length=9))
        v = filter(ok, [at(t,x1,y1)/at(t,x2,y2) for t in g])
        @printf("z=%.2f / z=%.2f     %-14s %-12.3f\n", ZS[ip], ZS[ip+1],
                @sprintf("%.2f-%.2f", lo, hi), isempty(v) ? NaN : mean(v))
    else
        @printf("z=%.2f / z=%.2f     %-14s %-12s\n", ZS[ip], ZS[ip+1], "no overlap", "-")
    end
end

if length(NFS) > 1
    println("\n=== GATE 2: n(M) independence of the filter count ===")
    @printf("%-9s %-12s %-8s", "z", "M", "cells")
    for nf in NFS; @printf(" nf=%-9d", nf); end; println()
    for (iz,z) in enumerate(ZS), i in 1:NBINS
        Mg[i]/mcell < 100 && continue
        b = nm(1, iz)[i]; ok(b) || continue
        c_all[1,iz,i] < 200 && continue
        @printf("%-9.3f %-12.3e %-8.0f", z, Mg[i], Mg[i]/mcell)
        for inf in eachindex(NFS)
            v = nm(inf, iz)[i]; @printf(" %-12s", ok(v) ? @sprintf("%.3f", v/b) : "-")
        end
        println()
    end
end

h5open(outfile, "w") do f
    f["M"] = Mg; f["z"] = ZS; f["n"] = n_all; f["counts"] = c_all; f["n_filters"] = NFS
    at_ = HDF5.attributes(f)
    at_["N"] = N_RUN; at_["L"] = L_RUN; at_["nreal"] = NREAL; at_["engine"] = "compute_pp_bm96"; at_["exclusion"] = String(EXCL); at_["R_pk_min_cells"] = RMINC
    at_["dim_order"] = "n[filter_setting, realization, redshift, mass]"
end
println("\nwrote $outfile"); println("GATE_DONE")
