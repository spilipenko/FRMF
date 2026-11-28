# scripts/analyze_bphi.jl
# Reduce the scripts/bphi_scan.jl parts into b_phi = dln n / dln sigma_8.
#
# Desjacques, Jeong & Schmidt 1711.06745 Eq. (1.3): b_phi = 2 dln n / dln A_s = dln n / dln sigma_8
# (sigma_8^2 ~ A_s). Measured as a symmetric difference over the +-dln ladder:
#
#     b_phi(M) = [ln n(+d) - ln n(-d)] / (2 d)
#
# Reference curve. For a universal mass function n ~ nu f(nu) |dln nu/dln M| with nu = delta_c/sigma
# and sigma ~ sigma_8, the amplitude enters only through nu, so
#     b_phi = -dln[nu f(nu)] / dln nu,
# which for Press-Schechter (nu f ~ nu exp(-nu^2/2)) is exactly nu^2 - 1. That is also what
# Eq. (1.5) b_phi = b_1^L delta_c gives with the PS b_1^L = (nu^2-1)/delta_c, so nu^2-1 is the
# consistency-relation prediction, not merely a fitting form.
#
# The grid matches scripts/total_comparison.jl: methods exceedance / shoreline / pp crossed with
# barriers constant / st / diffusing / deformation / esptau / odetable.
#
# Usage: julia --project=. scripts/analyze_bphi.jl

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

# FRMF_BP_OUT overrides the data directory (used to validate the reduction on synthetic pairs).
const OUT     = get(ENV, "FRMF_BP_OUT",
                    joinpath(@__DIR__, "..", "results", "comparison", "bphi"))
const PARTDIR = joinpath(OUT, "parts")
const ZS      = [4.99898, 2.99992, 1.49935, 0.0]
const ICS     = ["gaussian", "p1e4", "m1e4"]
const BARRIERS     = ["constant", "st", "diffusing", "deformation", "esptau", "odetable"]
const METHOD_NAMES = ["exceedance", "shoreline", "pp"]
const COMBOS = [m * "_" * b for m in METHOD_NAMES for b in BARRIERS]
# Extra fc-tagged combos (the fc-scan best fits), matching bphi_scan.jl's EXTRA_COMBOS tags.
const EXTRA_COMBOS = ["pp_odetable_f095", "shoreline_odetable_f060"]
const ALL_COMBOS = vcat(COMBOS, EXTRA_COMBOS)
isfrmf_combo(c) = any(m -> startswith(c, m * "_"), METHOD_NAMES[1:2])
const DMAIN  = 0.05
const L_BOX  = 100.0
# Minimum number of halos (summed over realizations) required in a bin on BOTH sides of the
# ladder. The +-d runs share white noise, so the leading cosmic-variance term cancels in the
# ratio, but the discreteness of the claimed-cell catalogs does not: a bin holding a handful of
# objects gives a ratio dominated by whether one halo crossed a bin edge.
const MINCOUNT = parse(Float64, get(ENV, "FRMF_BP_MINCOUNT", "50"))

dtag(d) = replace(@sprintf("%+.2f", d), "." => "p", "+" => "P", "-" => "M")
partfile(ic, d, combo, iz) =
    joinpath(PARTDIR, "$(ic)_$(dtag(d))_$(combo)_z$(isfrmf_combo(combo) ? 0 : iz).h5")

# n(M) for one (variant, step, combo, redshift index), or nothing if that unit is missing.
function nvec(ic, d, combo, iz)
    f = partfile(ic, d, combo, iz)
    isfile(f) || return nothing
    h5open(f, "r") do h
        n = read(h["n"]); M = read(h["M"])
        col = isfrmf_combo(combo) ? iz : 1
        (M = M, n = Vector{Float64}(n[:, col]))
    end
end

"""b_phi(M) and its validity mask for one (variant, combo, z) at step `d`."""
function bphi(ic, combo, iz, d)
    hi = nvec(ic, +d, combo, iz); lo = nvec(ic, -d, combo, iz)
    (hi === nothing || lo === nothing) && return nothing
    M = hi.M; dlnM = log(M[2]) - log(M[1]); V = L_BOX^3
    b = fill(NaN, length(M))
    for i in eachindex(M)
        nh, nl = hi.n[i], lo.n[i]
        (nh > 0 && nl > 0) || continue
        # Nreal=4 boxes went into each n, so the realized count is 4 V n dlnM.
        min(nh, nl) * V * dlnM * 4 < MINCOUNT && continue
        b[i] = (log(nh) - log(nl)) / (2d)
    end
    (M = M, b = b)
end

# nu^2 - 1 on the same mass grid, at the unperturbed cosmology.
const COSMO = with_pk_table(planck2015(),
                  load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
const A_NORM = normalize_amplitude(COSMO)
function nu2m1(M, z)
    dc = delta_c(z, COSMO)
    [ (dc / sigma_R(R_from_mass(Mi, COSMO), A_NORM, COSMO))^2 - 1 for Mi in M ]
end

# ---------------------------------------------------------------- collect
res = Dict{Tuple{String,String,Int},NamedTuple}()
for ic in ICS, combo in ALL_COMBOS, iz in 1:length(ZS)
    r = bphi(ic, combo, iz, DMAIN)
    r === nothing || (res[(ic, combo, iz)] = r)
end
@printf("collected %d (variant,combo,z) curves\n", length(res))
isempty(res) && error("no parts found under $PARTDIR")

Mgrid = first(values(res)).M

# ---------------------------------------------------------------- write
mkpath(OUT)
h5open(joinpath(OUT, "bphi.h5"), "w") do f
    f["M"] = Mgrid; f["z"] = ZS
    f["method_names"] = METHOD_NAMES; f["barrier_names"] = BARRIERS; f["method_tags"] = COMBOS
    at = HDF5.attributes(f); at["dln_sigma8"] = DMAIN; at["min_count"] = MINCOUNT
    for ((ic, combo, iz), r) in res
        f["$(ic)/$(combo)/z$(iz)"] = r.b
    end
    for iz in 1:length(ZS)
        f["nu2m1/z$(iz)"] = nu2m1(Mgrid, ZS[iz])
    end
end
println("wrote ", joinpath(OUT, "bphi.h5"))

# ---------------------------------------------------------------- summary
# One number per curve: the median of b_phi over the well-sampled bins, plus the median of
# nu^2-1 over the SAME bins so the comparison is like-for-like.
open(joinpath(OUT, "bphi_summary.txt"), "w") do io
    hdr = """
    b_phi = dln n / dln sigma_8, symmetric difference at dln sigma_8 = $(DMAIN)
    N=512, L=100, n_R=30, Nreal=4; bins with < $(Int(MINCOUNT)) halos on either side dropped.
    Reference: nu^2-1, the Press-Schechter / consistency-relation value, median over the same bins.
    Grid: 3 methods (exceedance / shoreline / pp) x 6 barriers
          (constant / st / diffusing / deformation / esptau / odetable).

    WHAT THIS DOES AND DOES NOT TEST. It measures b_phi. It does NOT on its own adjudicate
    1711.06745 Eq. (3.10) (the consistency relation b_phi = b_1^L delta_c holds iff the barrier
    has no explicit sigma_8 dependence), because that needs an INDEPENDENTLY measured Lagrangian
    bias b_1^L. Comparing to nu^2-1 instead assumes the Press-Schechter b_1^L = (nu^2-1)/delta_c,
    so a departure conflates "this method's f(nu) is not PS" with "this method violates the
    relation". Settling Eq. (3.10) requires a separate-universe measurement of b_1^L (the
    response to a long-wavelength density mode), which is a different run.

    Classification. A barrier carrying an EXPLICIT sigma_8 dependence (a cosmological sigma_R,
    not a local field quantity) is expected to violate the relation:
      violate    : st (B_ST depends on sigma_R), diffusing (scatter ~ sqrt(D_B) sigma_R)
      satisfy    : constant, deformation (Sandvik), esptau, odetable
    The esptau barrier B = delta_c/D + beta sqrt(3/2) tau(x) looks explicit, but tau is a LOCAL
    FIELD quantity that scales with the field itself, so in units of sigma_8 it is a constant
    barrier plus an amplitude-independent stochastic term -- hence the "satisfy" assignment.
      exceedance is not a barrier crossing but Press-Schechter on a realized field, so the
      exceedance x constant column is the one method that MUST return nu^2-1; how closely it does
      is the measurement's own validation.

    Scope of the nu^2-1 reference: it assumes a universal f(nu) at the GAUSSIAN cosmology.
    On the p1e4/m1e4 tables it is therefore a fiducial anchor, not a prediction -- a
    non-Gaussian mass function is not universal in nu, and its b_phi is expected to differ.
    """
    println(io, hdr)
    for ic in ICS
        @printf(io, "\n=== %s ===\n", ic)
        @printf(io, "%-22s", "combo")
        for z in ZS; @printf(io, "  %14s", @sprintf("z=%.2f", z)); end
        println(io)
        for combo in ALL_COMBOS
            @printf(io, "%-22s", combo)
            for iz in 1:length(ZS)
                if haskey(res, (ic, combo, iz))
                    r = res[(ic, combo, iz)]; ok = findall(isfinite, r.b)
                    if isempty(ok); @printf(io, "  %14s", "-")
                    else
                        ref = nu2m1(r.M, ZS[iz])[ok]
                        @printf(io, "  %7.2f/%6.2f", median(r.b[ok]), median(ref))
                    end
                else; @printf(io, "  %14s", "."); end
            end
            println(io)
        end
        println(io, "(cells are  measured b_phi / nu^2-1 reference;  '.' = unit missing)")
    end
    # The per-method table above takes each median over that method's OWN well-sampled bins,
    # and methods differ in how far up in mass they reach. Since nu^2-1 climbs steeply with
    # mass, that alone shifts both columns and makes methods not directly comparable to each
    # other. Here every method is restricted to the SAME bins -- those well sampled for every
    # method present at that (variant, z) -- so the spread is physics rather than mask.
    println(io, "\n\n=== restricted to the mass bins common to all combos ===")
    for ic in ICS
        @printf(io, "\n--- %s ---\n", ic)
        @printf(io, "%-22s", "combo")
        for z in ZS; @printf(io, "  %14s", @sprintf("z=%.2f", z)); end
        println(io)
        common = Dict{Int,Vector{Int}}()
        for iz in 1:length(ZS)
            have = [res[(ic, combo, iz)].b for combo in ALL_COMBOS if haskey(res, (ic, combo, iz))]
            common[iz] = isempty(have) ? Int[] :
                [i for i in eachindex(Mgrid) if all(b -> isfinite(b[i]), have)]
        end
        for combo in ALL_COMBOS
            @printf(io, "%-22s", combo)
            for iz in 1:length(ZS)
                ok = common[iz]
                if haskey(res, (ic, combo, iz)) && !isempty(ok)
                    r = res[(ic, combo, iz)]
                    @printf(io, "  %7.2f/%6.2f", median(r.b[ok]), median(nu2m1(r.M, ZS[iz])[ok]))
                else; @printf(io, "  %14s", haskey(res, (ic, combo, iz)) ? "-" : "."); end
            end
            println(io)
        end
        @printf(io, "common bins per z: %s;  M range at z=%.2f: %.2e - %.2e\n",
                join([length(common[iz]) for iz in 1:length(ZS)], ", "), ZS[1],
                isempty(common[1]) ? NaN : Mgrid[minimum(common[1])],
                isempty(common[1]) ? NaN : Mgrid[maximum(common[1])])
    end

    # Cleanest cross-combo, cross-redshift statistic: b_phi in ONE fixed mass bin. Every
    # combo shares the same mass grid, so this needs no interpolation and no mask, and unlike
    # a median over surviving bins it cannot move just because a combo's coverage changed.
    for Mref in (1e11, 1e12)
        iref = argmin(abs.(log.(Mgrid) .- log(Mref)))
        @printf(io, "\n\n=== b_phi in the single bin M = %.2e (nearest grid bin to %.0e) ===\n",
                Mgrid[iref], Mref)
        for ic in ICS
            @printf(io, "\n--- %s ---\n%-22s", ic, "combo")
            for z in ZS; @printf(io, "  %10s", @sprintf("z=%.2f", z)); end
            println(io)
            for combo in ALL_COMBOS
                @printf(io, "%-22s", combo)
                for iz in 1:length(ZS)
                    if haskey(res, (ic, combo, iz)) && isfinite(res[(ic, combo, iz)].b[iref])
                        @printf(io, "  %10.2f", res[(ic, combo, iz)].b[iref])
                    else; @printf(io, "  %10s", haskey(res, (ic, combo, iz)) ? "-" : "."); end
                end
                println(io)
            end
            @printf(io, "%-22s", "nu^2-1")
            for iz in 1:length(ZS); @printf(io, "  %10.2f", nu2m1(Mgrid, ZS[iz])[iref]); end
            println(io)
        end
    end

    # Effective-nu summary. If a combo's response is PS-like up to a rescaling of nu, then
    #     b_phi = a_eff nu^2 - 1,
    # so a_eff = (b_phi+1)/nu^2 should be one number per combo, independent of z and M.
    # a_eff = 1 is Press-Schechter; a_eff = 1/(1+D_B) = 0.707 is the Sheth-Tormen calibration
    # that a diffusing barrier of diffusion coefficient D_B implies.
    #
    # The z=0 column is numerically unstable and should not be weighted: nu^2 ~ 0.33 there, so
    # dividing by it amplifies any small error in b_phi. Read the z = 5, 3, 1.5 columns.
    println(io, "\n\n=== effective-nu summary: a_eff = (b_phi+1)/nu^2 ===")
    for ic in ICS
        @printf(io, "\n--- %s ---\n%-22s", ic, "combo")
        for z in ZS; @printf(io, "  %8s", @sprintf("z=%.2f", z)); end
        @printf(io, "   %9s %8s\n", "z>=1.5", "spread")
        for combo in ALL_COMBOS
            @printf(io, "%-22s", combo); per = Float64[]
            for iz in 1:length(ZS)
                if haskey(res, (ic, combo, iz))
                    r = res[(ic, combo, iz)]; n2 = nu2m1(r.M, ZS[iz]) .+ 1
                    v = [(r.b[i] + 1)/n2[i] for i in eachindex(r.b) if isfinite(r.b[i])]
                    if isempty(v); @printf(io, "  %8s", "-")
                    else
                        @printf(io, "  %8.3f", median(v))
                        ZS[iz] >= 1.0 && push!(per, median(v))
                    end
                else; @printf(io, "  %8s", "."); end
            end
            isempty(per) ? println(io) :
                @printf(io, "   %9.3f %8.3f\n", median(per),
                        length(per) > 1 ? maximum(per) - minimum(per) : NaN)
        end
    end
end
println("wrote ", joinpath(OUT, "bphi_summary.txt"))
print(read(joinpath(OUT, "bphi_summary.txt"), String))
