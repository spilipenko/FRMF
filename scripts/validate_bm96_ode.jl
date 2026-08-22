# scripts/validate_bm96_ode.jl
# BM96 ODE solver validation against SMT (2001) eq. (3), per
# FRMF_project.md Sec 12.6. Run this BEFORE trusting the T(u,s) table built
# by scripts/build_collapse_table.jl for any HMF comparison.
#
# Usage (from repo root):
#   julia --project=. scripts/validate_bm96_ode.jl
#   JULIA_NUM_THREADS=32 julia --project=. scripts/validate_bm96_ode.jl
#
# Reproduces items 1-5 of Sec 12.6's recommended procedure:
#   1. Spherical sanity check (EdS, delta_i=0.04215, z_start=40)
#   2. Grid scan in (e_v,p_v) over SMT's own tested range
#   3. Compare delta_cc^ODE vs delta_cc^SMT (eq. 3)
#   4. Report agreement stats (interpretation is manual: <~10% agreement
#      over this range confirms the solver; see the printed caveats)
#   5. sum_i b_i = 2 unit test (isolates Carlson R_D from the ODE/events)

using Printf, Statistics
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

println("=" ^ 70)
println("BM96 ODE solver validation vs SMT (2001) eq. (3) -- Sec 12.6")
println("  Julia threads: $(Threads.nthreads())")
println("=" ^ 70)

# --- Item 5: sum_i b_i = 2 identity (isolates Carlson R_D) -----------------
println("\n--- Item 5: sum_i b_i(a1,a2,a3) = 2 identity ---")
for (a1,a2,a3) in [(1.0,1.0,1.0), (1.0,0.8,0.5), (2.0,0.3,0.9), (0.2,0.2,0.9), (1.5,1.5,0.1)]
    s = b_axis(a1,a2,a3,1) + b_axis(a1,a2,a3,2) + b_axis(a1,a2,a3,3)
    @printf("  (a1,a2,a3)=(%.2f,%.2f,%.2f): sum b_i = %.12f (want 2)\n", a1,a2,a3,s)
end

# --- Item 1: spherical sanity check -----------------------------------------
# NOTE: an earlier version of FRMF_project.md Sec 12.6 item 1 claimed this
# should reproduce Delta_c=1.686 to sub-percent. That claim was wrong. BM96
# (1996) Appendix A state DIRECTLY: "with f_*=0.18, at which point an
# overdensity of 179 is obtained, the required linear density contrast is
# F(z)=1.61, not 1.69, which translates into a 5% rise in the virialization
# redshift" -- i.e. BM96 themselves report ~5%, not sub-percent. This
# implementation's 1.604 matches BM96's own quoted 1.61 to within 0.4%,
# which is the actual pass criterion below.
println("\n--- Item 1: spherical sanity check (EdS, delta_i=0.04215, z_start=40) ---")
eds = eds_cosmology()
gs_eds = build_growth_spline(eds)
const DELTA_I = 0.04215
const Z_START = 40.0
const F_R = 0.18
const BM96_TARGET = 1.61   # BM96 (1996) App. A's own quoted number for f_r=0.18, NOT 1.686

abar0 = 1.0/(1.0+Z_START)
abar_c_sph = ellipsoid_freeze_abar(0.0, 0.0, DELTA_I, eds, gs_eds;
                                    z_start=Z_START, f_r=F_R, abar_max=1000.0)
delta_cc_sph = DELTA_I * abar_c_sph / abar0
@printf("  abar_c^sph = %.6f\n", abar_c_sph)
@printf("  delta_i * abar_c^sph / abar(t0) = %.6f\n", delta_cc_sph)
@printf("  vs Delta_c=1.686 (naive, WRONG target): %.2f%% off\n", 100*abs(delta_cc_sph-1.686)/1.686)
@printf("  vs BM96's own quoted 1.61 (correct target): %.2f%% off\n", 100*abs(delta_cc_sph-BM96_TARGET)/BM96_TARGET)
if abs(delta_cc_sph-BM96_TARGET)/BM96_TARGET > 0.01
    println("  WARNING: >1% off BM96's own quoted number -- this would indicate")
    println("  an ODE or freeze-out bug. Fix before proceeding to the grid scan.")
end

# --- Items 2-4: grid scan vs SMT eq. (3) ------------------------------------
println("\n--- Items 2-4: grid scan in (e_v,p_v), SMT's own tested range ---")
n_e, n_p = 121, 161
e_grid = range(1e-3, 1.0, length=n_e)
p_grid = range(-1.0, 1.0, length=n_p)

diffs = Float64[]      # delta_cc^ODE - delta_cc^SMT, |p|<=e only, both finite
rels  = Float64[]
core_diffs = Float64[]  # |p| <= 0.5 e ("typical peak" sub-range)
fig1_diffs = Float64[]  # e <= 0.5 (SMT's own Fig. 1 range)
n_in_wedge = 0
n_smt_diverge = 0

t_scan = @elapsed for e in e_grid, p in p_grid
    abs(p) > e && continue
    global n_in_wedge += 1
    abar_c = ellipsoid_freeze_abar(e, p, DELTA_I, eds, gs_eds;
                                    z_start=Z_START, f_r=F_R, abar_max=1000.0)
    if !isfinite(abar_c)
        continue  # ODE never froze within abar_max -- shouldn't happen in this range
    end
    delta_cc_ode = 1.686 * abar_c / abar_c_sph
    delta_cc_smt = smt_delta_cc(e, p)
    if isnan(delta_cc_smt)
        global n_smt_diverge += 1
        continue
    end
    d = delta_cc_ode - delta_cc_smt
    push!(diffs, d)
    push!(rels, d/delta_cc_smt)
    abs(p) <= 0.5*e && push!(core_diffs, d)
    e <= 0.5 && push!(fig1_diffs, d)
end
@printf("  scan time: %.1f s over %d points in the |p|<=e wedge\n", t_scan, n_in_wedge)
@printf("  SMT eq.(3) diverges (no finite root) at %d / %d wedge points\n", n_smt_diverge, n_in_wedge)
@printf("  comparable points (both finite): %d\n", length(diffs))

function report(name, d)
    isempty(d) && (println("  $name: no points"); return)
    @printf("  %-24s n=%-6d max|diff|=%.5f  mean=%.5f  std=%.5f  rms=%.5f\n",
            name, length(d), maximum(abs.(d)), mean(d), std(d), sqrt(mean(d.^2)))
end
println("\n  delta_cc^ODE - delta_cc^SMT (units of delta_c):")
report("all |p|<=e", diffs)
report("core |p|<=0.5e", core_diffs)
report("SMT Fig.1 range e<=0.5", fig1_diffs)

println("\n  relative difference (all |p|<=e):")
@printf("  max|rel|=%.4f  std(rel)=%.4f\n", maximum(abs.(rels)), std(rels))

println("\n--- Interpretation (Sec 12.6 item 4) ---")
println("  Agreement to within SMT's stated ~10% over their own tested range")
println("  (core / Fig.1 subsets above) confirms the ODE implementation.")
println("  Disagreement OUTSIDE these subsets (e.g. e_v > 1, needed for FRMF's")
println("  low-mass cells per Sec 3.6) is expected and informative about SMT")
println("  eq.(3)'s own extrapolation error, not about solver correctness.")
