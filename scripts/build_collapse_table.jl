# scripts/build_collapse_table.jl
# One-time precomputation of the T(u,s) BM96 ellipsoidal-collapse table for
# Method E2/P4 (FRMF_project.md Sec 3.6, Sec 5.5). Bisects the trial trace
# delta over [delta_c, 8*delta_c] at each (u,s) grid point, using the
# EllipsoidalCollapse ODE as the black box; T = Inf where even 8*delta_c does
# not collapse by abar=1.
#
# Usage (from repo root):
#   julia --project=. scripts/build_collapse_table.jl [output.h5]
#   JULIA_NUM_THREADS=32 julia --project=. scripts/build_collapse_table.jl results/collapse_table.h5
#
# Pilot timing (see conversation notes): ~6 ms per grid point (11 ODE calls:
# one 10-step bisection). The suggested 100x200 grid takes ~2 min serial,
# a few seconds across many threads -- cheap enough that this script does not
# need a coarse/fine split; JULIA_NUM_THREADS controls parallelism directly.

using Printf
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outfile = length(ARGS) >= 1 ? ARGS[1] : "results/collapse_table.h5"
mkpath(dirname(outfile))

# Sec 3.6 "Required table coverage": u in [0,4], s in [0,8], suggested 100x200.
const N_U = 100
const N_S = 200
u_grid = collect(range(0.0, 4.0, length=N_U))
s_grid = collect(range(0.0, 8.0, length=N_S))

cosmo = planck2015()

println("=" ^ 60)
println("BM96 ellipsoidal-collapse T(u,s) table build")
println("  u_grid: $N_U points in [0, 4]")
println("  s_grid: $N_S points in [0, 8]")
println("  Julia threads: $(Threads.nthreads())")
println("  output: $outfile")
println("=" ^ 60)

print("Warmup (forces JIT of the ODE solve pipeline) ... ")
flush(stdout)
t_warmup = @elapsed bisect_delta_coll(0.2, 0.3, cosmo, build_growth_spline(cosmo); n_iter=10)
@printf("done [%.2f s]\n\n", t_warmup)

flush(stdout)
t_build = @elapsed T = build_collapse_table(u_grid, s_grid, cosmo)
@printf("Table built in %.2f s\n", t_build)

n_inf = count(isinf, T)
n_total = length(T)
@printf("  T=Inf (never collapses by abar=1, even at 8*delta_c): %d / %d (%.1f%%)\n",
        n_inf, n_total, 100*n_inf/n_total)
@printf("  T range (finite entries): [%.4f, %.4f]\n",
        minimum(T[isfinite.(T)]), maximum(T[isfinite.(T)]))
@printf("  T(0,0) = %.4f (want exactly 1.0: build_collapse_table's default\n", T[1,1])
println("    normalize_spherical=true divides by the table's own raw spherical")
println("    value, removing BM96's ~5% f_r=0.18 freeze-out undershoot -- see")
println("    EllipsoidalCollapse.jl's _T_E2_FIT_COEFFS and build_collapse_table docstrings.")

save_collapse_table(outfile, u_grid, s_grid, T)
println("\nSaved -> $outfile")
