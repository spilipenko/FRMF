module EllipsoidalCollapse

using OrdinaryDiffEq
using HDF5: h5open, attributes, File, Group
using ..Cosmology: CosmologyParams, planck2015
using ..GrowthFactor: growth_factor

export ellipsoid_freeze_abar, ev_pv_from_grid, table_trial_collapsed, bisect_delta_coll,
       shape_delta_coll,
       build_collapse_table, save_collapse_table, load_collapse_table,
       CubicSpline, build_growth_spline,
       eds_cosmology, ellipsoid_delta_cc_ode, smt_delta_cc, sandvik_delta_cc,
       carlson_rd, b_axis, t_e2_fit, t_e2_fit_delta_cc

# `terminate!` is not re-exported from the top-level OrdinaryDiffEq package in
# this version; access it through the SciMLBase submodule it forwards to.
const terminate! = OrdinaryDiffEq.SciMLBase.terminate!

"""
BM96 ellipsoidal-collapse ODE (Bond & Myers 1996, Appendix A), implementing
FRMF_project.md Sec 3.6. Builds the T(u,s) collapse-threshold table used by
`ODETableBarrier` (§5.7) and validates the ODE against SMT (2001) eq. (3)
per Sec 12.6.

**Two trial-trace conventions -- do not conflate them.** The low-level
integrator [`ellipsoid_freeze_abar`](@ref) takes `Fpk0`, the ACTUAL trace at
the starting redshift `z_start` (t0), with no scaling applied. The two public
wrapper functions each interpret their input differently, matching Sec 3.6
and Sec 12.6's respective, deliberately different, conventions:

  - [`table_trial_collapsed`](@ref) (Sec 5.5 table build): `delta_trial` is
    the trace LINEARLY EXTRAPOLATED TO abar=1 (the "trial delta" bisected
    over `[delta_c, 8*delta_c]`); internally `Fpk0 = delta_trial *
    growth_factor(z_start, cosmo)`.
  - [`ellipsoid_delta_cc_ode`](@ref) (Sec 12.6 validation): `delta_i` is the
    ACTUAL trace at t0 (e.g. SMT's own `delta_i=0.04215`), passed straight
    through as `Fpk0` with no scaling; the output is separately extrapolated
    per Sec 12.6's own formula.

Conflating these silently gives a self-consistent-looking but wrong table
(caught during pilot testing -- see FRMF_project.md Sec 3.6 for the derivation
of why the two conventions differ).
"""
EllipsoidalCollapse

# ---------------------------------------------------------------------------
# Carlson's R_D (duplication algorithm; Carlson 1994; BM96 eq. A6).
# Simple/safe variant: iterate the duplication step until x,y,z are
# numerically equal, then use the exact leading term R_D(a,a,a) = a^-1.5.
# This skips Carlson's higher-order Taylor tail (avoids hand-transcribing its
# fiddly coefficients incorrectly); the extra iterations cost ~microseconds,
# negligible next to one ODE integration.
# ---------------------------------------------------------------------------

"""
    carlson_rd(x, y, z) -> Float64

Carlson's degenerate elliptic integral R_D(x,y,z) (BM96 eq. A6), via the
duplication algorithm.
"""
function carlson_rd(x::Float64, y::Float64, z::Float64)
    xt, yt, zt = x, y, z
    fac = 1.0
    acc = 0.0
    for _ in 1:60
        rx, ry, rz = sqrt(xt), sqrt(yt), sqrt(zt)
        lam = rx*ry + ry*rz + rz*rx
        acc += fac / (rz * (zt + lam))
        fac /= 4.0
        xt = (xt + lam) / 4.0
        yt = (yt + lam) / 4.0
        zt = (zt + lam) / 4.0
        avg = (xt + yt + 3zt) / 5.0
        if avg > 0 && max(abs(xt-avg), abs(yt-avg), abs(zt-avg)) < 1e-13*avg
            return 3*acc + fac / avg^1.5
        end
    end
    avg = (xt + yt + zt) / 3.0
    return 3*acc + fac / avg^1.5
end

"""
    b_axis(a1, a2, a3, which) -> Float64

Ellipsoid self-energy integral b_i(t) for axis `which` in 1:3 (BM96 eq. A6),
via Carlson's R_D: b_j = (2/3) a1 a2 a3 R_D(a_k^2, a_l^2, a_j^2), {j,k,l}={1,2,3}.
Satisfies sum_i b_i = 2 exactly for any (a1,a2,a3) -- see the unit test in
test/runtests.jl (Sec 3.6, Sec 12.6 item 5).
"""
b_axis(a1,a2,a3,which) =
    which == 1 ? (2/3)*a1*a2*a3*carlson_rd(a2^2, a3^2, a1^2) :
    which == 2 ? (2/3)*a1*a2*a3*carlson_rd(a1^2, a3^2, a2^2) :
                 (2/3)*a1*a2*a3*carlson_rd(a1^2, a2^2, a3^2)

# ---------------------------------------------------------------------------
# Growth-factor spline: y=ln D(a) vs x=ln a, hand-rolled natural cubic spline
# (no Interpolations.jl dependency -- consistent with this project's existing
# preference for small hand-rolled numerics, e.g. GridField's Cardano solver).
# One CubicSpline gives both D(a) and dlnD/dlna, needed at every ODE step for
# the external-tide term (Sec 3.6).
# ---------------------------------------------------------------------------

struct CubicSpline
    x::Vector{Float64}; y::Vector{Float64}; m::Vector{Float64}
end

"""
    cubic_spline(x, y) -> CubicSpline

Natural cubic spline (zero second derivative at both endpoints) through
knots (x,y), via the standard tridiagonal (Thomas algorithm) solve for
second derivatives.
"""
function cubic_spline(x::Vector{Float64}, y::Vector{Float64})
    n = length(x)
    h = diff(x)
    a = zeros(n); b = zeros(n); c = zeros(n); d = zeros(n)
    b[1] = 1.0; b[n] = 1.0
    for i in 2:n-1
        a[i] = h[i-1]; b[i] = 2*(h[i-1]+h[i]); c[i] = h[i]
        d[i] = 6*((y[i+1]-y[i])/h[i] - (y[i]-y[i-1])/h[i-1])
    end
    cp = zeros(n); dp = zeros(n)
    cp[1] = c[1]/b[1]; dp[1] = d[1]/b[1]
    for i in 2:n
        denom = b[i] - a[i]*cp[i-1]
        cp[i] = i < n ? c[i]/denom : 0.0
        dp[i] = (d[i]-a[i]*dp[i-1])/denom
    end
    m = zeros(n)
    m[n] = dp[n]
    for i in n-1:-1:1
        m[i] = dp[i] - cp[i]*m[i+1]
    end
    CubicSpline(x,y,m)
end

"""
    spline_eval(s, xq) -> (y, dydx)

Evaluate the cubic spline and its first derivative at `xq`.
"""
function spline_eval(s::CubicSpline, xq::Float64)
    n = length(s.x)
    i = clamp(searchsortedlast(s.x, xq), 1, n-1)
    h = s.x[i+1]-s.x[i]
    t = (xq - s.x[i])/h
    yv = s.y[i]*(1-t) + s.y[i+1]*t +
         ((t^3-t)*s.m[i+1] + ((1-t)^3-(1-t))*s.m[i]) * h^2/6
    dydx = (s.y[i+1]-s.y[i])/h + h/6*((3t^2-1)*s.m[i+1] - (3*(1-t)^2-1)*s.m[i])
    return yv, dydx
end

"""
    build_growth_spline(cosmo; amin=1e-4, amax=4.0, n=400) -> CubicSpline

Spline of ln(D(a)) vs ln(a), built once per cosmology by sampling
`GrowthFactor.growth_factor` (which itself does a quadgk integral) at `n`
log-spaced points. `spline_eval` on the result gives both ln D and its
derivative dlnD/dlna directly (dy/dx of a ln-ln spline). Reused across every
ODE step of every integration for a given cosmology (rebuilding per step
would dominate the cost -- ~1.2s to build once vs ~0.6ms per full ODE
integration).
"""
function build_growth_spline(cosmo::CosmologyParams; amin=1e-4, amax=4.0, n=400)
    lna_grid = collect(range(log(amin), log(amax), length=n))
    lnD_grid = [log(growth_factor(exp(-lna)-1.0, cosmo)) for lna in lna_grid]
    return cubic_spline(lna_grid, lnD_grid)
end

# ---------------------------------------------------------------------------
# 7-ODE right-hand side (Sec 3.6). State u = [abar, a1,v1, a2,v2, a3,v3].
# BM96 numbering: axis 1 = smallest eigenvalue lambda1 (freezes LAST =
# virialization / the collapse indicator). H0=1 units throughout.
# ---------------------------------------------------------------------------

mutable struct Params
    cosmo::CosmologyParams
    gs::CubicSpline
    lam0p::NTuple{3,Float64}   # traceless part of initial eigenvalues: lam_vi(t0) - Fpk0/3
    lnD0::Float64
    frozen::Vector{Bool}
    abar_freeze::Vector{Float64}
    fr::Float64
    abar_cap::Float64
end

function ellipsoid_rhs!(du, u, p::Params, t)
    abar, a1, v1, a2, v2, a3, v3 = u
    Om = p.cosmo.Omega_m
    OL = 1.0 - Om

    du[1] = abar * sqrt(Om/abar^3 + OL)

    a = (a1, a2, a3); v = (v1, v2, v3)
    delta_nr = abar^3 / (a1*a2*a3) - 1.0
    lnD, _ = spline_eval(p.gs, log(abar))
    Dratio = exp(lnD - p.lnD0)

    bp = (b_axis(a1,a2,a3,1)-2/3, b_axis(a1,a2,a3,2)-2/3, b_axis(a1,a2,a3,3)-2/3)

    for i in 1:3
        if p.frozen[i]
            du[2i] = 0.0
            du[2i+1] = 0.0
        else
            lam_ext = p.lam0p[i] * Dratio
            acc = OL*a[i] - (3*Om)/(2*abar^3) * a[i] *
                  (1/3 + delta_nr/3 + bp[i]/2*delta_nr + lam_ext)
            du[2i] = v[i]
            du[2i+1] = acc
        end
    end
end

"""
    ellipsoid_freeze_abar(e_v, p_v, Fpk0, cosmo, gs; z_start=40.0, f_r=0.18, abar_max=1000.0, tspan_max=200.0) -> Float64

Low-level standalone entry point (Sec 3.6). Integrates the 7-ODE ellipsoidal
collapse system for shape `(e_v, p_v)` starting from Zel'dovich linear-regime
initial conditions at `z_start`, with `Fpk0` the ACTUAL initial trace
(F_pk(t0)) -- not extrapolated to abar=1; see the module docstring for why
this differs from [`table_trial_collapsed`](@ref)'s convention.

Each axis freezes (holds `a_i` fixed) once `dot(a_i)<0` and `a_i <= f_r*abar`
(Sec 3.6 "Freeze-out and the virialization criterion"). Integration stops
when axis 1 (smallest eigenvalue, BM96 numbering, last to freeze) freezes, or
when `abar` reaches `abar_max`, or when the integration time reaches
`tspan_max` (in `H0^-1` units) -- whichever comes first.

**`tspan_max` matters, and silently truncating it gives wrong-looking `NaN`s
that are easy to mistake for "outside the physical wedge."** For EdS
(`cosmo.Omega_m=1`), `abar(t)=(abar0^1.5+1.5t)^(2/3)`, so `tspan_max=200`
only reaches `abar~40` -- generous for `abar_max<=1` (ODE-table building)
but shapes near the true critical threshold take arbitrarily long to freeze
("critical slowing down"; no finite `tspan_max` resolves that limit) and can
still be cut off here even for legitimate, non-extreme `(e_v,p_v)` in the
`|p_v|<=e_v` wedge. Increase `tspan_max` for large `abar_max` scans (e.g. the
Sec 12.6 SMT-eq.(3) comparison) rather than assuming a `NaN` means "does not
collapse."

Returns the value of `abar` at which axis 1 froze, or `NaN` if it had not
frozen by `abar_max` or `tspan_max`.
"""
function ellipsoid_freeze_abar(e_v, p_v, Fpk0, cosmo::CosmologyParams, gs::CubicSpline;
                                z_start=40.0, f_r=0.18, abar_max=1000.0, tspan_max=200.0)
    abar0 = 1.0/(1.0+z_start)
    lam3 = Fpk0/3*(1+3e_v+p_v)
    lam2 = Fpk0/3*(1-2p_v)
    lam1 = Fpk0/3*(1-3e_v+p_v)
    lam = (lam1, lam2, lam3)
    lam0p = ntuple(i -> lam[i]-Fpk0/3, 3)

    lnD0, dlnDdlna0 = spline_eval(gs, log(abar0))
    Ht0 = sqrt(cosmo.Omega_m/abar0^3 + (1-cosmo.Omega_m))
    HD0 = Ht0*dlnDdlna0

    a_ic = ntuple(i -> abar0*(1-lam[i]), 3)
    v_ic = ntuple(i -> Ht0*a_ic[i] - abar0*HD0*lam[i], 3)

    u0 = zeros(7)
    u0[1] = abar0
    for i in 1:3
        u0[2i] = a_ic[i]; u0[2i+1] = v_ic[i]
    end

    p = Params(cosmo, gs, lam0p, lnD0, falses(3), fill(NaN,3), f_r, abar_max)

    function cond(out, u, t, integrator)
        abar = u[1]
        for i in 1:3
            out[i] = integrator.p.frozen[i] ? 1.0 : (u[2i] - integrator.p.fr*abar)
        end
        out[4] = abar - integrator.p.abar_cap
    end
    # This OrdinaryDiffEq version calls affect! once with a length-4 status
    # vector (0/+1/-1 per condition -- upcrossing/downcrossing), not a single
    # scalar event index, so multiple simultaneous freeze events are handled
    # in one call.
    function aff!(integrator, event_idx)
        for idx in 1:3
            if event_idx[idx] != 0 && !integrator.p.frozen[idx]
                integrator.p.frozen[idx] = true
                integrator.p.abar_freeze[idx] = integrator.u[1]
                integrator.u[2idx+1] = 0.0
            end
        end
        if event_idx[4] != 0 || all(integrator.p.frozen)
            terminate!(integrator)
        end
    end
    cb = VectorContinuousCallback(cond, aff!, 4)

    tspan = (0.0, Float64(tspan_max))
    prob = ODEProblem(ellipsoid_rhs!, u0, tspan, p)
    sol = solve(prob, Tsit5(); callback=cb, reltol=1e-8, abstol=1e-10,
                dtmax=0.05, save_everystep=false, maxiters=10^6)

    return p.frozen[1] ? p.abar_freeze[1] : NaN
end

# ---------------------------------------------------------------------------
# Table-mode wrapper (ODE-table precompute)
# ---------------------------------------------------------------------------

"""
    ev_pv_from_grid(u, s, delta_trial, delta_c=1.686) -> (e_v, p_v)

Shape recovery at a T(u,s) table grid point and trial trace (Sec 3.6
"Eigenvalue recovery at a table grid point and trial trace"). `e_v, p_v` are
scale-invariant (ratios of v,w to delta_trial), independent of whether
`delta_trial` is interpreted as extrapolated-to-today or an actual t0 value.
"""
ev_pv_from_grid(u, s, delta_trial, delta_c=1.686) =
    ((u+s)*delta_c/(4*delta_trial), (s-3u)*delta_c/(4*delta_trial))

"""
    table_trial_collapsed(u, s, delta_trial, cosmo, gs; z_start=40.0, f_r=0.18) -> (Bool, Float64)

One bisection trial for the T(u,s) table (ODE-table precompute,
step 2). `delta_trial` is the trace LINEARLY EXTRAPOLATED TO abar=1 (see
module docstring); `Fpk0 = delta_trial * growth_factor(z_start, cosmo)` is
the actual initial trace fed to the ODE. Returns whether axis 1 has frozen
by abar=1, and the freeze abar (NaN if not collapsed).
"""
function table_trial_collapsed(u, s, delta_trial, cosmo::CosmologyParams, gs::CubicSpline;
                                z_start=40.0, f_r=0.18)
    e_v, p_v = ev_pv_from_grid(u, s, delta_trial)
    Fpk0 = delta_trial * growth_factor(z_start, cosmo)
    abar_c = ellipsoid_freeze_abar(e_v, p_v, Fpk0, cosmo, gs;
                                    z_start=z_start, f_r=f_r, abar_max=1.0)
    return isfinite(abar_c), abar_c
end

"""
    bisect_delta_coll(u, s, cosmo, gs; delta_lo=1.686, delta_hi=8*1.686, n_iter=10, max_expand=30) -> Float64

Bisect on the trial trace delta to find delta_coll(u,s), the smallest delta
for which axis 1 has frozen by abar=1 (ODE-table precompute, step 2).
Returns `Inf` if even `delta_hi` does not collapse by abar=1 (marked `T=Inf`
in the table -- Sec 3.6 "Required table coverage").

**`delta_lo` is not a safe lower bracket bound and must be verified, not
assumed.** BM96 (1996) Appendix A report that the f_r freeze-out
approximation gives a collapse threshold a few percent BELOW the naive
delta_c=1.686 (their own quoted example: f_r=0.18 gives a linear threshold
of 1.61, not 1.69 -- "a 5% rise in the virialization redshift"). This
implementation reproduces that number closely (1.604 for the equivalent EdS
setup) and confirms the effect: delta_c=1.686 itself is typically ALREADY
inside the collapsed region for the spherical point, so bisecting
`[delta_c, 8*delta_c]` without checking `delta_lo` converges to the fixed
lower bound `delta_c` regardless of the true threshold -- a real bug caught
during validation (see conversation notes), not merely a documentation
inaccuracy. If `delta_lo` is already collapsed, it is halved repeatedly
(up to `max_expand` times) until a non-collapsed point is found, before
bisecting normally.
"""
function bisect_delta_coll(u, s, cosmo::CosmologyParams, gs::CubicSpline;
                            delta_lo=1.686, delta_hi=8*1.686, n_iter=10, max_expand=30)
    lo, hi = delta_lo, delta_hi
    hi_collapsed, _ = table_trial_collapsed(u, s, hi, cosmo, gs)
    hi_collapsed || return Inf
    lo_collapsed, _ = table_trial_collapsed(u, s, lo, cosmo, gs)
    n_expand = 0
    while lo_collapsed && n_expand < max_expand
        lo /= 2
        lo_collapsed, _ = table_trial_collapsed(u, s, lo, cosmo, gs)
        n_expand += 1
    end
    n_expand == max_expand && error("bisect_delta_coll: lower bracket expansion failed for (u,s)=($u,$s)")
    for _ in 1:n_iter
        mid = 0.5*(lo+hi)
        collapsed, _ = table_trial_collapsed(u, s, mid, cosmo, gs)
        collapsed ? (hi = mid) : (lo = mid)
    end
    return 0.5*(lo+hi)
end

"""
    shape_delta_coll(e_v, p_v, cosmo, gs; z_start=40.0, f_r=0.18, delta_lo=1.686, delta_hi=8*1.686, n_iter=20, tspan_max=500.0, max_expand=30) -> Float64

Bisect on the trace, LINEARLY EXTRAPOLATED TO abar=1 (same convention as
[`table_trial_collapsed`](@ref): `Fpk0 = delta_trial * growth_factor(z_start,
cosmo)`), to find `delta_cc(e_v,p_v)`: the smallest such trace for which this
FIXED SHAPE collapses by abar=1. This is the ODE's counterpart to
[`smt_delta_cc`](@ref)/[`sandvik_delta_cc`](@ref) -- same (e_v,p_v)-first
parametrization -- unlike [`bisect_delta_coll`](@ref), which is parametrized
by (u,s) instead and is what `build_collapse_table` actually uses (shape is
NOT held fixed there; it drifts as the trial trace is bisected).

**Do not test large ellipticities by simply increasing `Fpk0` directly at
`z_start`.** `Fpk0` is the ACTUAL trace at `z_start`, not extrapolated -- an
O(1) `Fpk0` at `z_start=40` breaks the Zel'dovich linear-IC formula itself
(`a_i(t0)=abar0*(1-lambda_vi)` can go negative), giving meaningless `NaN`s
that look like "never collapses" but are really a broken setup (caught
during investigation of why the ODE seemed to hit a wall at every
ellipticity regardless of amplitude -- see conversation notes). Extrapolating
through the growth factor, as this function does, keeps `Fpk0` small at
`z_start` regardless of how large `delta_trial` is.

Returns `Inf` if even `delta_hi` does not collapse (this FIXED shape never
collapses at any trace up to `delta_hi`, however large `delta_hi` is pushed
-- confirmed a genuine, amplitude-independent wall for `e_v` above roughly
0.6-0.7, not a numerical artifact).
"""
function shape_delta_coll(e_v, p_v, cosmo::CosmologyParams, gs::CubicSpline;
                           z_start=40.0, f_r=0.18, delta_lo=1.686, delta_hi=8*1.686,
                           n_iter=20, tspan_max=500.0, max_expand=30)
    Dz = growth_factor(z_start, cosmo)
    collapsed(delta) = isfinite(ellipsoid_freeze_abar(e_v, p_v, delta*Dz, cosmo, gs;
                                 z_start=z_start, f_r=f_r, abar_max=1.0, tspan_max=tspan_max))
    lo, hi = delta_lo, delta_hi
    collapsed(hi) || return Inf
    n_expand = 0
    while collapsed(lo) && n_expand < max_expand
        lo /= 2
        n_expand += 1
    end
    n_expand == max_expand && error("shape_delta_coll: lower bracket expansion failed for (e_v,p_v)=($e_v,$p_v)")
    for _ in 1:n_iter
        mid = 0.5*(lo+hi)
        collapsed(mid) ? (hi = mid) : (lo = mid)
    end
    return 0.5*(lo+hi)
end

"""
    build_collapse_table(u_grid, s_grid, cosmo; z_start=40.0, f_r=0.18, n_iter=10, delta_c=1.686, normalize_spherical=true) -> Matrix{Float64}

One-time precomputation of the T(u,s) table (§5.7, §6
"Required table coverage"). `T[i,j] = delta_coll(u_grid[i], s_grid[j]) /
delta_c` (may be `Inf`). Parallelized across grid points with
`Threads.@threads`; the growth spline is built once and shared (read-only)
across threads.

**`normalize_spherical=true` (default) divides the whole table by its own
spherical value** `delta_coll(0,0)/delta_c` (computed independently via
`bisect_delta_coll(0.0, 0.0, ...)`, not assumed to be `T[1,1]` -- robust to
`u_grid`/`s_grid` not literally starting at exactly `0.0`), so the returned
table has `T(0,0) = 1` exactly. Without this, the raw table has `T(0,0) ~
0.95` (a raw spherical threshold of ~1.60, not `Delta_c=1.686`), reflecting
BM96's own acknowledged ~5% freeze-out-truncation undershoot at `f_r=0.18`
(Sec 12.6 item 1) -- a known artifact of the discrete freeze-out cutoff, not
new physics (the continuum, no-truncation spherical limit is exactly 1.686).
Every other FRMF barrier (`ConstantBarrier`/PS, `DeformationBarrier`'s Sandvik polynomial)
is anchored to `Delta_c=1.686` at sphericity by construction; leaving Method
`ODETableBarrier` un-renormalized would give them a spurious ~5% "easier to collapse"
bias relative to every other method even for perfectly round cells. Set
`normalize_spherical=false` only to inspect the raw, un-renormalized ODE
output directly (e.g. for a Sec 12.6-style diagnostic comparison).
"""
function build_collapse_table(u_grid::Vector{Float64}, s_grid::Vector{Float64},
                               cosmo::CosmologyParams;
                               z_start=40.0, f_r=0.18, n_iter=10, delta_c=1.686,
                               normalize_spherical=true)
    gs = build_growth_spline(cosmo)
    nu, ns = length(u_grid), length(s_grid)
    T = Matrix{Float64}(undef, nu, ns)
    Threads.@threads for idx in 0:(nu*ns-1)
        i = idx % nu + 1
        j = idx ÷ nu + 1
        delta_coll = bisect_delta_coll(u_grid[i], s_grid[j], cosmo, gs;
                                        delta_lo=delta_c, delta_hi=8*delta_c, n_iter=n_iter)
        T[i,j] = delta_coll / delta_c
    end
    if normalize_spherical
        delta_sph = bisect_delta_coll(0.0, 0.0, cosmo, gs; delta_lo=delta_c, delta_hi=8*delta_c, n_iter=n_iter)
        T ./= (delta_sph / delta_c)
    end
    return T
end

"""
    save_collapse_table(dest, u_grid, s_grid, T)

Write the T(u,s) table to HDF5. `dest` is a file path (creates/overwrites)
or an already-open `HDF5.File`/`HDF5.Group`, mirroring
`MassFunction.save_frmf_result`.
"""
function save_collapse_table(dest::Union{File,Group}, u_grid::Vector{Float64},
                              s_grid::Vector{Float64}, T::Matrix{Float64})
    dest["u_grid"] = u_grid
    dest["s_grid"] = s_grid
    dest["T"] = T
end
save_collapse_table(path::String, u_grid, s_grid, T) =
    h5open(io -> save_collapse_table(io, u_grid, s_grid, T), path, "w")

"""
    load_collapse_table(src) -> (u_grid, s_grid, T)

Inverse of [`save_collapse_table`](@ref).
"""
function load_collapse_table(src::Union{File,Group})
    return (u_grid=read(src["u_grid"]), s_grid=read(src["s_grid"]), T=read(src["T"]))
end
load_collapse_table(path::String) = h5open(load_collapse_table, path, "r")

# ---------------------------------------------------------------------------
# Closed-form fit to T(u,s), for `ODETableBarrier`'s per-cell barrier evaluation
# ---------------------------------------------------------------------------

# Coefficients from a Levenberg-Marquardt fit of
#   T(u,s) = 1 + c1*u^e1 + c2*s^e2 + c3*u^e3*s^e4 + c4*u^e3*s^e2 + c5*u^0.2
# to the production T(u,s) table (100x200 points, u in [0,4], s in [0,8],
# Planck2015, z_start=40, f_r=0.18), RENORMALIZED so T(0,0)=1 exactly (see
# "Spherical renormalization" note below); by nonlinear least squares
# (finite-difference Jacobian Levenberg-Marquardt, core region u+s<=1.6
# upweighted by 50x in the objective; see conversation notes for the fitting
# script). The additive constant is fixed to exactly 1 rather than fit --
# T(0,0)=1 is a hard physical constraint (see below), not something to
# approximate. The u^0.2 term's exponent is likewise FIXED (not fit): an
# earlier attempt that let this exponent float converged to ~1e-14, which
# looks like extra flexibility but is actually degenerate -- 0^tiny=0 while
# x^tiny~1 for any x>0, so the fitted function jumped discontinuously right
# at u=0 (correct AT the anchor, ~0.8% too high everywhere else, however
# close to u=0) instead of varying smoothly. Fixing the exponent to a
# genuine value (0.2, chosen by a small manual scan) removes the pathology
# and gives strictly better accuracy besides.
#
# Accuracy against the (renormalized) fitted table: mean 0.33%, max 1.25%
# over the full [0,4]x[0,8] domain; mean 0.37%, max 1.23% restricted to the
# "typical peak" core u+s<=1.6 (nominal e_v<=0.4, using e_v=(u+s)/4); exact
# (0.0000%) at the origin by construction. Cross-checked against 17
# independent (u,s) points off the fitted grid (computed directly via
# bisect_delta_coll, not used in the fit): mean 0.37%, max 0.96% -- no sign
# of overfitting. Meets the tightened FRMF_project.md Sec 5.5/Sec 12.7 target
# of 1% at the core (relaxed from an initial 5% target once the initial
# no-renormalization fit's ~5-7% mismatch with the ODE at (0,0) turned out to
# be dominated by the spherical-renormalization issue below, not fit quality
# -- the fit itself was already within 1.8% of the raw table at the origin).
#
# --- Spherical renormalization (why T(0,0)=1, not the raw ODE value) ---
# The RAW production T(u,s) table (one full bisect_delta_coll/build_collapse_table
# pass with no post-processing) has T(0,0) ~ 0.9504, i.e. a raw spherical
# threshold of ~1.602, not Delta_c=1.686 -- reflecting BM96's own acknowledged
# ~5% freeze-out-truncation undershoot for f_r=0.18 (Sec 12.6 item 1: BM96
# 1996 App. A state directly that f_r=0.18 gives "1.61, not 1.69"). This is a
# known artifact of the DISCRETE f_r cutoff, not new physics: the continuum
# (no-truncation) spherical-collapse limit is exactly 1.686 (verified via the
# closed-form Kepler/cycloid reduction, Sec 12.6), and every other FRMF
# barrier (ConstantBarrier/PS, `DeformationBarrier`'s Sandvik polynomial, which is exactly
# 1.686 at zero asphericity by construction) is anchored to 1.686 at
# sphericity. Using the raw, un-renormalized table for `ODETableBarrier` would give
# them a spurious ~5% "easier to collapse" bias relative to every other
# method even for perfectly round cells. `build_collapse_table`'s
# `normalize_spherical=true` default (dividing the whole table by its own
# T(0,0) entry) removes this, mirroring the renormalization Sec 12.6 already
# applies for the SMT/Sandvik solver-validation comparison -- see
# FRMF_project.md Sec 3.6 for the full discussion.
const _T_E2_FIT_COEFFS = (
    c1 = 0.48911847601825,     e1 = 1.318268877876741,
    c2 = 0.15227896612482814,  e2 = 1.3323232922325796,
    c3 = 0.07993528609615337,  e3 = 0.8373522082193352, e4 = 0.8951133900103282,
    c4 = -0.027425105217676313,
    c5 = 0.01603996330956442,  e5 = 0.2,   # e5 fixed, not fit -- see note above
)

"""
    _t_e2_fit_scalar(u::T, s::T) where {T<:AbstractFloat} -> T

Generic-precision core of [`t_e2_fit`](@ref) -- callable with `Float64`
(CPU per-cell reduction, matching `_delta_ell_scalar`'s Float64-accumulate
pattern) or `Float32` (GPU broadcast, kept Float32-throughout). `u`, `s` are
clamped to `>= 0` before the fractional-power exponentiation: they are `>= 0`
by construction (`u = v/delta_c = (lambda2-lambda1)/delta_c`, `s =
w/delta_c = (2 lambda3-lambda2-lambda1)/delta_c`, both differences of
ascending eigenvalues) but roundoff can push one very slightly negative in
near-degenerate cells, and a non-integer power of a negative real is complex
(same DomainError this project already guards against in
`GridField._delta_ell_scalar`).
"""
@inline function _t_e2_fit_scalar(u::T, s::T) where {T<:AbstractFloat}
    c = _T_E2_FIT_COEFFS
    uu = max(u, zero(T)); ss = max(s, zero(T))
    return one(T) + T(c.c1)*uu^T(c.e1) + T(c.c2)*ss^T(c.e2) +
           T(c.c3)*uu^T(c.e3)*ss^T(c.e4) + T(c.c4)*uu^T(c.e3)*ss^T(c.e2) +
           T(c.c5)*uu^T(c.e5)
end

"""
    t_e2_fit(u, s) -> Float64

Fast closed-form approximation to the ODE table `T(u,s) =
delta_coll(u,s)/delta_c`, fitted to the production ODE table AFTER spherical
renormalization (`T(0,0)=1` exactly -- see `_T_E2_FIT_COEFFS` for why, and
for the fit's full accuracy/provenance). Use this instead of
`load_collapse_table` + bilinear interpolation when a table file isn't
available or a branch-free per-cell evaluation is preferred; both should
agree to within a few percent (worst case ~1.25%) over the fitted domain
`u in [0,4], s in [0,8]`, and agree exactly at `u=s=0`.

Validated only over that domain -- extrapolates smoothly (checked to u,s up
to 10, no blow-up or sign change) but has not been checked against the ODE
beyond `u=4, s=8`.
"""
t_e2_fit(u, s) = _t_e2_fit_scalar(Float64(u), Float64(s))

# ---------------------------------------------------------------------------
# Sec 12.6 validation: BM96 ODE vs SMT eq. (3)
# ---------------------------------------------------------------------------

"""
    eds_cosmology() -> CosmologyParams

Einstein-de Sitter cosmology (Omega_m=1, Omega_Lambda=0), matching SMT
(2001)'s own Fig. 1 test setup for Sec 12.6 validation. The fields unused by
this module's ODE (Omega_b, h, n_s, sigma8) are copied from Planck 2015 as
placeholders -- they don't enter growth_factor or hubble_E.
"""
function eds_cosmology()
    p = planck2015()
    return CosmologyParams(1.0, p.Omega_b, p.h, p.n_s, p.sigma8, p.Delta_c)
end

"""
    ellipsoid_delta_cc_ode(e_v, p_v, cosmo, gs; delta_i=0.04215, z_start=40.0, f_r=0.18, abar_cap=1000.0) -> Float64

Sec 12.6 validation quantity. `delta_i` is the ACTUAL trace at t0 (SMT's own
convention, e.g. their `delta_i=0.04215` -- NOT extrapolated to abar=1; see
module docstring). Runs the ODE to axis-1 freeze-out (no abar=1 cap by
default -- `abar_cap` just bounds worst-case integration time) and returns
the freeze-out linearly extrapolated back through the growth factor:
`delta_i * abar_c/abar(t0)`.

**For the spherical case this does NOT recover `Delta_c=1.686` to
sub-percent** -- despite an earlier (incorrect) claim to that effect in
FRMF_project.md Sec 12.6 item 1. BM96 (1996) Appendix A state directly that
`f_r=0.18` gives a linear threshold of 1.61, not 1.69 ("a 5% rise in the
virialization redshift"); this implementation reproduces 1.604 for the
equivalent EdS setup, matching BM96's own quoted number to within 0.4%. The
freeze-out approximation is *supposed* to undershoot the true (singularity)
threshold by a few percent -- see the primary source, not the sub-percent
figure. Returns `NaN` if axis 1 has not frozen by `abar_cap`.
"""
function ellipsoid_delta_cc_ode(e_v, p_v, cosmo::CosmologyParams, gs::CubicSpline;
                                 delta_i=0.04215, z_start=40.0, f_r=0.18, abar_cap=1000.0)
    abar0 = 1.0/(1.0+z_start)
    abar_c = ellipsoid_freeze_abar(e_v, p_v, delta_i, cosmo, gs;
                                    z_start=z_start, f_r=f_r, abar_max=abar_cap)
    return isfinite(abar_c) ? delta_i * abar_c / abar0 : NaN
end

"""
    solve_implicit_bracket(residual, e, p; x_lo=1.0, x_hi=20.0, n_scan=1200) -> Float64

Bracket the first negative-to-positive sign change of `residual(x,e,p)` in x
(the smallest root >= x_lo), then refine by bisection. Returns `NaN` if no
sign change is found in range (the implicit equation has no finite root at
this shape -- Sec 3.4's convergence-domain caveat). Julia port of the
bracket-and-refine strategy in the Obsidian prototype
`code/compare_smt_sandvik.py` (`solve_implicit`), reused per Sec 12.6's
validation recipe.
"""
function solve_implicit_bracket(residual::Function, e::Float64, p::Float64;
                                 x_lo::Float64=1.0, x_hi::Float64=20.0, n_scan::Int=1200)
    xs = range(x_lo, x_hi, length=n_scan)
    prev = residual(xs[1], e, p)
    abs(prev) < 1e-12 && return xs[1]
    for k in 2:n_scan
        x = xs[k]
        cur = residual(x, e, p)
        if prev < 0.0 && cur >= 0.0
            return bisect_root(x_ -> residual(x_, e, p), xs[k-1], x)
        end
        prev = cur
    end
    return NaN
end

function bisect_root(f::Function, a::Float64, b::Float64; tol::Float64=1e-12, maxit::Int=200)
    fa = f(a)
    for _ in 1:maxit
        mid = 0.5*(a+b)
        fm = f(mid)
        (abs(fm) < tol || (b-a) < tol) && return mid
        sign(fm) == sign(fa) ? ((a, fa) = (mid, fm)) : (b = mid)
    end
    return 0.5*(a+b)
end

const _SMT_BETA, _SMT_GAMMA = 0.47, 0.615
smt_residual(x::Float64, e::Float64, p::Float64) = begin
    term = p >= 0 ? e^2 - p^2 : e^2 + p^2
    term <= 0 && return x - 1.0
    x - (1.0 + _SMT_BETA*(5.0*term*x^2)^_SMT_GAMMA)
end

"""
    smt_delta_cc(e_v, p_v; delta_c=1.686) -> Float64

SMT (2001) eq. (3) implicit closed-form collapse threshold delta_cc(e_v,p_v)
(Sec 3.4 "Alternative closed-form: SMT eq. (3)"), solved by
[`solve_implicit_bracket`](@ref) on x=delta_cc/delta_c. Returns `NaN` if
eq. (3) has no finite root at this (e_v,p_v) (super-linear in x, diverges
beyond a critical ellipticity per Sec 3.4's caveat).
"""
function smt_delta_cc(e_v::Float64, p_v::Float64; delta_c::Float64=1.686)
    x = solve_implicit_bracket(smt_residual, e_v, p_v)
    return isnan(x) ? NaN : x*delta_c
end

const _SANDVIK_A1, _SANDVIK_A2 = 0.2809, 1.3557
const _SANDVIK_A3, _SANDVIK_A4 = 0.070, 1.41205
sandvik_residual(x::Float64, e::Float64, p::Float64, delta_c::Float64) = begin
    v = max(x*delta_c*(e-p), 0.0)
    w = max(x*delta_c*(3.0*e+p), 0.0)
    x - (1.0 + _SANDVIK_A1*v^_SANDVIK_A2 + _SANDVIK_A3*w^_SANDVIK_A4)
end

"""
    sandvik_delta_cc(e_v, p_v; delta_c=1.686) -> Float64

Sandvik et al. polynomial (Sec 3.4), solved self-consistently for the trace
(v,w = delta_cc*(e-p), delta_cc*(3e+p)) rather than evaluated at fixed (v,w)
-- the same self-consistent substitution used in Sec 3.4's SMT-vs-Sandvik
comparison and its `code/compare_smt_sandvik.py` prototype. Returns `NaN` if
no finite root.
"""
function sandvik_delta_cc(e_v::Float64, p_v::Float64; delta_c::Float64=1.686)
    x = solve_implicit_bracket((x_,e_,p_) -> sandvik_residual(x_,e_,p_,delta_c), e_v, p_v)
    return isnan(x) ? NaN : x*delta_c
end

t_e2_fit_residual(x::Float64, e::Float64, p::Float64) = begin
    u = x*(e-p)   # v/delta_c = (delta_cc*(e-p))/delta_c = x*(e-p)
    s = x*(3.0*e+p)
    x - t_e2_fit(u, s)
end

"""
    t_e2_fit_delta_cc(e_v, p_v; delta_c=1.686, x_lo=0.5, x_hi=20.0) -> Float64

`t_e2_fit` (`ODETableBarrier`'s closed-form fit to the BM96 ODE table), solved
self-consistently for the trace (u,s = x*(e_v-p_v), x*(3e_v+p_v), x =
delta_cc/delta_c) at FIXED shape -- the same self-consistent substitution
used by [`sandvik_delta_cc`](@ref)/[`smt_delta_cc`](@ref), so all three are
directly comparable on equal footing (same (e_v,p_v)-first parametrization)
against the ODE's own [`shape_delta_coll`](@ref). This is different from how
`t_e2_fit` is used inside `Barrier.ODETableBarrier`/`compute_delta_ell_e2!`,
where each cell's `(u,s)` are already known (from the deformation tensor
eigenvalues) and `t_e2_fit` is evaluated directly, with no shape-fixing
solve needed.

**`x_lo` defaults to `0.5`, not `solve_implicit_bracket`'s usual `1.0`,** as
a defensive margin: `t_e2_fit(0,0) = 1` exactly (spherically renormalized,
matching `smt_delta_cc`/`sandvik_delta_cc`'s own `1 + 0` spherical limit --
see `_T_E2_FIT_COEFFS`'s "Spherical renormalization" note), so `x_lo=1.0`
would in fact suffice today, but an earlier, un-renormalized version of this
fit had `t_e2_fit(0,0) < 1`, silently returning `NaN` at the spherical point
under the default `x_lo=1.0` bracket (caught during development; see
conversation notes). `x_lo=0.5` costs nothing and guards against a
regression if the fit is ever recalibrated without re-checking this.

**`x_hi` is capped so `(u,s)` never leaves `t_e2_fit`'s validated domain
`u<=u_max, s<=s_max` (default `4.0`, `8.0`, matching the production table's
own grid) -- a real bug caught during validation, not just a defensive
margin.** `t_e2_fit` is a rising power-law sum with no guarantee of global
monotonicity once extrapolated far past where it was fit: for some shapes
the naive `[x_lo, 20]` search found NO root through the entire physically
meaningful range (residual stayed negative -- correctly indicating "no
finite trace collapses this shape," the fit's analogue of `T=Inf`), then
picked up a SPURIOUS crossing deep in extrapolation territory (observed:
`(e_v,p_v)=(0.567,0.312)`, root at `x~19.65`, i.e. `s~39` -- nearly 5x past
the validated `s<=8` -- giving a physically absurd `delta_cc~33`). Capping
the search range at the validated domain boundary (converting `u<=u_max`,
`s<=s_max` into an effective `x_hi` via `u=x(e_v-p_v)`, `s=x(3e_v+p_v)`)
prevents the solver from ever entering that regime: it now correctly
returns `NaN` for these shapes instead of a fabricated large threshold.
Within the validated domain, `t_e2_fit` is a smooth, well-behaved function
(not a genuinely divergent implicit equation like SMT/Sandvik), so a root
is reliably found there when one exists.
"""
function t_e2_fit_delta_cc(e_v::Float64, p_v::Float64; delta_c::Float64=1.686,
                            x_lo::Float64=0.5, x_hi::Float64=20.0,
                            u_max::Float64=4.0, s_max::Float64=8.0)
    x_hi_eff = x_hi
    denom_u = e_v - p_v
    denom_s = 3.0*e_v + p_v
    denom_u > 0.0 && (x_hi_eff = min(x_hi_eff, u_max/denom_u))
    denom_s > 0.0 && (x_hi_eff = min(x_hi_eff, s_max/denom_s))
    x_hi_eff <= x_lo && return NaN
    x = solve_implicit_bracket(t_e2_fit_residual, e_v, p_v; x_lo=x_lo, x_hi=x_hi_eff)
    return isnan(x) ? NaN : x*delta_c
end

end # module
