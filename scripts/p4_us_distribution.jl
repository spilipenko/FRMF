# scripts/p4_us_distribution.jl
# What shapes does Method P4 actually see? Records (u, s) for every accepted halo.
#
# P4's threshold is delta_ell = (Delta_c/Dz) * T(u,s) with (FRMF_project.md S3.6)
#     u = Dz*(lambda_2 - lambda_1)/Delta_c,    s = Dz*(2 lambda_3 - lambda_2 - lambda_1)/Delta_c
# i.e. the cell's shear eigenvalues at their PHYSICAL value at redshift z, normalised by
# Delta_c. u is an ellipticity-like and s a prolateness-like coordinate; T(u,s) >= 1 and grows
# with both, so larger (u,s) means a higher collapse threshold and fewer halos.
#
# Since u,s carry an explicit factor Dz, the shapes P4 samples at z=5 and z=0 are NOT the same
# region of the (u,s) plane even for the same field -- which is a candidate explanation for
# why P4 reproduces the simulations at z=0 but not at z=5. The t_e2_fit closed form is also
# only validated over u in [0,4], s in [0,8], so this says whether the sampled region is
# inside where the fit is trustworthy.
#
# Runs Gaussian and Baldi p1e4 initial conditions, at z=5 and z=0.
#
# Usage: JULIA_NUM_THREADS=16 julia --project=. scripts/p4_us_distribution.jl [out.h5]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF
using .FRMF.PeakPatch: _collect_candidates_barrier, _claim_or_discard!
using .FRMF.GridField: make_k_grid, smooth_field_into!, _make_irfft_plan, symmetric3x3_eigenvalues
using .FRMF.Barrier: setup!, compute_step!, compute_threshold!

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "p4_us.h5")
mkpath(dirname(outfile))

const N_RUN = parse(Int, get(ENV, "FRMF_US_N", "512"))
const L_RUN = parse(Float64, get(ENV, "FRMF_US_L", "100.0"))
const SEED  = parse(Int, get(ENV, "FRMF_US_SEED", "1"))
const N_R   = parse(Int, get(ENV, "FRMF_US_NR", "30"))
const F_MIN = 0.2
const ZS    = [4.99898, 0.0]

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo); rho_m = rho_bar_m(cosmo)
cell = L_RUN/N_RUN; cellvol = cell^3

# compute_pp's loop for an ODETableBarrier, recording (u,s) at each accepted peak's cell.
function p4_pass(delta_hat, norm, z)
    R_arr = exp.(range(log(3cell), log(L_RUN/4), length=N_R))
    sigma_arr = [sigma_R(R, A, cosmo) for R in R_arr]
    Dz = growth_factor(z, cosmo)
    k_cpu, _ = make_k_grid(N_RUN, L_RUN)
    work = Array{ComplexF32}(undef, N_RUN÷2+1, N_RUN, N_RUN)
    dR   = Array{Float32}(undef, N_RUN, N_RUN, N_RUN)
    plan = _make_irfft_plan(work, N_RUN)
    bar  = ODETableBarrier(1.0); setup!(bar, N_RUN, L_RUN, sigma_arr)
    claimed = fill(false, N_RUN, N_RUN, N_RUN)
    prev = [i == 1 ? N_RUN : i-1 for i in 1:N_RUN]
    next = [i == N_RUN ? 1 : i+1 for i in 1:N_RUN]
    newly = Int[]
    U = Float64[]; S = Float64[]; M = Float64[]; Rh = Float64[]
    Δc = 1.686
    for i in N_R:-1:1
        R = R_arr[i]
        smooth_field_into!(dR, work, delta_hat, k_cpu, R, N_RUN, norm, plan)
        compute_step!(bar, delta_hat, k_cpu, norm, i, sigma_arr, R)   # fills psi_* for this R
        thr = compute_threshold!(bar, i, sigma_arr, R, Dz)
        cands = _collect_candidates_barrier(dR, claimed, thr, N_RUN, prev, next)
        Vnom = (4pi/3)*R^3/cellvol
        for (cx, cy, cz, _) in cands
            claimed[cx, cy, cz] && continue
            acc, nnew = _claim_or_discard!(claimed, cx, cy, cz, R, cell, N_RUN, Vnom, F_MIN, newly)
            acc || continue
            l1, l2, l3 = symmetric3x3_eigenvalues(
                Float64(bar.psi_xx[cx,cy,cz]), Float64(bar.psi_yy[cx,cy,cz]),
                Float64(bar.psi_zz[cx,cy,cz]), Float64(bar.psi_xy[cx,cy,cz]),
                Float64(bar.psi_xz[cx,cy,cz]), Float64(bar.psi_yz[cx,cy,cz]))
            push!(U, Dz*(l2-l1)/Δc); push!(S, Dz*(2l3-l2-l1)/Δc)
            push!(M, rho_m*nnew*cellvol); push!(Rh, R)
        end
    end
    (u=U, s=S, M=M, R=Rh)
end

F_p1e4 = make_fnl_tanh(1e4, 10.0, cosmo; k0_Mpc=0.05, n_ng=2)
ICS = [("gaussian", () -> generate_field(N_RUN, L_RUN, A, cosmo; seed=SEED)),
       ("p1e4",     () -> generate_fk_field(N_RUN, L_RUN, A, cosmo, F_p1e4; seed=SEED))]

@printf("P4 (u,s) distributions: N=%d L=%.0f seed=%d n_R=%d\n\n", N_RUN, L_RUN, SEED, N_R)
flush(stdout)
res = Dict{String,Any}()
for (ictag, mkic) in ICS
    dh, norm, _ = mkic()
    for z in ZS
        t = @elapsed r = p4_pass(dh, norm, z)
        key = "$(ictag)_z$(replace(@sprintf("%.0f", z), "-"=>"m"))"
        res[key] = r
        @printf("  %-9s z=%.3f  %4.0f s  halos=%-7d <u>=%.3f <s>=%.3f  max(u)=%.2f max(s)=%.2f\n",
                ictag, z, t, length(r.u), mean(r.u), mean(r.s), maximum(r.u), maximum(r.s))
        flush(stdout)
    end
end

println("\n=== (u,s) summary: where in the T(u,s) plane does P4 operate? ===")
println("    t_e2_fit is validated over u in [0,4], s in [0,8]\n")
@printf("%-16s %-9s %-10s %-10s %-10s %-10s %-12s\n",
        "case","halos","<u>","median u","<s>","median s","frac outside")
for (ictag,_) in ICS, z in ZS
    key = "$(ictag)_z$(replace(@sprintf("%.0f", z), "-"=>"m"))"
    r = res[key]; isempty(r.u) && continue
    out = count(q -> r.u[q] > 4 || r.s[q] > 8, eachindex(r.u))/length(r.u)
    @printf("%-16s %-9d %-10.3f %-10.3f %-10.3f %-10.3f %-12.4f\n",
            key, length(r.u), mean(r.u), median(r.u), mean(r.s), median(r.s), out)
end

h5open(outfile, "w") do f
    HDF5.attributes(f)["N"]=N_RUN; HDF5.attributes(f)["L"]=L_RUN
    HDF5.attributes(f)["seed"]=SEED; HDF5.attributes(f)["n_R"]=N_R
    for (k,r) in res
        g = create_group(f, k); g["u"]=r.u; g["s"]=r.s; g["M"]=r.M; g["R"]=r.R
    end
end
println("\nwrote $outfile"); println("US_DONE")
