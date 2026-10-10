# scripts/gaussian_mf_audit.jl
# Chase the Gaussian mass-function discrepancy between FRMF Method P4 and the tabulated-P(k)
# simulations, using all 8 finished Gaussian boxes and the analytic Press-Schechter and
# Sheth-Mo-Tormen mass functions as an external referee.
#
# Three questions:
#   (a) is the FRMF/sim offset really mass-independent, as the plots suggest?
#   (b) does it scale as sqrt(D) or sqrt(a)?
#   (c) at each redshift, which of FRMF and the simulations sits closer to SMT? z=0, where
#       the two nearly converge, is the anchor: if they converge on SMT there, the method is
#       calibrated and the high-z drift is the thing to explain.
#
# FRMF P4 results are read from an existing comparison file -- nothing is recomputed.
#
# Usage: julia --project=. scripts/gaussian_mf_audit.jl [frmf.h5] [out.h5]
#   FRMF_SIMROOT=/path/to/out  overrides the simulation location.

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

frmf_file = length(ARGS) >= 1 ? ARGS[1] :
            joinpath(@__DIR__, "..", "results", "comparison", "rerun_s1_N512.h5")
outfile   = length(ARGS) >= 2 ? ARGS[2] :
            joinpath(@__DIR__, "..", "results", "comparison", "gaussian_audit.h5")
mkpath(dirname(outfile))

const SIMROOT = get(ENV, "FRMF_SIMROOT", "/home/spilipenko/work/FRMF-gadget-hip/out")
const SEEDS   = 1:8
const SNAPS   = 0:3          # snap 4, where present, duplicates snap 3

# Rockstar readers: Mvir_all is column 20, PID is last (-1 = isolated host halo).
function read_isolated_mvir(path)
    m = Float64[]
    for line in eachline(path)
        (isempty(line) || line[1] == '#') && continue
        f = split(line); f[end] == "-1" && push!(m, parse(Float64, f[20]))
    end
    m
end
function header_num(path, rx)
    for line in eachline(path)
        line[1] != '#' && break
        mm = match(rx, line); mm !== nothing && return parse(Float64, mm.captures[1])
    end
    error("$rx not found in $path")
end
function binned_mf(masses, V, Mgrid)
    nM = length(Mgrid); dlnM = log(Mgrid[end]/Mgrid[1])/(nM-1)
    edges = vcat(Mgrid ./ exp(dlnM/2), Mgrid[end]*exp(dlnM/2))
    cnt = zeros(Int, nM)
    for m in masses
        i = searchsortedlast(edges, m); 1 <= i <= nM && (cnt[i] += 1)
    end
    n = cnt ./ (V*dlnM); n[cnt .== 0] .= NaN
    (n, cnt)
end

# --- FRMF side (already computed) ---------------------------------------------------------
M, zs, n_frmf_all, tags = h5open(frmf_file, "r") do f
    (read(f["M"]), read(f["z"]), read(f["n_frmf"]), read(f["case_tags"]))
end
ig = findfirst(==("gaussian"), tags)
n_frmf = n_frmf_all[ig, :, :, :]                 # (realization, z, mass)
nreal_frmf = size(n_frmf, 1); nM = length(M); nz = length(zs)
@printf("FRMF: %d realizations, %d redshifts, %d mass bins (from %s)\n",
        nreal_frmf, nz, nM, basename(frmf_file))

# --- simulation side: all 8 Gaussian boxes -----------------------------------------------
n_sim = fill(NaN, length(SEEDS), nz, nM)
c_sim = zeros(Int, length(SEEDS), nz, nM)
L_sim = NaN; mpart = NaN
for (is, s) in enumerate(SEEDS), (iz, snap) in enumerate(SNAPS)
    path = joinpath(SIMROOT, "baldi_tab_gaussian_s$(s)", "rockstar", "out_id_$(snap).list")
    isfile(path) || error("missing $path")
    z = 1/header_num(path, r"^#a = ([0-9.eE+-]+)") - 1
    isapprox(z, zs[iz]; rtol=2e-4) ||
        error("seed $s snap $snap is at z=$z but FRMF used z=$(zs[iz])")
    global L_sim = header_num(path, r"Box size:\s*([0-9.eE+-]+)")
    global mpart = header_num(path, r"Particle mass:\s*([0-9.eE+-]+)")
    n, c = binned_mf(read_isolated_mvir(path), L_sim^3, M)
    n_sim[is, iz, :] = n; c_sim[is, iz, :] = c
end
@printf("sims: %d Gaussian boxes, L=%.1f, particle mass %.4e (M[1] = %.0f particles)\n\n",
        length(SEEDS), L_sim, mpart, M[1]/mpart)

# --- analytic references -------------------------------------------------------------------
cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)
n_smt = [smt_hmf(M[i], zs[iz], A, cosmo) for iz in 1:nz, i in 1:nM]
n_ps  = [ps_hmf(M[i],  zs[iz], A, cosmo) for iz in 1:nz, i in 1:nM]

ok(x) = isfinite(x) && x > 0
mean_ok(v) = (w = filter(ok, v); isempty(w) ? NaN : mean(w))
sim_mean  = [mean_ok(n_sim[:, iz, i])  for iz in 1:nz, i in 1:nM]
frmf_mean = [mean_ok(n_frmf[:, iz, i]) for iz in 1:nz, i in 1:nM]
# error on the mean across boxes/realizations
sim_sem  = [ (w=filter(ok,n_sim[:,iz,i]);  length(w)>1 ? std(w)/sqrt(length(w)) : NaN) for iz in 1:nz, i in 1:nM]
frmf_sem = [ (w=filter(ok,n_frmf[:,iz,i]); length(w)>1 ? std(w)/sqrt(length(w)) : NaN) for iz in 1:nz, i in 1:nM]

# --- (a) is the offset mass-independent? --------------------------------------------------
println("=== (a) FRMF/sim ratio vs mass: flat, or mass-dependent? ===")
@printf("%-8s %-10s %-9s %-9s %-26s\n", "z", "median", "scatter", "trend", "ratio at low / mid / high M")
ratio_med = fill(NaN, nz)
for iz in 1:nz
    r = [frmf_mean[iz,i]/sim_mean[iz,i] for i in 1:nM if ok(frmf_mean[iz,i]) && ok(sim_mean[iz,i])]
    idx = [i for i in 1:nM if ok(frmf_mean[iz,i]) && ok(sim_mean[iz,i])]
    isempty(r) && continue
    ratio_med[iz] = median(r)
    nlo = max(1, length(r) ÷ 3)
    trend = mean(r[end-nlo+1:end]) / mean(r[1:nlo])      # high-M third over low-M third
    @printf("%-8.3f %-10.3f %-9.1f%% %-9.3f %.3f / %.3f / %.3f  (%d bins)\n",
            zs[iz], ratio_med[iz], 100*median(abs.(r ./ ratio_med[iz] .- 1)), trend,
            r[1], r[length(r)÷2+1], r[end], length(r))
end

# --- (b) how does the offset scale with redshift? -----------------------------------------
println("\n=== (b) redshift scaling of the offset ===")
D  = [growth_factor(z, cosmo) for z in zs]
a  = [1/(1+z) for z in zs]
iz0 = argmin(zs)                      # anchor on the lowest redshift
@printf("%-8s %-8s %-8s %-10s %-11s %-11s %-11s\n", "z", "a", "D", "FRMF/sim",
        "/sqrt(a)", "/sqrt(D)", "/D")
for iz in 1:nz
    rel  = ratio_med[iz] / ratio_med[iz0]
    @printf("%-8.3f %-8.4f %-8.4f %-10.3f %-11.3f %-11.3f %-11.3f\n", zs[iz], a[iz], D[iz],
            ratio_med[iz], rel/sqrt(a[iz]/a[iz0]), rel/sqrt(D[iz]/D[iz0]), rel/(D[iz]/D[iz0]))
end
println("  (columns 5-7 normalise to the z=0 offset; a constant column identifies the scaling)")

# --- (c) who agrees with SMT? ----------------------------------------------------------------
println("\n=== (c) agreement with Sheth-Mo-Tormen (and Press-Schechter) ===")
@printf("%-8s %-16s %-16s %-16s %-16s\n", "z", "sim/SMT", "FRMF/SMT", "sim/PS", "FRMF/PS")
for iz in 1:nz
    f(num, den) = (v = [num[iz,i]/den[iz,i] for i in 1:nM if ok(num[iz,i]) && ok(den[iz,i])];
                   isempty(v) ? NaN : median(v))
    @printf("%-8.3f %-16.3f %-16.3f %-16.3f %-16.3f\n", zs[iz],
            f(sim_mean, n_smt), f(frmf_mean, n_smt), f(sim_mean, n_ps), f(frmf_mean, n_ps))
end

h5open(outfile, "w") do fo
    fo["M"] = M; fo["z"] = collect(zs)
    fo["n_sim"] = n_sim; fo["counts_sim"] = c_sim; fo["n_frmf"] = n_frmf
    fo["n_sim_mean"] = sim_mean; fo["n_frmf_mean"] = frmf_mean
    fo["n_sim_sem"] = sim_sem;  fo["n_frmf_sem"] = frmf_sem
    fo["n_smt"] = n_smt; fo["n_ps"] = n_ps
    fo["seeds"] = collect(SEEDS); fo["D"] = D; fo["a"] = a
    at = HDF5.attributes(fo)
    at["L"] = L_sim; at["particle_mass"] = mpart; at["method"] = "P4"
    at["nreal_sim"] = length(SEEDS); at["nreal_frmf"] = nreal_frmf
    at["dim_order"] = "n_sim[seed, z, mass]; n_frmf[realization, z, mass]; n_smt[z, mass]"
end
println("\nwrote $outfile")
println("AUDIT_DONE")
