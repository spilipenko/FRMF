# exploration/compare_rerun_s1.jl
# Preliminary check of the tabulated-P(k) re-run: simulation mass functions from the first
# two finished boxes (gaussian and fnl_tanh_p1e4, seed 1) against FRMF Method P4.
#
# Simulations: 1 realization each (only s1 is done). FRMF: 8 unpaired realizations, seeds
# 1-8 -- the same seeds the ICs were generated with, so seed 1 of FRMF is the direct
# counterpart of the simulation, and the ratio n_NG/n_G benefits from the shared-seed
# cancellation across variants.
#
# Snapshot mapping read from the catalog headers (never assumed -- it has changed between
# run generations): out_id_0..3 = z 4.999, 3.000, 1.499, 0.0. out_id_4 duplicates out_id_3
# (same a=1.0) and is excluded.
#
# These runs also leave raw per-chunk `halos_<snap>.<chunk>.ascii` files in the same
# directory (32 chunks per snapshot). Those are Rockstar internals -- use `out_id_*`.
#
# Usage: JULIA_NUM_THREADS=8 FFTW_NUM_THREADS=8 julia --project=. exploration/compare_rerun_s1.jl [out.h5]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

outfile = length(ARGS) >= 1 ? ARGS[1] :
          joinpath(@__DIR__, "..", "results", "comparison", "rerun_s1_N512.h5")
mkpath(dirname(outfile))

# Where the Gadget/Rockstar output lives. Machine-specific, so overridable:
#   FRMF_SIMROOT=/path/to/out julia --project=. scripts/compare_rerun_s1.jl
const SIMROOT = get(ENV, "FRMF_SIMROOT", "/home/spilipenko/work/FRMF-gadget-hip/out")
const CASES   = [("gaussian", "baldi_tab_gaussian_s1",     0.0),
                 ("p1e4",     "baldi_tab_fnl_tanh_p1e4_s1", 1e4)]
const SNAPS   = 0:3                 # snap 4 duplicates snap 3
const N_RUN, L_RUN, N_R = 512, 100.0, 30
const NREAL, BASE_SEED  = 8, 1      # seeds 1-8: the same seeds the ICs used

# --- Rockstar readers (CLAUDE.md "Simulation Halo Catalogs") -----------------------------
# Mvir_all is column 20; PID is the last column, -1 marks an isolated/host halo.
function read_isolated_mvir(path)
    m = Float64[]
    for line in eachline(path)
        (isempty(line) || line[1] == '#') && continue
        f = split(line)
        f[end] == "-1" && push!(m, parse(Float64, f[20]))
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
    nM = length(Mgrid)
    dlnM = log(Mgrid[end]/Mgrid[1])/(nM-1)
    edges = vcat(Mgrid ./ exp(dlnM/2), Mgrid[end]*exp(dlnM/2))
    cnt = zeros(Int, nM)
    for m in masses
        i = searchsortedlast(edges, m); 1 <= i <= nM && (cnt[i] += 1)
    end
    n = cnt ./ (V*dlnM); n[cnt .== 0] .= NaN
    (n, cnt)
end

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "results", "Planck_z99.dat")))
A = normalize_amplitude(cosmo)
cell = L_RUN/N_RUN
M_grid = mass_from_R.(exp.(range(log(3cell), log(L_RUN/4), length=N_R)), Ref(cosmo))

# --- simulation side ----------------------------------------------------------------------
println("=== simulation mass functions ===")
zs = Float64[]; L_sim = NaN; mpart = NaN
n_sim = fill(NaN, length(CASES), length(SNAPS), N_R)
c_sim = zeros(Int, length(CASES), length(SNAPS), N_R)
for (ic, (tag, dir, _)) in enumerate(CASES), (iz, s) in enumerate(SNAPS)
    path = joinpath(SIMROOT, dir, "rockstar", "out_id_$(s).list")
    isfile(path) || error("missing $path")
    a = header_num(path, r"^#a = ([0-9.eE+-]+)")
    z = 1/a - 1
    global L_sim = header_num(path, r"Box size:\s*([0-9.eE+-]+)")
    global mpart = header_num(path, r"Particle mass:\s*([0-9.eE+-]+)")
    ic == 1 && push!(zs, z)
    ic == 2 && !isapprox(zs[iz], z; rtol=1e-6) &&
        error("redshift mismatch between variants at snap $s: $(zs[iz]) vs $z")
    mv = read_isolated_mvir(path)
    n, cnt = binned_mf(mv, L_sim^3, M_grid)
    n_sim[ic, iz, :] = n; c_sim[ic, iz, :] = cnt
    @printf("  %-9s snap %d  z=%.5f  %7d isolated halos  %d occupied bins\n",
            tag, s, z, length(mv), count(>(0), cnt))
end
@printf("  box L=%.1f h-1 Mpc, particle mass %.4e h-1 Msun (M_grid[1] = %.0f particles)\n\n",
        L_sim, mpart, M_grid[1]/mpart)
isapprox(L_sim, L_RUN; rtol=1e-6) || error("simulation box $L_sim != FRMF box $L_RUN")

# --- FRMF side ----------------------------------------------------------------------------
gpu = :none
try; @eval using AMDGPU; global gpu; AMDGPU.functional() && (gpu = :amdgpu); catch; end
to_device = gpu == :amdgpu ? AMDGPU.ROCArray : identity
reclaim!() = gpu == :amdgpu ? AMDGPU.reclaim() : nothing
const FFTW_THREADS = parse(Int, get(ENV, "FFTW_NUM_THREADS", "8"))
@printf("=== FRMF P4, N=%d, %d realizations, device=%s ===\n", N_RUN, NREAL, gpu)

n_frmf = fill(NaN, length(CASES), NREAL, length(zs), N_R)
for (ic, (tag, _, fnl)) in enumerate(CASES)
    gen = fnl == 0.0 ?
        ((N,L,Aa,c; seed=42, anti=false) -> generate_field(N,L,Aa,c; seed=seed)) :
        (let F = make_fnl_tanh(fnl, sign(fnl)*10.0, cosmo; k0_Mpc=0.05, n_ng=2)
            (N,L,Aa,c; seed=42, anti=false) -> generate_fk_field(N,L,Aa,c,F; seed=seed)
         end)
    for r in 1:NREAL
        seed = BASE_SEED + r - 1
        # generate once per realization, reuse across redshifts (compute_pp folds in D(z))
        dh, nf, _ = gen(N_RUN, L_RUN, A, cosmo; seed=seed)
        cached = (N,L,Aa,c; seed=0, anti=false) -> (dh, nf, nothing)
        for (iz, z) in enumerate(zs)
            t = @elapsed res = compute_pp(N_RUN, L_RUN, z, cosmo; n_R=N_R,
                    barrier=ODETableBarrier(1.0), Nreal=1, seed=seed,
                    generator=cached, fftw_threads=FFTW_THREADS, to_device=to_device)
            n_frmf[ic, r, iz, :] = res.n
            @printf("  %-9s r%d z=%.3f  %.0f s  halos=%.0f\n", tag, r, z, t, res.n_halos_mean)
            flush(stdout)
            GC.gc(); GC.gc(); reclaim!()
        end
        dh = nothing; GC.gc()
    end
end

h5open(outfile, "w") do f
    f["M"] = M_grid; f["z"] = zs
    f["n_sim"] = n_sim; f["counts_sim"] = c_sim; f["n_frmf"] = n_frmf
    f["case_tags"] = [t for (t,_,_) in CASES]
    f["fnl_max"]   = [a for (_,_,a) in CASES]
    f["seeds"]     = collect(BASE_SEED:BASE_SEED+NREAL-1)
    f["snaps"]     = collect(SNAPS)
    at = HDF5.attributes(f)
    at["N"] = N_RUN; at["L"] = L_RUN; at["n_R"] = N_R; at["method"] = "P4"
    at["particle_mass"] = mpart; at["nreal_sim"] = 1; at["nreal_frmf"] = NREAL
    at["pk"] = "tabulated (Planck_z99.dat)"
    at["dim_order_sim"]  = "n_sim[case, redshift, mass]"
    at["dim_order_frmf"] = "n_frmf[case, realization, redshift, mass]"
end
println("\nwrote $outfile")
println("COMPARE_DONE")
