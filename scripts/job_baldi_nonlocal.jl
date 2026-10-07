# scripts/job_baldi_nonlocal.jl
# One work unit of the Baldi et al. non-local (tanh-running f_NL) HMF survey:
# a single (amplitude, realization) pair, swept over all 6 redshifts.
#
# Usage (from repo root; normally invoked by run_job_baldi_nonlocal.sh):
#   JULIA_NUM_THREADS=8 FFTW_NUM_THREADS=8 julia --project=. \
#       scripts/job_baldi_nonlocal.jl <amp_tag> <realization> [outdir]
#   julia --project=. scripts/job_baldi_nonlocal.jl --status [outdir]
#
# Grid: N=1024, L=64 h-1 Mpc (mass range ~2.4e9 - 1.5e15 h-1 Msun), Method P4
# (compute_pp + ODETableBarrier, the project default), GPU via AMDGPU/CUDA.
#
# Why the unit is (amplitude, realization) and not (amplitude, realization, redshift):
# generate_fk_field at N=1024 costs ~222 s, while one shoreline pass costs only ~65 s.
# The field is the z=0 linear density field -- compute_pp folds in D(z) itself -- so the
# same delta_hat is reused for every redshift, as compute_frmf's own multi-z path does.
# Calling compute_pp once per (amp, real, z) instead would regenerate it 6x and turn a
# ~6 h job into ~17 h.
#
# Restartability: each (amplitude, realization, redshift) writes its own HDF5 file, built
# under a .tmp name and renamed into place only once fully written, carrying complete=true.
# Re-running the driver after a reboot re-does only the missing (amp, real, z) triples; a
# unit whose 6 redshifts are all present is skipped without generating a field at all.

using Printf
using HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

# --- Survey definition ------------------------------------------------------

# Baldi et al. (2024) tanh model F(k) = fnl_max * tanh(alpha k/k0)^n_ng, with alpha fixed
# so F(k0) = FNL0 at the CMB pivot k0 = 0.05 Mpc-1. fnl_max is the swept amplitude; FNL0
# stays pinned at the Planck-compatible +-10 (the convention used throughout this repo --
# scripts/make_ics.jl, rebuild_pp_full.jl, frmf_vs_others_precompute.jl).
const AMPLITUDES = [(   "p1e4",  1e4),
                    (   "p3e3",  3e3),
                    (   "p1e3",  1e3),
                    (   "p3e2",  3e2),
                    (  "gauss",  0.0),   # Gaussian reference (plain generate_field)
                    (   "m3e2", -3e2),
                    (   "m1e3", -1e3),
                    (   "m3e3", -3e3),
                    (   "m1e4", -1e4)]
const FNL0      = 10.0
const K0_MPC    = 0.05
const N_NG      = 2
const REDSHIFTS = [("z12", 12.0), ("z10", 10.0), ("z6", 6.0),
                   ("z3",   3.0), ("z1",   1.0), ("z0", 0.0)]
const NREAL     = 4
# Realization r uses seed BASE_SEED + r - 1, the SAME seeds at every amplitude. That
# correlation is what makes n_NG/n_G precise at fixed cost (see CLAUDE.md, "Comparing
# n_NG / n_G with FRMF"): large-scale mode fluctuations cancel in the ratio.
const BASE_SEED = 1000
const N_GRID    = 1024
const L_BOX     = 64.0
const N_R       = 30
const F_MIN     = 0.2

const DEFAULT_OUTDIR = joinpath(@__DIR__, "..", "results", "baldi_nonlocal_L64_N1024")

unit_file(outdir, amp_tag, r, z_tag) =
    joinpath(outdir, "mf_$(amp_tag)_r$(r)_$(z_tag).h5")

# A unit output counts as done only if it exists, opens, and carries complete=true --
# so a file truncated by a crash or a reboot is redone rather than silently trusted.
function is_done(path::String)
    isfile(path) || return false
    try
        return h5open(path, "r") do f
            haskey(HDF5.attributes(f), "complete") && read(HDF5.attributes(f)["complete"]) == 1
        end
    catch
        return false
    end
end

function save_unit(path::String, r_pp, meta::Dict{String,Any})
    tmp = path * ".tmp"
    isfile(tmp) && rm(tmp; force=true)
    h5open(tmp, "w") do f
        for k in keys(r_pp)
            v = getfield(r_pp, k)
            v isa AbstractArray ? (f[String(k)] = v) :
                                  (HDF5.attributes(f)[String(k)] = v)
        end
        for (k, v) in meta
            HDF5.attributes(f)[k] = v
        end
        HDF5.attributes(f)["complete"] = 1   # written last: the marker of a finished file
    end
    mv(tmp, path; force=true)           # atomic within the same filesystem
end

# --- --status mode ----------------------------------------------------------

function print_status(outdir::String)
    total = 0; ndone = 0
    println("Baldi non-local survey status  (outdir=$outdir)")
    println("  amplitude    " * join([rpad(zt, 5) for (zt, _) in REDSHIFTS], " "))
    for (amp_tag, _) in AMPLITUDES
        for r in 1:NREAL
            marks = String[]
            for (z_tag, _) in REDSHIFTS
                d = is_done(unit_file(outdir, amp_tag, r, z_tag))
                push!(marks, rpad(d ? "done" : "-", 5))
                total += 1; ndone += d ? 1 : 0
            end
            println("  $(rpad(amp_tag, 7)) r$r  " * join(marks, " "))
        end
    end
    @printf("\n%d / %d unit outputs complete (%.1f%%)\n", ndone, total, 100ndone/total)
end

if !isempty(ARGS) && ARGS[1] == "--status"
    print_status(length(ARGS) >= 2 ? ARGS[2] : DEFAULT_OUTDIR)
    exit(0)
end

# --- --collect mode ---------------------------------------------------------
# Assemble the per-unit files into one analysis-ready HDF5: n[amp, realization, z, M]
# (NaN where a unit is missing) plus the coordinate vectors and the model parameters.
# Safe to run while the sweep is still going -- it just reports what is present so far.
function collect_all(outdir::String, dest::String)
    n_a, n_r, n_z = length(AMPLITUDES), NREAL, length(REDSHIFTS)
    n4 = fill(NaN, n_a, n_r, n_z, N_R)
    halos = fill(NaN, n_a, n_r, n_z)
    M = R = nothing
    found = 0
    for (ia, (amp_tag, _)) in enumerate(AMPLITUDES),
        ir in 1:n_r, (iz, (z_tag, _)) in enumerate(REDSHIFTS)
        path = unit_file(outdir, amp_tag, ir, z_tag)
        is_done(path) || continue
        h5open(path, "r") do f
            n4[ia, ir, iz, :] = read(f["n"])
            halos[ia, ir, iz] = read(HDF5.attributes(f)["n_halos_mean"])
            if M === nothing
                M = read(f["M"]); R = read(f["R"])
            end
        end
        found += 1
    end
    found == 0 && error("no completed unit files found in $outdir")
    h5open(dest, "w") do f
        f["n"] = n4                     # (amplitude, realization, redshift, mass)
        f["M"] = M
        f["R"] = R
        f["n_halos_mean"] = halos
        f["fnl_max"]   = [a for (_, a) in AMPLITUDES]
        f["z"]         = [z for (_, z) in REDSHIFTS]
        f["amp_tags"]  = [t for (t, _) in AMPLITUDES]
        f["z_tags"]    = [t for (t, _) in REDSHIFTS]
        f["seeds"]     = [BASE_SEED + r - 1 for r in 1:NREAL]
        at = HDF5.attributes(f)
        at["dim_order"] = "n[amplitude, realization, redshift, mass]"
        at["gaussian_index"] = findfirst(t -> t[2] == 0.0, AMPLITUDES)
        at["N"] = N_GRID; at["L"] = L_BOX; at["n_R"] = N_R
        at["method"] = "P4"; at["model"] = "baldi_tanh"
        at["fnl0_abs"] = FNL0; at["k0_Mpc"] = K0_MPC; at["n_ng"] = N_NG
        at["units_found"] = found
        at["units_total"] = n_a * n_r * n_z
    end
    @printf("collected %d / %d units -> %s\n", found, n_a*n_r*n_z, dest)
end

if !isempty(ARGS) && ARGS[1] == "--collect"
    od = length(ARGS) >= 2 ? ARGS[2] : DEFAULT_OUTDIR
    collect_all(od, length(ARGS) >= 3 ? ARGS[3] : joinpath(od, "..", "baldi_nonlocal_L64_N1024.h5"))
    exit(0)
end

# --- Single-unit run --------------------------------------------------------

length(ARGS) >= 2 || error("usage: job_baldi_nonlocal.jl <amp_tag> <realization> [outdir]  |  --status [outdir]")
amp_tag = ARGS[1]
real_idx = parse(Int, ARGS[2])
outdir   = length(ARGS) >= 3 ? ARGS[3] : DEFAULT_OUTDIR

idx = findfirst(t -> t[1] == amp_tag, AMPLITUDES)
idx === nothing && error("unknown amplitude tag '$amp_tag'; expected one of " *
                         join([t for (t, _) in AMPLITUDES], ", "))
fnl_max = AMPLITUDES[idx][2]
1 <= real_idx <= NREAL || error("realization must be in 1:$NREAL")

mkpath(outdir)
seed = BASE_SEED + real_idx - 1

# Which redshifts still need doing? If none, exit before paying for a field.
todo = [(zt, zv) for (zt, zv) in REDSHIFTS if !is_done(unit_file(outdir, amp_tag, real_idx, zt))]
println("unit amp=$amp_tag (fnl_max=$fnl_max) realization=$real_idx seed=$seed")
if isempty(todo)
    println("  all $(length(REDSHIFTS)) redshifts already complete -- skipping unit")
    exit(0)
end
println("  redshifts to compute: " * join([zt for (zt, _) in todo], ", "))
flush(stdout)

# GPU backend (AMDGPU on the Strix Halo box; CUDA path kept for portability)
gpu_backend = :none
try
    @eval using AMDGPU
    global gpu_backend
    AMDGPU.functional() && (gpu_backend = :amdgpu)
catch
end
if gpu_backend == :none
    try
        @eval using CUDA
        global gpu_backend
        CUDA.functional() && (gpu_backend = :cuda)
    catch
    end
end
gpu_backend == :none && error("No functional GPU (tried AMDGPU.jl, CUDA.jl). " *
                              "P4 at N=1024 needs ~58 GiB of device memory.")
to_device = gpu_backend == :amdgpu ? AMDGPU.ROCArray : CUDA.CuArray
reclaim!() = gpu_backend == :amdgpu ? AMDGPU.reclaim() : CUDA.reclaim()
println("  GPU backend: $gpu_backend")

const FFTW_THREADS = parse(Int, get(ENV, "FFTW_NUM_THREADS", "8"))
cosmo = planck2015()
A = normalize_amplitude(cosmo)

# Generate the z=0 linear field ONCE for this unit, then reuse it at every redshift by
# handing compute_pp a generator closure that just returns it. compute_pp discards the
# third element of the generator's tuple, so `nothing` is fine there.
model = fnl_max == 0.0 ? "gaussian" : "baldi_tanh"
print("  generating field ($model)... "); flush(stdout)
t_gen = @elapsed begin
    delta_hat, norm_factor, _ = if fnl_max == 0.0
        generate_field(N_GRID, L_BOX, A, cosmo; seed=seed)
    else
        fnl0 = sign(fnl_max) * FNL0
        F = make_fnl_tanh(fnl_max, fnl0, cosmo; k0_Mpc=K0_MPC, n_ng=N_NG)
        generate_fk_field(N_GRID, L_BOX, A, cosmo, F; seed=seed)
    end
end
@printf("%.1f s\n", t_gen); flush(stdout)
GC.gc()

cached_generator = (N, L, Aa, c; seed=0, anti=false) -> begin
    anti && error("paired/anti fields are not part of this survey")
    (delta_hat, norm_factor, nothing)
end

for (z_tag, z_val) in todo
    path = unit_file(outdir, amp_tag, real_idx, z_tag)
    @printf("  z=%.1f ... ", z_val); flush(stdout)
    t = @elapsed r_pp = compute_pp(N_GRID, L_BOX, z_val, cosmo;
                                   n_R=N_R, f_min=F_MIN,
                                   barrier=ODETableBarrier(1.0),
                                   Nreal=1, seed=seed,
                                   generator=cached_generator,
                                   fftw_threads=FFTW_THREADS,
                                   to_device=to_device)
    meta = Dict{String,Any}(
        "model"        => model,
        "amp_tag"      => amp_tag,
        "fnl_max"      => fnl_max,
        "fnl0"         => fnl_max == 0.0 ? 0.0 : sign(fnl_max) * FNL0,
        "k0_Mpc"       => K0_MPC,
        "n_ng"         => N_NG,
        "realization"  => real_idx,
        "seed"         => seed,
        "z"            => z_val,
        "N"            => N_GRID,
        "L"            => L_BOX,
        "n_R"          => N_R,
        "method"       => "P4",
        "wall_seconds" => t,
    )
    save_unit(path, r_pp, meta)
    @printf("%.1f s  halos=%.0f  -> %s\n", t, r_pp.n_halos_mean, basename(path))
    flush(stdout)
    # Release this call's ~58 GiB of device arrays before the next redshift allocates.
    GC.gc(); GC.gc(); reclaim!()
end

println("unit amp=$amp_tag r=$real_idx COMPLETE")
