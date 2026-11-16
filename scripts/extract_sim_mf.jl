# scripts/extract_sim_mf.jl
# Bin Rockstar catalogs into mass functions on FRMF's own mass grid, for every finished box of
# a given variant. Writes n_sim[box, z, M] plus counts, so downstream scripts never re-read the
# 10GB+ catalogs.
#
# Snapshot mapping is read from each catalog header, never assumed (it has changed between run
# generations). out_id_4 duplicates out_id_3 in this run generation and is excluded.
#
# Usage: FRMF_SIMROOT=... julia --project=. scripts/extract_sim_mf.jl <variant_prefix> <out.h5>
#   e.g. ... scripts/extract_sim_mf.jl baldi_tab_fnl_tanh_p1e4 sim_baldi_tab_fnl_tanh_p1e4.h5

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "src", "FRMF.jl"))
using .FRMF

length(ARGS) >= 2 || error("usage: extract_sim_mf.jl <variant_prefix> <out.h5>")
prefix, outfile = ARGS[1], ARGS[2]
const SIMROOT = get(ENV, "FRMF_SIMROOT", "/home/spilipenko/work/FRMF-gadget-hip/out")
# Geometry must match the simulation being read: the mass grid is built from R_min = 3L/N, so
# reading an L=500 run with the L=100 default would bin onto a grid 5x too small in radius and
# silently produce a wrong mass function. Overridable rather than hardcoded for that reason.
const SNAPS   = let r = get(ENV, "FRMF_SIM_SNAPS", "0:3"), p = split(r, ":")
    parse(Int, p[1]):parse(Int, p[end])
end
const N_RUN = parse(Int, get(ENV, "FRMF_SIM_N", "512"))
const L_RUN = parse(Float64, get(ENV, "FRMF_SIM_L", "100.0"))
const N_R   = parse(Int, get(ENV, "FRMF_SIM_NR", "30"))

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
    nM = length(Mgrid); dlnM = log(Mgrid[end]/Mgrid[1])/(nM-1)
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
cell = L_RUN/N_RUN
M_grid = mass_from_R.(exp.(range(log(3cell), log(L_RUN/4), length=N_R)), Ref(cosmo))

# only boxes whose snaps 0-3 are all present
boxes = Tuple{Int,String}[]
for d in sort(readdir(SIMROOT))
    # Match the seed suffix and require what precedes it to be EXACTLY the prefix. A
    # startswith() test is not enough once sigma_8-displaced runs exist: with
    # prefix="baldi_tab_fnl_tanh_m1e4", the directory "..._m1e4_s8M050_s1" also starts with
    # prefix*"_s" and ends in "_s1", so it would be read as fiducial seed 1 and collide with
    # the real one.
    sd = match(r"_s(\d+)$", d); sd === nothing && continue
    d[1:end-length(sd.match)] == prefix || continue
    all(isfile(joinpath(SIMROOT, d, "rockstar", "out_id_$(s).list")) for s in SNAPS) || continue
    push!(boxes, (parse(Int, sd.captures[1]), d))
end
isempty(boxes) && error("no complete boxes for prefix $prefix under $SIMROOT")
@printf("variant %s: %d complete boxes (seeds %s)\n", prefix, length(boxes),
        join([string(b[1]) for b in boxes], ","))
@printf("  grid: N=%d L=%.0f n_R=%d -> M in [%.3e, %.3e] h-1 Msun, snaps %s\n",
        N_RUN, L_RUN, N_R, M_grid[1], M_grid[end], SNAPS)

zs = fill(NaN, length(SNAPS)); L_sim = NaN; mpart = NaN
z_per_snap = Dict{Int,Vector{Float64}}()
n_sim = fill(NaN, length(boxes), length(SNAPS), N_R)
c_sim = zeros(Int, length(boxes), length(SNAPS), N_R)
for (ib,(sd,d)) in enumerate(boxes), (iz,s) in enumerate(SNAPS)
    path = joinpath(SIMROOT, d, "rockstar", "out_id_$(s).list")
    z = 1/header_num(path, r"^#a = ([0-9.eE+-]+)") - 1
    global L_sim = header_num(path, r"Box size:\s*([0-9.eE+-]+)")
    global mpart = header_num(path, r"Particle mass:\s*([0-9.eE+-]+)")
    # Boxes do not land on exactly the same redshift: a snapshot is written at the first step
    # past its scale factor, and the step sequence differs slightly per run. Record the spread
    # rather than demanding equality -- but still fail if it is large enough to matter.
    push!(get!(z_per_snap, iz, Float64[]), z)
    isnan(zs[iz]) && (zs[iz] = z)
    mv = read_isolated_mvir(path)
    n, cnt = binned_mf(mv, L_sim^3, M_grid)
    n_sim[ib,iz,:] = n; c_sim[ib,iz,:] = cnt
    @printf("  s%-2d snap %d  z=%.5f  %8d isolated halos  %2d occupied bins\n",
            sd, s, z, length(mv), count(>(0), cnt)); flush(stdout)
end
@printf("  box L=%.1f h-1 Mpc, particle mass %.4e h-1 Msun (M_grid[1] = %.0f particles)\n",
        L_sim, mpart, M_grid[1]/mpart)
# Snapshot redshifts: use the mean across boxes, and say how far apart they were.
for (iz, s) in enumerate(SNAPS)
    v = get(z_per_snap, iz, Float64[]); isempty(v) && continue
    zs[iz] = sum(v)/length(v)
    spread = (maximum(v) - minimum(v)) / (1 + zs[iz])
    spread > 0.01 && error("snap $s redshifts differ by $(round(100spread, digits=2))% " *
                           "across boxes ($(minimum(v)) to $(maximum(v))) -- too much to average")
    spread > 1e-6 && @printf("  note: snap %d z spans %.5f-%.5f across boxes (%.3f%% in 1+z), using mean %.5f\n",
                             s, minimum(v), maximum(v), 100spread, zs[iz])
end

# The catalog header is the authority on the box. If it disagrees with the grid we just binned
# onto, every mass is wrong by (L_grid/L_sim)^3 -- fail rather than write a plausible-looking file.
isapprox(L_sim, L_RUN; rtol=1e-6) ||
    error("box size mismatch: catalogs say L=$L_sim but the mass grid was built with " *
          "L=$L_RUN. Set FRMF_SIM_L=$L_sim.")

h5open(outfile, "w") do f
    f["M"] = M_grid; f["z"] = zs; f["n_sim"] = n_sim; f["counts_sim"] = c_sim
    f["seeds"] = [b[1] for b in boxes]; f["snaps"] = collect(SNAPS)
    at = HDF5.attributes(f)
    at["variant"]=prefix; at["L"]=L_sim; at["particle_mass"]=mpart
    at["N_grid"]=N_RUN; at["L_grid"]=L_RUN; at["n_R"]=N_R
    at["dim_order"]="n_sim[box, redshift, mass]"
end
println("wrote $outfile"); println("EXTRACT_DONE")
