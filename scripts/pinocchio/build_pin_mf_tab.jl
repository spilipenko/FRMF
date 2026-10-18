# scripts/pinocchio/build_pin_mf_tab.jl
# Bin the PINOCCHIO tabulated-P(k) catalogues onto FRMF's own mass grid, in the same layout as
# the sim_*.h5 files, so PINOCCHIO, the N-body and every FRMF method sit on one grid and can be
# compared bin by bin and seed by seed.
#
# PINOCCHIO catalogues list distinct haloes only (no subhaloes), so no PID filter: column 2 is
# the mass in Msun/h. Redshifts are taken from the file names and must match the Gadget runs'
# output list -- the first attempt wrote the ORIGINAL snapshot redshifts (4.3852, 3.1429,
# 1.4513) instead of (4.99898, 2.99992, 1.49935) and had to be redone, so the match is asserted
# here rather than assumed.
#
# Usage: julia --project=. scripts/pinocchio/build_pin_mf_tab.jl <runsdir> <out.h5>

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "..", "src", "FRMF.jl"))
using .FRMF

runsdir = length(ARGS) >= 1 ? ARGS[1] : "/home/sergey/work/gadget-runs/pinocchio/runs_tab"
outfile = length(ARGS) >= 2 ? ARGS[2] : "/tmp/pin_mf_tab.h5"

const N_GRID, L_BOX, N_R = 512, 100.0, 30
const SEEDS = 1:8
const VARIANTS = ["baldi_tab_gaussian", "baldi_tab_fnl_tanh_p1e4", "baldi_tab_fnl_tanh_m1e4"]
const ZTARGET = [4.99898, 2.99992, 1.49935, 0.0]

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "..", "results", "Planck_z99.dat")))
cell = L_BOX/N_GRID
M_grid = mass_from_R.(exp.(range(log(3cell), log(L_BOX/4), length=N_R)), Ref(cosmo))
dlnM = log(M_grid[end]/M_grid[1])/(N_R-1)
edges = vcat(M_grid ./ exp(dlnM/2), M_grid[end]*exp(dlnM/2))
V = L_BOX^3

function read_masses(path)
    m = Float64[]
    for line in eachline(path)
        (isempty(line) || line[1] == '#') && continue
        push!(m, parse(Float64, split(line)[2]))      # column 2 = mass in Msun/h
    end
    m
end
function binmf(ms)
    c = zeros(Int, N_R)
    for m in ms; i = searchsortedlast(edges, m); 1 <= i <= N_R && (c[i] += 1); end
    n = c ./ (V*dlnM); n[c .== 0] .= NaN; (n, c)
end

@printf("PINOCCHIO tabulated runs: %s\n  grid N=%d L=%.0f n_R=%d -> M %.3e .. %.3e\n",
        runsdir, N_GRID, L_BOX, N_R, M_grid[1], M_grid[end])

h5open(outfile, "w") do f
    f["M"] = M_grid; f["z"] = collect(ZTARGET); f["seeds"] = collect(SEEDS)
    for v in VARIANTS
        n_all = fill(NaN, length(SEEDS), length(ZTARGET), N_R)
        c_all = zeros(Int, length(SEEDS), length(ZTARGET), N_R)
        for (is, s) in enumerate(SEEDS)
            d = joinpath(runsdir, "$(v)_s$(s)")
            isdir(d) || error("missing run directory $d")
            for (iz, zt) in enumerate(ZTARGET)
                # locate the catalogue whose embedded redshift matches the target
                cand = filter(x -> occursin("catalog.out", x) && occursin("$(v)_s$(s)", x),
                              readdir(d))
                zs = [parse(Float64, replace(x, "pinocchio." => "")[1:6]) for x in cand]
                k = argmin(abs.(zs .- zt))
                abs(zs[k] - zt)/(1+zt) < 2e-3 ||
                    error("no catalogue near z=$zt in $d (closest $(zs[k])); " *
                          "the run used the wrong output list")
                n, c = binmf(read_masses(joinpath(d, cand[k])))
                n_all[is, iz, :] = n; c_all[is, iz, :] = c
            end
        end
        g = create_group(f, v)
        g["n"] = n_all; g["counts"] = c_all
        tot = sum(c_all, dims=(1,3))
        @printf("  %-26s haloes in-grid per z: %s\n", v,
                join([@sprintf("%d", tot[1,i,1]) for i in 1:length(ZTARGET)], ", "))
    end
    at = HDF5.attributes(f)
    at["N"]=N_GRID; at["L"]=L_BOX; at["n_R"]=N_R
    at["note"] = "PINOCCHIO V5.1, tabulated P(k) sigma_8=0.834, cosmology matched to the Gadget runs"
end
println("wrote $outfile"); println("PINMF_DONE")
