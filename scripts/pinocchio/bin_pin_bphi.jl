# scripts/pinocchio/bin_pin_bphi.jl
# Bin the PINOCCHIO b_phi ladder catalogues (runs_bphi, p1e4/m1e4 x +/-5% x 4 seeds) onto FRMF's
# mass grid and form b_phi = dln n / dln sigma_8 from the +/-5% pair, per seed then averaged.
# The result is directly comparable to the N-body ladder b_phi (same dln = 0.05, same ICs).
#
#   julia --project=. scripts/pinocchio/bin_pin_bphi.jl [runsdir] [out.h5]

using Printf, Statistics, HDF5
include(joinpath(@__DIR__, "..", "..", "src", "FRMF.jl"))
using .FRMF

runsdir = length(ARGS) >= 1 ? ARGS[1] : "/home/spilipenko/work/gadget-runs/pinocchio/runs_bphi"
outfile = length(ARGS) >= 2 ? ARGS[2] : "/tmp/pin_bphi.h5"

const N_GRID, L_BOX, N_R = 512, 100.0, 30
const DLN = 0.05
const MINC = 50                     # halos per bin per side, matching bphi_sim.jl / analyze_bphi.jl
const VARIANTS = ["p1e4", "m1e4"]
const SEEDS = 1:4
const ZTARGET = [4.99898, 2.99992, 1.49935, 0.0]

cosmo = with_pk_table(planck2015(),
            load_pk_table(joinpath(@__DIR__, "..", "..", "results", "Planck_z99.dat")))
cell = L_BOX / N_GRID
M_grid = mass_from_R.(exp.(range(log(3cell), log(L_BOX/4), length=N_R)), Ref(cosmo))
dlnM = log(M_grid[end]/M_grid[1]) / (N_R - 1)
edges = vcat(M_grid ./ exp(dlnM/2), M_grid[end]*exp(dlnM/2))
V = L_BOX^3

function read_masses(path)
    m = Float64[]
    for line in eachline(path)
        (isempty(line) || line[1] == '#') && continue
        push!(m, parse(Float64, split(line)[2]))   # column 2 = mass in Msun/h
    end
    m
end
function binmf(ms)
    c = zeros(Int, N_R)
    for m in ms; i = searchsortedlast(edges, m); 1 <= i <= N_R && (c[i] += 1); end
    n = c ./ (V*dlnM); n[c .== 0] .= NaN; (n, c)
end

# n and counts for one (variant, tag, seed): (nz x N_R) each
function load_nc(v, tag, s)
    d = joinpath(runsdir, "$(v)_$(tag)_s$(s)")
    n = fill(NaN, length(ZTARGET), N_R); c = zeros(Int, length(ZTARGET), N_R)
    for (iz, zt) in enumerate(ZTARGET)
        cand = filter(x -> occursin("catalog.out", x), readdir(d))
        zs = [parse(Float64, replace(x, "pinocchio." => "")[1:6]) for x in cand]
        k = argmin(abs.(zs .- zt))
        n[iz, :], c[iz, :] = binmf(read_masses(joinpath(d, cand[k])))
    end
    (n, c)
end

h5open(outfile, "w") do f
    f["M"] = M_grid; f["z"] = ZTARGET
    at = HDF5.attributes(f); at["dln_sigma8"] = DLN; at["min_count"] = MINC
    for v in VARIANTS
        # per-seed b_phi, with the min-count cut on both sides
        b = fill(NaN, length(SEEDS), length(ZTARGET), N_R)
        for (is, s) in enumerate(SEEDS)
            nP, cP = load_nc(v, "s8P050", s)
            nM, cM = load_nc(v, "s8M050", s)
            for iz in 1:length(ZTARGET), iM in 1:N_R
                (nP[iz,iM] > 0 && nM[iz,iM] > 0 && cP[iz,iM] >= MINC && cM[iz,iM] >= MINC) || continue
                b[is, iz, iM] = (log(nP[iz,iM]) - log(nM[iz,iM])) / (2DLN)
            end
        end
        bmean = fill(NaN, length(ZTARGET), N_R)
        for iz in 1:length(ZTARGET), iM in 1:N_R
            vals = filter(isfinite, b[:, iz, iM])
            isempty(vals) || (bmean[iz, iM] = mean(vals))
        end
        f["bphi_$(v)"] = bmean
        @printf("%-5s b_phi: z=5 median %.2f, z=0 median %.2f\n", v,
                median(filter(isfinite, bmean[1, :])),
                median(filter(isfinite, bmean[4, :])))
    end
end
println("wrote $outfile"); println("PINBPHI_DONE")
