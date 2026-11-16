#!/usr/bin/env julia
# Extract mass functions from batch6 rockstar catalogs for seeds 2-4
# and update the existing HDF5 files (which only have seed 1)

using HDF5, Printf

const SIMDIR = ENV["FRMF_SIM_DIR"]
const OUTDIR = ENV["FRMF_OUT_DIR"]
const VARIANTS = ["m1e4", "p1e4"]
const SIG8_VARIANTS = ["s8M050", "s8P050"]
const SEEDS = [1, 2, 3, 4]
const NSNAP = 4  # snapshots 0-3 map to z = 5, 3, 1.5, 0

# Mass bins and box size (from existing HDF5)
const REF_H5 = joinpath(SIMDIR, "sim_baldi_tab_fnl_tanh_m1e4_s8M050.h5")
const M_BINS, Z_SNAPS, L_BOX = h5open(REF_H5, "r") do h
    read(h["M"]), read(h["z"]), Float64(attrs(h)["L"])
end

# Compute log-uniform bin edges from centers
function mass_bin_edges(M::Vector{Float64})
    edges = zeros(length(M) + 1)
    for i in 1:length(M)-1
        edges[i+1] = sqrt(M[i] * M[i+1])
    end
    edges[1] = M[1]^2 / edges[2]
    edges[end] = M[end]^2 / edges[end-1]
    return edges
end

const M_EDGES = mass_bin_edges(M_BINS)
const DLN_M = log(M_EDGES[2] / M_EDGES[1])
const V_BOX = L_BOX^3

println("Mass bins: ", length(M_BINS), ", dlnM = ", round(DLN_M, digits=4))
println("Box: L = ", L_BOX, " Mpc/h, V = ", V_BOX, " (Mpc/h)^3")
println("Snapshots: ", Z_SNAPS)

# Read a rockstar catalog and return isolated halo masses (Mvir_all, column 20)
function read_rockstar_masses(path::String)
    masses = Float64[]
    open(path) do io
        for line in eachline(io)
            startswith(line, "#") && continue
            fields = split(line)
            length(fields) >= 42 || continue
            pid = parse(Int, fields[42])
            pid == -1 || continue
            push!(masses, parse(Float64, fields[20]))
        end
    end
    return masses
end

# Bin masses into log-uniform mass bins, return counts per bin
function bin_masses(masses::Vector{Float64}, edges::Vector{Float64})
    counts = zeros(Int, length(edges) - 1)
    for m in masses
        for i in 1:length(edges)-1
            if edges[i] <= m < edges[i+1]
                counts[i] += 1
                break
            end
        end
    end
    return counts
end

# Compute n(M) = counts / (V * dlnM)
function mass_function(counts::Vector{Int}, V::Float64, dlnM::Float64)
    n = zeros(Float64, length(counts))
    for i in eachindex(counts)
        if counts[i] > 0
            n[i] = counts[i] / (V * dlnM)
        end
    end
    return n
end

# Process one (variant, sigma8) combination across all seeds
function process_variant(variant::String, sig8::String)
    h5path = joinpath(SIMDIR, "sim_baldi_tab_fnl_tanh_$(variant)_$(sig8).h5")
    isfile(h5path) || error("Reference HDF5 not found: $h5path")
    
    # Read existing data (seed 1)
    existing = h5open(h5path, "r") do h
        seeds_old = read(h["seeds"])
        counts_old = read(h["counts_sim"])
        n_old = read(h["n_sim"])
        (seeds=seeds_old, counts=counts_old, n=n_old)
    end
    
    println("\n=== $variant / $sig8 ===")
    println("Existing seeds: ", existing.seeds)
    
    # Allocate arrays for all 4 seeds
    nseed = length(SEEDS)
    nM = length(M_BINS)
    nz = length(Z_SNAPS)
    counts_all = zeros(Int, nseed, nz, nM)
    n_all = zeros(Float64, nseed, nz, nM)
    
    # Copy seed 1 data
    counts_all[1, :, :] .= existing.counts[1, :, :]
    n_all[1, :, :] .= existing.n[1, :, :]
    
    # Process seeds 2-4
    for (is, seed) in enumerate(SEEDS)
        seed == 1 && continue  # already loaded
        rundir_base = joinpath(OUTDIR, "baldi_tab_fnl_tanh_$(variant)_$(sig8)_s$(seed)")
        
        println("  Seed $seed:")
        for (iz, snap) in enumerate(0:NSNAP-1)
            catpath = joinpath(rundir_base, "rockstar", @sprintf("out_id_%d.list", snap))
            isfile(catpath) || error("Catalog not found: $catpath")
            
            masses = read_rockstar_masses(catpath)
            counts = bin_masses(masses, M_EDGES)
            n = mass_function(counts, V_BOX, DLN_M)
            
            counts_all[is, iz, :] .= counts
            n_all[is, iz, :] .= n
            
            ntot = sum(counts)
            @printf("    snap %d (z=%.2f): %d halos\n", snap, Z_SNAPS[iz], ntot)
        end
    end
    
    # Write updated HDF5 - overwrite with new data
    h5open(h5path, "w") do h
        # Copy attributes from reference
        attrs(h)["L"] = L_BOX
        attrs(h)["L_grid"] = Float64(100.0)
        attrs(h)["N_grid"] = Int64(512)
        attrs(h)["dim_order"] = "zyx"
        attrs(h)["n_R"] = Int64(30)
        attrs(h)["particle_mass"] = Float64(6.5657e8)
        
        # Write datasets
        h["M"] = M_BINS
        h["z"] = Z_SNAPS
        h["snaps"] = Int64[0, 1, 2, 3]
        h["counts_sim"] = counts_all
        h["n_sim"] = n_all
        h["seeds"] = SEEDS
    end
    
    println("  Updated $h5path: $(nseed) seeds × $nz snaps × $nM bins")
end

# Main
for v in VARIANTS
    for s in SIG8_VARIANTS
        process_variant(v, s)
    end
end

println("\nDone.")
