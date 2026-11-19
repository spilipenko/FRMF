# scripts/retag_parts.jl
# One-time migration: rename the pre-existing per-unit part files from the retired letter-based
# method tags (A/B/D/DD/E/E2/PR1-PR4) to the new method_barrier tags. Idempotent: already-
# renamed files are left alone, and a tag whose target already exists is skipped.
#
# Retired tags (E2mod, PR4f095, P1) are deliberately NOT remapped -- they are not part of the
# 3 x 6 grid and are simply not collected into the final HDF5.

const RETAG = Dict(
    "A"   => "exceedance_constant",
    "B"   => "shoreline_constant",
    "D"   => "shoreline_st",
    "DD"  => "shoreline_diffusing",
    "E"   => "shoreline_deformation",
    "E2"  => "shoreline_odetable",
    "PR1" => "pp_constant",
    "PR2" => "pp_esptau",
    "PR3" => "pp_deformation",
    "PR4" => "pp_odetable",
)

const PARTDIRS = [
    joinpath(@__DIR__, "..", "results", "comparison", "total", "parts"),
    joinpath(@__DIR__, "..", "results", "comparison", "bphi", "parts"),
]

function main()
    renamed = 0
    for dir in PARTDIRS
        isdir(dir) || continue
        for f in sort(readdir(dir))
            m = match(r"([^_]+)_z\d+\.h5$", f)
            m === nothing && continue
            old = m.captures[1]
            haskey(RETAG, old) || continue
            new = f[1:m.offset-1] * RETAG[old] * f[m.offset + length(old):end]
            new == f && continue
            src = joinpath(dir, f); dst = joinpath(dir, new)
            isfile(dst) && (println("skip (target exists): ", f); continue)
            mv(src, dst)
            renamed += 1
            println("$(basename(src)) -> $(basename(dst))")
        end
    end
    println("RENAMED $renamed part file(s)")
end

main()
