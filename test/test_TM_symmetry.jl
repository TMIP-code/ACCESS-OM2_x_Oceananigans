"""
Test structural symmetry of transport matrix M and coarsened matrix Mc = LUMP * M * SPRAY.

Also checks that sparsity(LUMP) == sparsity(SPRAY').

Usage:
    PARENT_MODEL=ACCESS-OM2-1 TIME_WINDOW=1958-1987 ... julia --project test/test_TM_symmetry.jl
"""

using Oceananigans
using Oceananigans.Grids: rnodes, Center, Face
using JLD2
using SparseArrays
using LinearAlgebra
import Pardiso

include("../src/shared_functions.jl")

(; parentmodel, experiment_dir, outputdir) = load_project_config()
model_config = require_env("MODEL_CONFIG")

const_dir = joinpath(outputdir, "TM", model_config, "const")
M_file = joinpath(const_dir, "M.jld2")
@info "Loading M from $M_file"
M = load(M_file, "M")
@info "M: $(size(M, 1))×$(size(M, 2)), nnz=$(nnz(M))"

# Test 1: M structural symmetry
@info "Test 1: M structural symmetry"
M_sym = Pardiso.isstructurallysymmetric(M)
@info "  Pardiso.isstructurallysymmetric(M) = $M_sym"
if !M_sym
    # Count asymmetric entries (both directions)
    Mt = sparse(M')
    local n_only_M = 0
    local n_only_Mt = 0
    for j in 1:size(M, 2), i in nzrange(M, j)
        r = M.rowval[i]
        if !(r in view(Mt.rowval, nzrange(Mt, j)))
            n_only_M += 1
        end
    end
    for j in 1:size(Mt, 2), i in nzrange(Mt, j)
        r = Mt.rowval[i]
        if !(r in view(M.rowval, nzrange(M, j)))
            n_only_Mt += 1
        end
    end
    @warn "  Asymmetric entries: $n_only_M in M but not M', $n_only_Mt in M' but not M"
    @info "  nnz(M)=$(nnz(M)), nnz(M')=$(nnz(Mt))"
    # Check diagonal coverage
    local n_missing_diag = 0
    for j in 1:size(M, 2)
        if !(j in view(M.rowval, nzrange(M, j)))
            n_missing_diag += 1
        end
    end
    @info "  Missing diagonal entries: $n_missing_diag / $(size(M, 1))"
end

grid_file = joinpath(experiment_dir, "grid.jld2")
grid = load_tripolar_grid(grid_file, CPU())
(; wet3D, idx, Nidx) = compute_wet_mask(grid)
@info "Wet cells (compute_wet_mask): Nidx = $Nidx; size(M,1) = $(size(M, 1))"
Nidx == size(M, 1) || @warn "wet-mask size ≠ M size — M was built with a different wet mask!"

# Test 1b: where are the asymmetric entries? Map matrix rows/cols back to (i, j, k).
# An entry (r, c) in M but not in M' means cell c feeds cell r without r feeding c.
if !M_sym && Nidx == size(M, 1)
    Mt = sparse(M')
    asym_pairs = Tuple{Int, Int}[]
    for j in 1:size(M, 2), p in nzrange(M, j)
        r = M.rowval[p]
        r in view(Mt.rowval, nzrange(Mt, j)) || push!(asym_pairs, (r, j))
    end
    cells = unique(vcat(first.(asym_pairs), last.(asym_pairs)))
    @info "  Asymmetric pairs: $(length(asym_pairs)); distinct cells involved: $(length(cells))"
    ijk = [Tuple(idx[c]) for c in cells]
    ks = last.(ijk); js = getindex.(ijk, 2)
    Nz = size(wet3D, 3); Ny = size(wet3D, 2)
    @info "  k-level histogram of involved cells: " * join(["k=$k:$(count(==(k), ks))" for k in sort(unique(ks))], " ")
    @info "  j range: $(extrema(js)) (Ny=$Ny; fold row j=Ny involved: $(count(==(Ny), js)))"
    @info "  Bottom-adjacent (cell below is dry) among involved: $(count(c -> (c[3] == 1 || !wet3D[c[1], c[2], c[3] - 1]), ijk)) / $(length(ijk))"
    for (n, (r, c)) in enumerate(asym_pairs[1:min(end, 25)])
        @info "    M[$r,$c]=$(M[r, c]) at row=$(Tuple(idx[r])) col=$(Tuple(idx[c]))  (no reverse entry)"
    end
end

# Test 1c: did the wet mask change vs the Oceananigans 0.107 PartialCellBottom criterion?
# 0.107: immersed iff r★ < rᵇ with r★ = r⁺ − ε·Δr (r⁺ = top face, ε = minimum_fractional_cell_height).
let ib = grid.immersed_boundary
    try
        ug = grid.underlying_grid
        zf = Array(rnodes(ug, Center(), Center(), Face()))        # Nz+1 faces
        Δr = diff(zf)
        ε = ib.minimum_fractional_cell_height
        hb = Array(interior(ib.bottom_height))[:, :, 1]
        Nx, Ny, Nz = size(wet3D)
        wet_old = falses(Nx, Ny, Nz)
        for k in 1:Nz, j in 1:Ny, i in 1:Nx
            r★ = zf[k + 1] - Δr[k] * ε
            wet_old[i, j, k] = !(r★ < hb[i, j])
        end
        # the 0.107 mask also excluded fully-dry columns and anything outside the domain,
        # so compare only where the two differ
        newly_wet = findall(wet3D .& .!wet_old)
        newly_dry = findall(.!wet3D .& wet_old)
        @info "Wet-mask vs 0.107 criterion (ε=$ε): new-wet $(length(newly_wet)), new-dry $(length(newly_dry)), old count $(count(wet_old)), new count $(count(wet3D))"
        for c in newly_wet[1:min(end, 20)]
            i, j, k = Tuple(c)
            @info "    newly wet $(Tuple(c)): bottom_height=$(hb[i, j])  z_face_top=$(zf[k + 1])  z_face_bot=$(zf[k])  frac=$((zf[k + 1] - hb[i, j]) / Δr[k])"
        end
        if @isdefined(cells)
            nw = Set(Tuple.(newly_wet))
            @info "  Asymmetric cells that are newly wet: $(count(in(nw), ijk)) / $(length(ijk))"
        end
    catch e
        @warn "Could not recompute the 0.107 wet mask" exception = (e, catch_backtrace())
    end
end

# Test 2: LUMP/SPRAY via OceanTransportMatrixBuilder
@info "Test 2: LUMP and SPRAY"
v1D = ones(Nidx)

using OceanTransportMatrixBuilder
# lump_and_spray builds a SimpleGraph from the pattern, which must be symmetric;
# fall back to the symdrop'd pattern if raw M is asymmetric so Tests 2-3 still run.
M_for_lump = M_sym ? M : process_sparse_matrix(copy(M), "symdrop")
M_sym || @warn "  Raw M is asymmetric → lumping the symdrop'd pattern instead (nnz=$(nnz(M_for_lump)))"
LUMP, SPRAY, v_c = OceanTransportMatrixBuilder.lump_and_spray(wet3D, v1D, M_for_lump; di = 2, dj = 2, dk = 1)
@info "  LUMP: $(size(LUMP)), nnz=$(nnz(LUMP))"
@info "  SPRAY: $(size(SPRAY)), nnz=$(nnz(SPRAY))"

# Check sparsity(LUMP) == sparsity(SPRAY')
SPRAY_T = sparse(SPRAY')
lump_match = (size(LUMP) == size(SPRAY_T)) &&
    (LUMP.colptr == SPRAY_T.colptr) &&
    (LUMP.rowval == SPRAY_T.rowval)
@info "  sparsity(LUMP) == sparsity(SPRAY'): $lump_match"
if !lump_match
    @info "  nnz(LUMP)=$(nnz(LUMP)), nnz(SPRAY')=$(nnz(SPRAY_T))"
end

# Test 3: Mc structural symmetry
@info "Test 3: Mc = LUMP * M * SPRAY structural symmetry"
Mc = LUMP * M * SPRAY
@info "  Mc: $(size(Mc, 1))×$(size(Mc, 2)), nnz=$(nnz(Mc))"
Mc_sym = Pardiso.isstructurallysymmetric(Mc)
@info "  Pardiso.isstructurallysymmetric(Mc) = $Mc_sym"

# Test 4: symdrop makes M pass Pardiso check
@info "Test 4: symdrop → Pardiso.isstructurallysymmetric"
M_symdrop = process_sparse_matrix(copy(M), "symdrop")
M_symdrop_sym = Pardiso.isstructurallysymmetric(M_symdrop)
@info "  After symdrop: nnz=$(nnz(M_symdrop)), structurally symmetric = $M_symdrop_sym"

# Test 5: symfill makes M pass Pardiso check
@info "Test 5: symfill → Pardiso.isstructurallysymmetric"
M_symfill = process_sparse_matrix(copy(M), "symfill")
M_symfill_sym = Pardiso.isstructurallysymmetric(M_symfill)
@info "  After symfill: nnz=$(nnz(M_symfill)), structurally symmetric = $M_symfill_sym"

# Summary
@info "="^60
@info "Summary"
@info "  M structurally symmetric:        $M_sym"
@info "  LUMP == SPRAY' pattern:          $lump_match"
@info "  Mc structurally symmetric:       $Mc_sym"
@info "  M symdrop → symmetric:           $M_symdrop_sym"
@info "  M symfill → symmetric:           $M_symfill_sym"
all_pass = M_sym && lump_match && Mc_sym && M_symdrop_sym && M_symfill_sym
@info "  All checks passed:               $all_pass"
all_pass || @warn "Some symmetry checks failed — investigate before using Pardiso"
