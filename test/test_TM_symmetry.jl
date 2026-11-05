"""
Test structural symmetry of transport matrix M and coarsened matrix Mc = LUMP * M * SPRAY.

Also checks that sparsity(LUMP) == sparsity(SPRAY').

Usage:
    PARENT_MODEL=ACCESS-OM2-1 TIME_WINDOW=1958-1987 ... julia --project test/test_TM_symmetry.jl
"""

using Oceananigans
using Oceananigans.Grids: rnodes, Center, Face, CenterFolded
using NCDatasets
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
    # Characterise the fold mapping of the one-sided couplings: (row j, col j) and (row i + col i)
    Nx = size(wet3D, 1)
    jj = Dict{Tuple{Int, Int}, Int}()
    isum = Dict{Tuple{Int, Int, Int}, Int}()   # (row j, col j, row i + col i) → count
    for (r, c) in asym_pairs
        ri, rj, _ = Tuple(idx[r]); ci, cj, _ = Tuple(idx[c])
        jj[(rj, cj)] = get(jj, (rj, cj), 0) + 1
        isum[(rj, cj, ri + ci)] = get(isum, (rj, cj, ri + ci), 0) + 1
    end
    @info "  (row j, col j) histogram of one-sided entries: " * join(["$k:$v" for (k, v) in sort(collect(jj))], " ")
    top = sort(collect(isum); by = last, rev = true)[1:min(end, 12)]
    @info "  (row j, col j, row i + col i) top combos (Nx=$Nx, so Nx+1 = F-pivot mirror, Nx = shifted): " * join(["$k:$v" for (k, v) in top], " ")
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
        # raw bottom height as saved by create_grid.jl (what 0.107 used directly);
        # 0.117 stores a clamped/adjusted "numerical" height in ib.bottom_height instead
        hb_raw = Array(load(grid_file, "bottom"))
        hb = hb_raw[1:size(wet3D, 1), 1:size(wet3D, 2)]
        Nx, Ny, Nz = size(wet3D)
        @info "  raw bottom: size=$(size(hb_raw)), range=$(extrema(hb))"
        # how many raw-bottom cells are thin partial cells (open fraction < ε) under the 0.107 rule?
        let nthin = 0, nthin_now_wet = 0
            for j in 1:Ny, i in 1:Nx
                hb[i, j] ≥ 0 && continue
                k = findfirst(k -> zf[k] ≤ hb[i, j] < zf[k + 1], 1:Nz)
                k === nothing && continue
                frac = (zf[k + 1] - hb[i, j]) / Δr[k]
                if frac < ε
                    nthin += 1
                    wet3D[i, j, k] && (nthin_now_wet += 1)
                end
            end
            @info "  columns whose raw bottom lands in a cell with open fraction < ε: $nthin; of these, that cell is wet in the 0.117 mask: $nthin_now_wet"
        end
        wet_old = falses(Nx, Ny, Nz)
        for k in 1:Nz, j in 1:Ny, i in 1:Nx
            r★ = zf[k + 1] - Δr[k] * ε
            wet_old[i, j, k] = !(r★ < hb[i, j])
        end
        # The grid was built with a 0.2 minimum open fraction, stored as Float32, so the strict
        # Float64 rule classifies ~2046 bottom cells with frac = 0.1999995… as immersed although
        # 0.107 kept them wet. Reconstruct the 0.107 mask as strict ∪ {rounding band} and check
        # it reproduces the 0.107 count (2707869 for OM2-1, from the Oct-30 build log).
        frac3D = fill(NaN, Nx, Ny, Nz)
        for j in 1:Ny, i in 1:Nx
            hb[i, j] ≥ 0 && continue
            k = findfirst(k -> zf[k] ≤ hb[i, j] < zf[k + 1], 1:Nz)
            k === nothing && continue
            frac3D[i, j, k] = (zf[k + 1] - hb[i, j]) / Δr[k]
        end
        rounding_band = (0.199 .≤ frac3D .< ε) .& .!wet_old
        wet_old107 = wet_old .| rounding_band
        @info "  0.107 mask reconstruction: strict $(count(wet_old)) + rounding band $(count(rounding_band)) = $(count(wet_old107))  (0.107 build log: Nidx = 2707869 for OM2-1)"
        newly_wet = findall(wet3D .& .!wet_old107)
        newly_dry = findall(.!wet3D .& wet_old107)
        @info "Wet-mask 0.117 vs reconstructed 0.107: newly wet $(length(newly_wet)), newly dry $(length(newly_dry)), net $(length(newly_wet) - length(newly_dry)) (expected net +114)"
        for c in newly_wet[1:min(end, 60)]
            i, j, k = Tuple(c)
            kb = findfirst(k -> zf[k] ≤ hb[i, j] < zf[k + 1], 1:Nz)
            @info "    newly wet $(Tuple(c)): bottom=$(hb[i, j])  bottom cell kb=$kb  z_face_top(k)=$(zf[k + 1])  z_face_bot(k)=$(zf[k])  frac(kb)=$(kb === nothing ? NaN : frac3D[i, j, kb])  wet below? $(k > 1 ? wet3D[i, j, k - 1] : false)  wet above? $(k < Nz ? wet3D[i, j, k + 1] : false)"
        end
        for c in newly_dry[1:min(end, 60)]
            i, j, k = Tuple(c)
            kb = findfirst(k -> zf[k] ≤ hb[i, j] < zf[k + 1], 1:Nz)
            @info "    newly DRY $(Tuple(c)): bottom=$(hb[i, j])  bottom cell kb=$kb  z_face_top(k)=$(zf[k + 1])  z_face_bot(k)=$(zf[k])  frac(kb)=$(kb === nothing ? NaN : frac3D[i, j, kb])"
        end
        # Is the column structure still contiguous (no wet cell below a dry one)?
        nholes = 0
        for j in 1:Ny, i in 1:Nx, k in 2:Nz
            (wet3D[i, j, k - 1] && !wet3D[i, j, k]) && (nholes += 1)
        end
        @info "  columns with a dry cell above a wet cell in the 0.117 mask: $nholes"
        if @isdefined(cells)
            nw = Set(Tuple.(newly_wet))
            @info "  Asymmetric cells that are newly wet: $(count(in(nw), ijk)) / $(length(ijk))"
        end
        # k / j histograms of the newly wet cells
        if !isempty(newly_wet)
            kk = [c[3] for c in newly_wet]; jn = [c[2] for c in newly_wet]
            @info "  newly wet k-histogram: " * join(["k=$k:$(count(==(k), kk))" for k in sort(unique(kk))], " ")
            @info "  newly wet j range: $(extrema(jn)); at fold row j=Ny: $(count(==(Ny), jn))"
        end
    catch e
        @warn "Could not recompute the 0.107 wet mask" exception = (e, catch_backtrace())
    end
end

# Test 1d: probe the north (fold) halo fill of a Center field directly.
# Fill the interior with a unique code, fill halos, and read back which interior cell each
# halo cell at j = Ny+1, Ny+2 maps to. Expected for a face-folded tripolar grid (F-pivot
# zipper): halo(i, Ny+1) == interior(Nx+1-i, Ny) and halo(i, Ny+2) == interior(Nx+1-i, Ny-1).
let
    Nx, Ny, Nz = size(wet3D)
    f = CenterField(grid)
    code(i, j, k) = Float64(i + 1000 * j + 1_000_000 * k)
    for k in 1:Nz, j in 1:Ny, i in 1:Nx
        f[i, j, k] = code(i, j, k)
    end
    fill_halo_regions!(f)
    decode(v) = (Int(mod(v, 1000)), Int(mod(div(v, 1000), 1000)), Int(div(v, 1_000_000)))
    k = 5
    @info "Test 1d: north halo fill of a CenterField (k=$k; expected F-pivot: halo(i,Ny+1) ← (Nx+1-i, Ny))"
    for i in (1, 2, 78, 180, 181, 282, 283, 359, 360)
        h1 = decode(f[i, Ny + 1, k]); h2 = decode(f[i, Ny + 2, k])
        @info "    halo(i=$i, Ny+1) ← $(h1)   halo(i=$i, Ny+2) ← $(h2)   [F-pivot expects ($(Nx + 1 - i), $Ny) and ($(Nx + 1 - i), $(Ny - 1))]"
    end
    @info "  CenterField default BCs: north = $(f.boundary_conditions.north)"
    @info "  grid topology = $(topology(grid))"
end

# Test 1e: which cells differ between the wrong-fold (CenterFolded → UPivot) and the
# right-fold (FaceFolded → FPivot) grids built from the same grid.jld2? This is the
# 2707983 vs 2707869 wet-cell discrepancy seen on Oceananigans 0.117.
let
    grid_wrong = load_tripolar_grid(grid_file, CPU(); fold_topology = CenterFolded)
    wm_wrong = compute_wet_mask(grid_wrong)
    wet_wrong = wm_wrong.wet3D
    Nidx_wrong = wm_wrong.Nidx
    global WET_WRONG = wet_wrong   # for Test 1f
    @info "Test 1e: wet cells — FaceFolded grid: $Nidx, CenterFolded grid: $Nidx_wrong"
    extra = findall(wet_wrong .& .!wet3D)
    missing_ = findall(.!wet_wrong .& wet3D)
    @info "  cells wet only in the CenterFolded grid: $(length(extra)); wet only in FaceFolded: $(length(missing_))"
    Nx, Ny, Nz = size(wet3D)
    for (label, set) in (("only-CenterFolded", extra), ("only-FaceFolded", missing_))
        isempty(set) && continue
        ii = [c[1] for c in set]; jjv = [c[2] for c in set]; kk = [c[3] for c in set]
        @info "  $label: i range $(extrema(ii)), j range $(extrema(jjv)) (at j=Ny: $(count(==(Ny), jjv))), k range $(extrema(kk))"
        @info "  $label k-histogram: " * join(["k=$k:$(count(==(k), kk))" for k in sort(unique(kk))], " ")
        for c in set[1:min(end, 30)]
            i, j, k = Tuple(c)
            # raw bottom and the bottom cell this column should have
            hb_ = Array(load(grid_file, "bottom"))[i, j]
            zf_ = Array(rnodes(grid.underlying_grid, Center(), Center(), Face()))
            kb = findfirst(k -> zf_[k] ≤ hb_ < zf_[k + 1], 1:Nz)
            @info "    $label $(Tuple(c)): raw bottom=$hb_  bottom cell kb=$kb  wet(FaceFolded) below/above: $(k > 1 ? wet3D[i, j, k - 1] : false)/$(k < Nz ? wet3D[i, j, k + 1] : false)  wet(CenterFolded) below/above: $(k > 1 ? wet_wrong[i, j, k - 1] : false)/$(k < Nz ? wet_wrong[i, j, k + 1] : false)"
        end
    end
    # do the immersed boundaries themselves differ (numerical bottom height / bottom index)?
    ib_ok = grid.immersed_boundary; ib_wr = grid_wrong.immersed_boundary
    for name in propertynames(ib_ok)
        a = getproperty(ib_ok, name); b = getproperty(ib_wr, name)
        if a isa AbstractArray
            d = count(collect(parent(a)) .!= collect(parent(b)))
            @info "  immersed_boundary.$name: $(d) differing entries of $(length(a))"
        end
    end
end

# Test 1f: wet cells vs the PARENT model grid (MOM's kmt from ocean_grid.nc).
# Σ kmt over wet columns must equal our Nidx, and every column's wet-cell count must equal kmt.
let
    default_parent_grid = Dict(
        "ACCESS-OM2-1" => "/g/data/ik11/outputs/access-om2/1deg_jra55_iaf_omip2_cycle6/output305/ocean/ocean_grid.nc",
    )
    parent_grid_file = get(ENV, "PARENT_OCEAN_GRID_NC", get(default_parent_grid, parentmodel, ""))
    if isempty(parent_grid_file) || !isfile(parent_grid_file)
        @warn "Test 1f skipped: no parent ocean_grid.nc for $parentmodel (set PARENT_OCEAN_GRID_NC)" parent_grid_file
    else
        kmt = NCDataset(parent_grid_file) do ds
            Array(ds["kmt"][:, :])
        end
        kmt = coalesce.(kmt, 0.0)
        kmt_i = round.(Int, kmt)
        Nx, Ny, Nz = size(wet3D)
        @info "Test 1f: parent kmt: size=$(size(kmt_i)), wet columns=$(count(>(0), kmt_i)), Σkmt=$(sum(kmt_i))  vs Oceananigans Nidx=$Nidx (FaceFolded grid)"
        size(kmt_i) == (Nx, Ny) || @warn "  kmt size ≠ (Nx, Ny)=($Nx, $Ny) — comparing the overlapping block"
        nwet_col = dropdims(sum(wet3D; dims = 3); dims = 3)
        nx = min(Nx, size(kmt_i, 1)); ny = min(Ny, size(kmt_i, 2))
        mism = [(i, j, kmt_i[i, j], nwet_col[i, j]) for j in 1:ny, i in 1:nx if kmt_i[i, j] != nwet_col[i, j]]
        @info "  columns whose wet-cell count ≠ kmt: $(length(mism)) / $(nx * ny)"
        for m in mism[1:min(end, 30)]
            @info "    (i=$(m[1]), j=$(m[2])): kmt=$(m[3])  oceananigans wet cells=$(m[4])"
        end
        if @isdefined(WET_WRONG)
            nwet_col_w = dropdims(sum(WET_WRONG; dims = 3); dims = 3)
            mism_w = count(kmt_i[i, j] != nwet_col_w[i, j] for j in 1:ny, i in 1:nx)
            @info "  (CenterFolded grid: columns ≠ kmt: $mism_w)"
        end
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
