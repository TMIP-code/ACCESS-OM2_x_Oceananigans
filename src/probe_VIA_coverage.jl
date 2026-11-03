"""
Read-only diagnostic: how much of the grid would the *adaptive vertically
implicit* tracer advection (`AdaptiveVerticallyImplicitDiscretization(; cfl)`,
Oceananigans ≥ 0.117, `VERT_IMPLICIT_ADV=yes`) treat implicitly for the
prescribed monthly vertical velocity, as a function of the timestep
Δt = M · Δt_base over the valid `TIMESTEP_MULT` ladder — no model run required.

The adaptive split is purely kinematic. Per (Center, Center, Face) point —
where `w` lives — and per step the scheme evaluates

    α(i,j,k) = |w(i,j,k)| · Δt · Δz⁻¹ᶜᶜᶠ(i,j,k)

(`explicit_velocity_scaleᶜᶜᶠ` in the fork's
`src/Advection/adaptive_implicit_vertical_advection.jl`) and, wherever
`α > cfl`, caps the explicit vertical velocity to `wᵉ = w · cfl/α` and advects
the remainder `wⁱ = w − wᵉ` with first-order upwind inside the implicit
tridiagonal solve. We call such a face **implicit-active**. Because
α(M) = M · α(1) exactly, one pass over the 12 snapshots gives the whole ladder.

Counting convention
- We count **C,C,F faces** (not cells): a face is the thing that is split.
  Each active face adds an implicit-upwind coupling between the two cells it
  separates. Faces k = 1 (sea floor / bottom boundary) and k = Nz+1 (surface)
  carry w = 0 and are never active.
- Only **wet faces** count: `!peripheral_node(i, j, k, grid, Center(), Center(),
  Face())` on the immersed-boundary grid, i.e. faces between two wet cells.
  Faces touching the immersed bottom or a boundary are excluded.
- "Wet columns" are columns (i, j) with at least one wet cell
  (`compute_wet_mask`); a column with a single wet cell has no wet face and
  can never be active, but is still counted in the denominator.
- Δz is the resting (η = 0) partial-cell thickness, i.e. the z★ scaling σ = 1
  as in the offline runs.

With `Cyclical` linear-in-time interpolation the intermediate w are convex
combinations of neighbouring snapshots, so the per-snapshot α bounds α over the
whole year cell-wise.

Outputs (under `outputs/{PM}/{EXP}/{TW}/probe_VIA/cfl{VIA_CFL}/`):
- `VIA_coverage_table.tsv`      one row per M (the stdout table)
- `VIA_coverage_profile_k.tsv`  per-k 12-month-mean active fraction, one column per M
- `VIA_coverage.jld2`           per-M per-month per-column counts + everything above
- `VIA_sum_M{M}.png`, `VIA_max_M{M}.png`, `VIA_months_M{M}.png`  maps (only for M
  with ≥ 1 active face in some month), plus `VIA_profile_k.png`

Env (beyond the usual PARENT_MODEL / EXPERIMENT / TIME_WINDOW / TIMESTEP_MULT /
VELOCITY_SOURCE / W_FORMULATION / PRESCRIBED_W_SOURCE read via
load_project_config and the w-file selection mirrored from setup_model.jl):
  VIA_CFL          – explicit vertical-CFL cap of the adaptive split (default 0.5
                     from env_defaults.sh)
  VIA_MAX_DT_HOURS – cap of the practical ladder, Δt ≤ this (default 18, as in
                     docs/timestep_multiplier.md)
  VIA_PLOTS        – yes | no — produce the PNG maps (default yes)
"""

@info "Loading packages for VIA coverage probe"
flush(stdout); flush(stderr)

using Oceananigans
using Oceananigans.Architectures: CPU
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Grids: znodes, peripheral_node
using Oceananigans.Operators: Δz⁻¹ᶜᶜᶠ
using Oceananigans.OutputReaders: OnDisk
using JLD2
using Printf

include("shared_functions.jl")

################################################################################
# Kernel functions
################################################################################

# α at M = 1 per unit Δt: |w| Δz⁻¹ on wet C,C,F faces, 0 elsewhere. Partial
# cells can give Δz⁻¹ = Inf in fully-immersed cells (0 · Inf = NaN); the wet
# mask removes those, and the isfinite guard is belt-and-braces against
# genuinely bad input (which probe_velocity_extremes.jl is there to catch).
@inline function α_per_Δtᶜᶜᶠ(i, j, k, grid, w)
    wet = !peripheral_node(i, j, k, grid, Center(), Center(), Face())
    @inbounds a = abs(w[i, j, k]) * Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
    return ifelse(wet & isfinite(a), a, zero(a))
end

@inline wet_faceᶜᶜᶠ(i, j, k, grid) =
    ifelse(peripheral_node(i, j, k, grid, Center(), Center(), Face()), 0.0, 1.0)

kfo_ccf(func, grid, args...) = KernelFunctionOperation{Center, Center, Face}(func, grid, args...)

################################################################################
# Configuration
################################################################################

(; parentmodel, experiment, time_window, experiment_dir, monthly_dir, outputdir, Δt_seconds) =
    load_project_config()

cfl_str = require_env("VIA_CFL"; help = "explicit vertical-CFL cap of the adaptive split (env_defaults.sh default 0.5)")
cfl = tryparse(Float64, cfl_str)
(cfl !== nothing && cfl > 0) || error("VIA_CFL must be a positive number (got: \"$cfl_str\")")
max_Δt_hours = parse(Float64, get(ENV, "VIA_MAX_DT_HOURS", "18"))
max_Δt_hours > 0 || error("VIA_MAX_DT_HOURS must be positive (got $max_Δt_hours)")
VIA_PLOTS = get(ENV, "VIA_PLOTS", "yes") == "yes"

VELOCITY_SOURCE = require_env("VELOCITY_SOURCE")
W_FORMULATION = require_env("W_FORMULATION")

# TIMESTEP_MULT ladder: same divisor logic as load_project_config, capped at the
# practical Δt (docs/timestep_multiplier.md "Valid multipliers").
M_env = parse(Int, require_env("TIMESTEP_MULT"))
Δt_base = Δt_seconds / M_env
year_seconds = 365.25 * 86400
N_base = round(Int, year_seconds / Δt_base)
practical_M_max = floor(Int, max_Δt_hours * 3600 / Δt_base)
ladder = filter(≤(practical_M_max), _divisors(N_base))
isempty(ladder) && error("Empty TIMESTEP_MULT ladder (Δt_base = $Δt_base s, cap $max_Δt_hours h)")
nM = length(ladder)

cfl_tag = "cfl" * replace(string(cfl), "." => "p")
out_dir = joinpath(outputdir, "probe_VIA", cfl_tag)
mkpath(out_dir)

@info "Probing VIA coverage" parentmodel experiment time_window cfl Δt_base ladder out_dir
flush(stdout); flush(stderr)

################################################################################
# Grid
################################################################################

grid = load_tripolar_grid(joinpath(experiment_dir, "grid.jld2"), CPU())
(; wet3D) = compute_wet_mask(grid)
Nx, Ny, Nz = size(wet3D)
wet_col = dropdims(any(wet3D; dims = 3); dims = 3)
n_wet_col = count(wet_col)

wet_face = Array(interior(compute!(Field(kfo_ccf(wet_faceᶜᶜᶠ, grid))))) .> 0
size(wet_face) == (Nx, Ny, Nz + 1) || error(
    "Unexpected C,C,F interior size $(size(wet_face)) vs wet3D $(size(wet3D))"
)
n_wet_face = count(wet_face)
n_wet_face_k = vec(count(wet_face; dims = (1, 2)))
# Consistency check of the face mask against the cell mask: an interior face
# is wet iff both adjacent cells are wet; boundary faces are never wet.
n_inconsistent = count(wet_face[:, :, 2:Nz] .!= (wet3D[:, :, 1:(Nz - 1)] .& wet3D[:, :, 2:Nz]))
(n_inconsistent == 0 && count(wet_face[:, :, 1]) == 0 && count(wet_face[:, :, Nz + 1]) == 0) ||
    error("C,C,F wet-face mask is inconsistent with the cell wet mask ($n_inconsistent faces)")
n_wet_col_face = count(dropdims(any(wet_face; dims = 3); dims = 3))

zF = collect(znodes(grid, Center(), Center(), Face()))
length(zF) == Nz + 1 || error("znodes at faces has length $(length(zF)), expected $(Nz + 1)")

latlon = try
    (;
        λ = collect(λnodes(grid, Center(), Center(), Center())),
        φ = collect(φnodes(grid, Center(), Center(), Center())),
    )
catch
    nothing
end
coordstr(i, j) =
    latlon === nothing ? "" :
    @sprintf(" lon=%.2f lat=%.2f", latlon.λ[i, j], latlon.φ[i, j])

@info @sprintf(
    "Grid: %d × %d × %d interior cells; %d wet cells; %d wet C,C,F faces; %d wet columns (%d with ≥1 wet face)",
    Nx, Ny, Nz, count(wet3D), n_wet_face, n_wet_col, n_wet_col_face,
)
flush(stdout); flush(stderr)

################################################################################
# Input w — mirror setup_model.jl so we probe what the model actually advects with
################################################################################

vs_prefix = VELOCITY_SOURCE == "totaltransport" ? "total_transport" : "mass_transport"
w_diag_suffix = VELOCITY_SOURCE == "totaltransport" ?
    "w_diagnosed_totaltransport_monthly" : "w_diagnosed_monthly"
w_diag_file = joinpath(monthly_dir, "$(w_diag_suffix).jld2")
w_parent_file = joinpath(monthly_dir, "w_from_$(vs_prefix)_monthly.jld2")

w_file, w_kind = if W_FORMULATION == "wprescribed"
    src = require_env("PRESCRIBED_W_SOURCE")
    src == "diagnosed" ? (w_diag_file, "prescribed, diagnosed") :
        src == "parent" ? (w_parent_file, "prescribed, parent model") :
        error("PRESCRIBED_W_SOURCE must be diagnosed or parent (got: $src)")
else
    (w_diag_file, "diagnosed online (probing the saved diagnose_w output)")
end
isfile(w_file) || error(
    "Missing w input: $w_file — run the `diagnose_w` (or `vel`) pipeline step first."
)
@info "Probing w: $w_file  [$w_kind]"
flush(stdout); flush(stderr)

# Same file and field the model loads (setup_model.jl uses InMemory); here one
# snapshot at a time (OnDisk) so the probe also fits OM2-01 in modest RAM.
w_fts = FieldTimeSeries(w_file, "w"; architecture = CPU(), grid, backend = OnDisk())
Nt = length(w_fts.times)
times = collect(w_fts.times)
@info "w snapshots: $Nt  (times $(first(times)) … $(last(times)) s)"

################################################################################
# Per-snapshot pass over the ladder
################################################################################

# counts[i, j, t, m]      : active faces in column (i, j), snapshot t, ladder entry m
# active_k[k, t, m]       : active faces at level k
# α1max_col[i, j]         : per-column max over k and t of α at M = 1 (for thresholds)
counts = zeros(Int32, Nx, Ny, Nt, nM)
active_k = zeros(Int64, Nz + 1, Nt, nM)
α1max_col = zeros(Float64, Nx, Ny)
α1max_t = zeros(Float64, Nt)
loc_t = Vector{NTuple{3, Int}}(undef, Nt)
w_at_max_t = zeros(Float64, Nt)

"""
    accumulate_snapshot!(counts, active_k, α1max_col, α1, t, ladder, Δt_base, cfl)

Fold the M = 1 Courant field `α1` (per unit Δt, i.e. |w| Δz⁻¹) of snapshot `t`
into the per-M accumulators. The ladder is ascending, so the set of M for which
a face is active is a suffix: M > cfl / (α1 Δt_base).
"""
function accumulate_snapshot!(counts, active_k, α1max_col, α1, t, ladder, Δt_base, cfl)
    nM = length(ladder)
    Nx, Ny, Nzp1 = size(α1)
    @inbounds for k in 1:Nzp1, j in 1:Ny, i in 1:Nx
        a = α1[i, j, k] * Δt_base
        a > 0 || continue
        α1max_col[i, j] = max(α1max_col[i, j], a)
        a * ladder[nM] > cfl || continue
        m0 = searchsortedlast(ladder, cfl / a) + 1   # first m with ladder[m] · a > cfl
        for m in m0:nM
            counts[i, j, t, m] += one(Int32)
            active_k[k, t, m] += 1
        end
    end
    return nothing
end

for t in 1:Nt
    w = w_fts[t]
    α1 = Array(interior(compute!(Field(kfo_ccf(α_per_Δtᶜᶜᶠ, grid, w)))))
    accumulate_snapshot!(counts, active_k, α1max_col, α1, t, ladder, Δt_base, cfl)
    amax, ci = findmax(α1)
    i, j, k = Tuple(ci)
    α1max_t[t] = amax * Δt_base
    loc_t[t] = (i, j, k)
    w_at_max_t[t] = interior(w)[i, j, k]
    nact = [count(>(0), @view counts[:, :, t, m]) for m in 1:nM]
    @info @sprintf(
        "  snapshot %2d: max α(M=1) = %.4g at (i=%d,j=%d,k=%d) zF=%.1fm%s w=%+.3g m/s;  active faces per M: %s",
        t, α1max_t[t], i, j, k, zF[k], coordstr(i, j), w_at_max_t[t],
        join([@sprintf("%d", sum(@view active_k[:, t, m])) for m in 1:nM], " "),
    )
    flush(stdout); flush(stderr)
end

################################################################################
# Summary table
################################################################################

t_worst = argmax(α1max_t)
iw, jw, kw = loc_t[t_worst]
α1max = α1max_t[t_worst]

sum_counts = dropdims(sum(counts; dims = 3); dims = 3)        # Nx × Ny × nM  (Σ over snapshots)
max_counts = dropdims(maximum(counts; dims = 3); dims = 3)    # Nx × Ny × nM  (max over snapshots)
n_active_tm = dropdims(sum(active_k; dims = 1); dims = 1)      # Nt × nM
frac_face_tm = n_active_tm ./ n_wet_face
frac_face_mean = vec(sum(frac_face_tm; dims = 1)) ./ Nt
frac_face_max = vec(maximum(frac_face_tm; dims = 1))
n_col_tm = [count(>(0), @view counts[:, :, t, m]) for t in 1:Nt, m in 1:nM]
frac_col_mean = vec(sum(n_col_tm; dims = 1)) ./ (Nt * n_wet_col)
frac_col_any = [count(>(0), @view sum_counts[:, :, m]) / n_wet_col for m in 1:nM]
max_col_count = [maximum(@view max_counts[:, :, m]) for m in 1:nM]
max_col_sum = [maximum(@view sum_counts[:, :, m]) for m in 1:nM]
Δt_hours = ladder .* Δt_base ./ 3600

Δt_str(h) = h < 1 ? @sprintf("%4.0f min", 60h) : @sprintf("%5.2f h", h)

header = @sprintf(
    "%4s  %9s  %12s  %12s  %12s  %12s  %7s  %7s  %9s",
    "M", "Δt", "face% mean", "face% max", "col% mean", "col% any", "maxcnt", "maxΣ", "α_max",
)
@info "──────── VIA coverage table (cfl = $cfl, $Nt snapshots, $n_wet_face wet faces, $n_wet_col wet columns) ────────"
@info header
rows = String[]
for m in 1:nM
    row = @sprintf(
        "%4d  %9s  %12.4g  %12.4g  %12.4g  %12.4g  %7d  %7d  %9.4g%s",
        ladder[m], Δt_str(Δt_hours[m]),
        100 * frac_face_mean[m], 100 * frac_face_max[m],
        100 * frac_col_mean[m], 100 * frac_col_any[m],
        max_col_count[m], max_col_sum[m], ladder[m] * α1max,
        ladder[m] == M_env ? "   ← current TIMESTEP_MULT" : "",
    )
    push!(rows, row)
    @info row
end
@info @sprintf(
    "largest α: snapshot %d at (i=%d,j=%d,k=%d) zF=%.1fm%s  w=%+.4g m/s  α(M=1)=%.4g → α = M × %.4g",
    t_worst, iw, jw, kw, zF[kw], coordstr(iw, jw), w_at_max_t[t_worst], α1max, α1max,
)
@info @sprintf(
    "smallest M with any active face: %s;  M at which the worst face becomes active: M > %.3g",
    (idx = findfirst(>(0), frac_face_max); idx === nothing ? "none ≤ $(ladder[end])" : string(ladder[idx])),
    cfl / α1max,
)
@info "Columns: face% = active wet C,C,F faces / wet faces (mean and max over snapshots); " *
    "col% = wet columns with ≥1 active face (mean over snapshots; 'any' = in at least one snapshot); " *
    "maxcnt = largest per-column count in a single snapshot; maxΣ = largest per-column Σ over snapshots; " *
    "α_max = largest |w|Δt/Δz over all wet faces and snapshots."
flush(stdout); flush(stderr)

# TSV of the table
table_file = joinpath(out_dir, "VIA_coverage_table.tsv")
open(table_file, "w") do io
    println(io, "# VIA coverage: cfl=$cfl parentmodel=$parentmodel experiment=$experiment time_window=$time_window w_file=$(basename(w_file))")
    println(io, "# snapshots=$Nt wet_faces=$n_wet_face wet_columns=$n_wet_col Δt_base=$(Δt_base)s")
    println(io, "# worst face: snapshot=$t_worst i=$iw j=$jw k=$kw zF=$(zF[kw]) w=$(w_at_max_t[t_worst]) alpha_M1=$α1max")
    println(io, join(["M", "dt_hours", "frac_faces_mean", "frac_faces_max", "frac_cols_mean", "frac_cols_any", "max_col_count", "max_col_sum", "alpha_max"], "\t"))
    for m in 1:nM
        println(
            io, join(
                [
                    ladder[m], Δt_hours[m], frac_face_mean[m], frac_face_max[m],
                    frac_col_mean[m], frac_col_any[m], max_col_count[m], max_col_sum[m], ladder[m] * α1max,
                ], "\t"
            )
        )
    end
end
@info "Saved $table_file"

# Per-k profile (snapshot-mean active fraction per level, one column per M)
frac_k = zeros(Float64, Nz + 1, nM)
for m in 1:nM, k in 1:(Nz + 1)
    frac_k[k, m] = n_wet_face_k[k] == 0 ? 0.0 : sum(@view active_k[k, :, m]) / (Nt * n_wet_face_k[k])
end
profile_file = joinpath(out_dir, "VIA_coverage_profile_k.tsv")
open(profile_file, "w") do io
    println(io, "# snapshot-mean fraction of wet C,C,F faces at level k that are implicit-active, per M (cfl=$cfl)")
    println(io, join(vcat(["k", "zF_m", "n_wet_faces"], ["M$(M)" for M in ladder]), "\t"))
    for k in 1:(Nz + 1)
        println(io, join(vcat([k, zF[k], n_wet_face_k[k]], frac_k[k, :]), "\t"))
    end
end
@info "Saved $profile_file"

# Everything to JLD2
jld2_file = joinpath(out_dir, "VIA_coverage.jld2")
jldsave(
    jld2_file;
    parentmodel, experiment, time_window, w_file, cfl, Δt_base, ladder, Δt_hours, times,
    counts, sum_counts, max_counts, active_k, frac_k, n_wet_face_k, zF,
    wet_col, n_wet_col, n_wet_face, α1max_col,
    α1max_t, loc_t, w_at_max_t,
    frac_face_mean, frac_face_max, frac_col_mean, frac_col_any, max_col_count, max_col_sum,
)
@info "Saved $jld2_file"
flush(stdout); flush(stderr)

################################################################################
# Plots
################################################################################

if VIA_PLOTS
    @info "Plotting"
    flush(stdout); flush(stderr)
    using CairoMakie
    using GeoMakie
    include(joinpath(@__DIR__, "shared_utils", "plotting_functions.jl"))

    gridmetrics = gridmetrics_from_grid(grid, Nx, Ny)
    lon_window_start = 20

    # Integer count maps: land → NaN (lightgray axis background), zero-count
    # ocean → white (lowclip), counts ≥ 1 → discrete viridis bins.
    function count_map(c)
        x = Float64.(c)
        x[.!wet_col] .= NaN
        return x
    end
    function count_colormap(vmax)
        n = max(Int(vmax), 1)
        return (cgrad(:viridis, n; categorical = true), (0.5, n + 0.5))
    end
    function count_ticks(vmax)
        n = max(Int(vmax), 1)
        step = max(1, ceil(Int, n / 10))
        return collect(1:step:n)
    end

    # Active columns are typically a handful of isolated cells, invisible at
    # figure resolution on a global map — ring each one with a hollow marker
    # so the eye finds them; the colour inside carries the count.
    lon_c = mod.(gridmetrics.lon .- lon_window_start, 360) .+ lon_window_start
    lat_c = gridmetrics.lat
    function draw_count_map!(fig_pos, data, title, vmax; markersize = 9)
        ax = map_axis(fig_pos; title, lon_window_start)
        cm, cr = count_colormap(vmax)
        plt = plotmap!(ax, data, gridmetrics; colorrange = cr, colormap = cm, lowclip = :white, lon_window_start)
        add_coastlines!(ax; lon_window_start)
        act = findall(x -> isfinite(x) && x > 0, data)
        if !isempty(act)
            sc = scatter!(
                ax, lon_c[act], lat_c[act];
                marker = :circle, markersize, color = :transparent, strokecolor = :red, strokewidth = 1,
            )
            translate!(sc, 0, 0, 60)
        end
        return ax, plt
    end

    function save_single_map(path, data, title, vmax, cbar_label)
        fig = Figure(; size = (1400, 760), backgroundcolor = :white)
        ax, plt = draw_count_map!(fig[1, 1], data, title, vmax)
        Colorbar(fig[1, 2], plt; label = cbar_label, ticks = count_ticks(vmax))
        save(path, fig)
        return nothing
    end

    common_title = @sprintf("%s %s %s — VIA cfl=%.3g — w: %s", parentmodel, experiment, time_window, cfl, basename(w_file))

    for m in 1:nM
        M = ladder[m]
        if max_col_sum[m] == 0
            @info "  M = $M: no implicit-active face in any snapshot — skipping maps"
            continue
        end
        tag = @sprintf("M%d", M)
        Δtlabel = @sprintf("M = %d (Δt = %s)", M, strip(Δt_str(Δt_hours[m])))

        save_single_map(
            joinpath(out_dir, "VIA_sum_$(tag).png"), count_map(@view sum_counts[:, :, m]),
            "Σ over $Nt snapshots of implicit-active faces per column — $Δtlabel\n$common_title",
            max_col_sum[m], "implicit-active faces (Σ over $Nt months)",
        )
        save_single_map(
            joinpath(out_dir, "VIA_max_$(tag).png"), count_map(@view max_counts[:, :, m]),
            "Max over $Nt snapshots of implicit-active faces per column — $Δtlabel\n$common_title",
            max_col_count[m], "implicit-active faces (max over $Nt months)",
        )

        # One multi-panel figure per M for the individual snapshots (3 × 4 for 12)
        ncols = 4
        nrows = cld(Nt, ncols)
        fig = Figure(; size = (520 * ncols, 300 * nrows + 80), backgroundcolor = :white)
        Label(
            fig[0, 1:ncols], "Implicit-active faces per column, per snapshot — $Δtlabel\n$common_title";
            fontsize = 18, font = :bold,
        )
        vmax = max_col_count[m]
        plt_ref = nothing
        for t in 1:Nt
            r = (t - 1) ÷ ncols + 1
            c = (t - 1) % ncols + 1
            ax, plt = draw_count_map!(
                fig[r, c], count_map(@view counts[:, :, t, m]), @sprintf("snapshot %02d", t), vmax;
                markersize = 5,
            )
            hidedecorations!(ax; label = false)
            plt_ref = plt
        end
        Colorbar(fig[1:nrows, ncols + 1], plt_ref; label = "implicit-active faces (per month)", ticks = count_ticks(vmax))
        save(joinpath(out_dir, "VIA_months_$(tag).png"), fig)
        @info "  M = $M: saved VIA_sum/VIA_max/VIA_months maps"
        flush(stdout); flush(stderr)
    end

    # Per-k profile of the snapshot-mean active fraction, one line per M
    fig = Figure(; size = (900, 900), backgroundcolor = :white)
    ax = Axis(
        fig[1, 1];
        title = "Snapshot-mean fraction of wet C,C,F faces that are implicit-active, per level\n$common_title",
        xlabel = "fraction of wet faces at level k", ylabel = "face depth zF (m)",
        xscale = log10,
    )
    handles = Any[]
    labels = String[]
    for m in 1:nM
        y = frac_k[:, m]
        any(>(0), y) || continue
        yy = replace(y, 0.0 => NaN)
        color = Makie.wong_colors()[mod1(m, 7)]
        push!(handles, scatterlines!(ax, yy, zF; color, markersize = 6))
        push!(labels, @sprintf("M = %d (Δt = %s)", ladder[m], strip(Δt_str(Δt_hours[m]))))
    end
    isempty(handles) || Legend(fig[1, 2], handles, labels, "TIMESTEP_MULT")
    save(joinpath(out_dir, "VIA_profile_k.png"), fig)
    @info "Saved VIA_profile_k.png"
end

@info "probe_VIA_coverage.jl complete — outputs in $out_dir"
flush(stdout); flush(stderr)
