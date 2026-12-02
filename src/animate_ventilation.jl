"""
Animate the surface ventilation diagnostic `calVdown` over the year, from the
half-monthly snapshots of the 1-year re-run of a converged periodic-NK age
solution (the same `age_periodic_1year.jld2` FieldTimeSeries that
`compute_ventilation_diagnostic.jl` reads).

For each output frame the surface (`k = Nz`) age field is interpolated in time,
mapped to `calVdown = V_surf · age_surf / (τ · Az_surf)`, normalised with
`1e16 / vtot`, and drawn as a per-cell quad mesh on the tripolar grid (the
`plotmap!` helper) with the same orange pseudo-log colour scale as the static
`plot_ventilation.jl`. The colour scale is fixed across frames.

Writes one MP4 per (PM, EXP, TW, leg) to the same `plots/` dir as the age
animations:
  outputs/{PM}/{EXP}/{TW}/periodic/{MC}/1year/{solver_tag}/plots/calVup_forward_movie.mp4
  outputs/{PM}/{EXP}/{TW}/periodic/{MC}_traf/1year/{solver_tag}/plots/calVdown_adjoint_movie.mp4

The forward leg's FTS gives the forward-age-based 𝒱↑; the `_traf` (adjoint) leg
gives the adjoint-age-based 𝒱↓ — matching `plot_ventilation.jl`.

This is a standalone CPU script (no GPU needed), submitted after the 1-year
re-run completes.

Usage — interactive:
```
qsub -I -P y99 -l mem=24GB -q express -l walltime=00:30:00 -l ncpus=4 \\
     -l storage=gdata/xp65+gdata/ik11+scratch/y99+gdata/y99 -o logs/PBS/ -j oe
cd /home/561/bp3051/Projects/TMIP/ACCESS-OM2_x_Oceananigans
julia --project src/animate_ventilation.jl
```

Environment variables:
  PARENT_MODEL, EXPERIMENT (auto from PM if unset), TIME_WINDOW,
  VELOCITY_SOURCE, W_FORMULATION, ADVECTION_SCHEME, TIMESTEPPER,
  LINEAR_SOLVER (default Pardiso), LUMP_AND_SPRAY, TRAF, OMEGA,
  PARTITION_X/Y, VENT_LEVELS_P, VENT_N_FRAMES (default 144), VENT_FRAMERATE (24).
"""

@info "Loading packages"
flush(stdout); flush(stderr)

using Oceananigans
using Oceananigans.Architectures: CPU
using Oceananigans.Units: Time
using CairoMakie
using GeoMakie
using GeometryBasics
using JLD2
using Printf
using Statistics

@info "Packages loaded"
flush(stdout); flush(stderr)

################################################################################
# Configuration
################################################################################

include("shared_functions.jl")
include(joinpath(@__DIR__, "shared_utils", "plotting_functions.jl"))

(; parentmodel, experiment, time_window, experiment_dir, outputdir, Δt_seconds) =
    load_project_config()

model_config = require_env("MODEL_CONFIG")

LINEAR_SOLVER = get(ENV, "LINEAR_SOLVER", "Pardiso")
(LINEAR_SOLVER ∈ ("Pardiso", "ParU", "UMFPACK")) ||
    error("LINEAR_SOLVER must be one of: Pardiso, ParU, UMFPACK (got: $LINEAR_SOLVER)")

ls = parse_lump_and_spray()
lumpspray_tag = ls.tag

TRAF = lowercase(get(ENV, "TRAF", "no")) == "yes"
(; leg_tag, calV_tag, leg_label_long) = ventilation_leg(TRAF)

px = parse(Int, get(ENV, "PARTITION_X", "1"))
py = parse(Int, get(ENV, "PARTITION_Y", "1"))
gpu_tag = (px == 1 && py == 1) ? "" : "$(px)x$(py)"

# Search both the gpu_tag root and the bare gpu_tag-less root (some partitioned
# runs, e.g. OM2-025 1x2, wrote to `periodic/{MC}` without a `{gpu_tag}` part).
periodic_roots = unique(
    [
        isempty(gpu_tag) ?
            joinpath(outputdir, "periodic", model_config) :
            joinpath(outputdir, "periodic", model_config, gpu_tag),
        joinpath(outputdir, "periodic", model_config),
    ]
)

omega = parse_omega()
omega_suffix = omega.suffix
fts_basename = "age_periodic_1year$(omega_suffix).jld2"

fts_candidates = unique(
    [
        joinpath(root, "1year", "$(LINEAR_SOLVER)_$(tag)", fts_basename)
            for root in periodic_roots
            for tag in (lumpspray_tag, "LSprec", "prec")
    ]
)
fts_hit = findfirst(isfile, fts_candidates)
fts_hit === nothing && error(
    "No 1-year periodic age FieldTimeSeries found. Tried:\n" *
        join(["  " * f for f in fts_candidates], "\n") *
        "\nRun the 1-year re-run step (`run1yrNK` in driver.sh) first.",
)
fts_file = fts_candidates[fts_hit]
plot_dir = joinpath(dirname(fts_file), "plots")
mkpath(plot_dir)

n_frames = parse(Int, get(ENV, "VENT_N_FRAMES", "144"))
framerate = parse(Int, get(ENV, "VENT_FRAMERATE", "24"))

τ = 3 * Δt_seconds

@info "animate_ventilation.jl configuration"
@info "- PARENT_MODEL  = $parentmodel"
@info "- TIME_WINDOW   = $time_window"
@info "- model_config  = $model_config"
@info "- leg           = $leg_tag"
@info "- FTS input     = $fts_file"
@info "- output dir    = $plot_dir"
@info "- frames        = $n_frames @ $framerate fps"
@info "- τ = 3·Δt      = $(τ) s"
flush(stdout); flush(stderr)

################################################################################
# Load grid, FTS, and surface metrics
################################################################################

@info "Loading grid"
flush(stdout); flush(stderr)
grid_file = joinpath(experiment_dir, "grid.jld2")
grid = load_tripolar_grid(grid_file, CPU())

@info "Loading age FieldTimeSeries from $fts_file"
flush(stdout); flush(stderr)
# InMemory(2): keep only 2 snapshots resident (was the default InMemory(), i.e.
# all 25 ≈ 160 GB at OM2-01); 2 is the minimum for `Time` interpolation.
# Changed after commit a93b4df; revert here if snapshot access misbehaves.
# Pass the grid loaded above (and no BCs — only interiors are read): files
# written under an older Oceananigans fail to reconstruct their serialized
# tripolar grid on ≥ 0.117.
age_fts = FieldTimeSeries(fts_file, "age"; grid, boundary_conditions = nothing, backend = InMemory(2))
n_times = length(age_fts.times)
@info "Found $n_times snapshots; stop_time = $(age_fts.times[end]) s"

(; wet3D, idx, Nidx) = compute_wet_mask(grid)
Nx′, Ny′, Nz′ = size(wet3D)
k_surf = Nz′
wet_surf = wet3D[:, :, k_surf]

vol_3D = Array(interior(compute_volume(grid)))
V_surf = vol_3D[:, :, k_surf]
vtot = sum(vol_3D[idx])

Az_full = load(grid_file, "Azᶜᶜᵃ")
Hx = grid.underlying_grid.Hx
Hy = grid.underlying_grid.Hy
Az_surf = Az_full[Hx .+ (1:Nx′), Hy .+ (1:Ny′)]

norm_factor = 1.0e16 / vtot

# calVdown (normalised) for the surface age field `age_surf` (Nx′×Ny′, seconds).
function calV_from_age_surf(age_surf)
    cv = (V_surf .* age_surf) ./ (τ .* Az_surf) .* norm_factor
    cv[.!wet_surf] .= NaN
    return cv
end

################################################################################
# Grid metrics + coastlines (same as plot_ventilation.jl)
################################################################################

# Build the (4, Nx, Ny) curvilinear gridmetrics for plotmap! and the GeoMakie
# coastline overlay via the shared helpers in plotting_functions.jl.
gridmetrics = gridmetrics_from_grid(grid, Nx′, Ny′)

lon_window_start = 20

################################################################################
# Fixed colour scale — picked from the max over snapshots 1..(n_times-1)
################################################################################

function pick_levels(maxv; user_p = nothing)
    p = if user_p !== nothing
        user_p
    else
        k = floor(Int, log10(maxv / 30))
        10.0^k
    end
    return Float32[0, p, 3p, 10p, 30p, 100p]
end

# Read each snapshot once and keep only its surface slab; frames below are
# linear interpolations of these 2D slabs (exactly what `age_fts[Time(t)]`
# would give at the surface, without the full-3D interpolated Field per frame
# that made this ~80 s/frame at 0.1° before commit c8ddef5).
@info "Extracting surface slabs of $n_times snapshots"
flush(stdout); flush(stderr)
surf_snap = [Float64.(@view interior(age_fts[n])[:, :, k_surf]) for n in 1:n_times]

@info "Scanning snapshots for colour-scale max"
flush(stdout); flush(stderr)
maxv = maximum(1:(n_times - 1)) do n
    cv = calV_from_age_surf(surf_snap[n])
    return maximum(filter(isfinite, cv); init = 0.0)
end
user_p = (haskey(ENV, "VENT_LEVELS_P") && !isempty(ENV["VENT_LEVELS_P"])) ?
    parse(Float64, ENV["VENT_LEVELS_P"]) : nothing
levels_mean = pick_levels(maxv; user_p)
@info "Movie levels = $levels_mean  (data max ≈ $maxv)"

################################################################################
# Zonal integral — bin (calV * Az) into 1° latitude bands (same definition as
# plot_ventilation.jl): calV is % v_tot per 1e14 m², so the sum over a 1° band
# of calV · Az / 1e14 is in % v_tot / °lat.
################################################################################

const DLAT = 1.0
const LAT_BIN_EDGES = collect((-90.0):DLAT:90.0)
const LAT_BIN_CENTRES = LAT_BIN_EDGES[1:(end - 1)] .+ DLAT / 2
lat2D = gridmetrics.lat

function zonal_integral(calV, Az, lat2D)
    Nb = length(LAT_BIN_CENTRES)
    z = zeros(Float64, Nb)
    @inbounds for j in axes(calV, 2), i in axes(calV, 1)
        v = calV[i, j]
        isfinite(v) || continue
        b = Int(floor((lat2D[i, j] + 90) / DLAT)) + 1
        (b < 1 || b > Nb) && continue
        z[b] += v * Az[i, j] / 1.0e14
    end
    return z
end

# Fixed x-range for the zonal panel: frames are linear interpolations of the
# snapshots and the zonal integral is linear, so the snapshot max bounds them.
zint_max = maximum(1:(n_times - 1)) do n
    return maximum(zonal_integral(calV_from_age_surf(surf_snap[n]), Az_surf, lat2D))
end
@info "Zonal-integral max over snapshots ≈ $zint_max % v_tot / °lat"

cm_mean = cgrad(withwhitelow(Makie.ColorSchemes.Oranges), length(levels_mean); categorical = true)
highclip_mean = cm_mean[end]
cm_mean = cgrad(collect(cm_mean[1:(end - 1)]); categorical = true)
scale_mean = mk_piecewise_linear(levels_mean)

################################################################################
# Build figure and record
################################################################################

year_s = 365.25 * 86400
stop_time = age_fts.times[end]
frame_times = range(0, stop_time; length = n_frames + 1)[1:n_frames]

xticks_map = -0:90:1000
yticks_map = -90:30:90
mean_label = rich("% v", subscript("tot"), " / (10,000 km)", superscript("2"))

fig = Figure(; size = (1100, 620), fontsize = 14)
title_obs = Observable("")
# Fixed 2:1 map box (360° × 180°) so a 1° × 1° cell is square.
ax = Axis(
    fig[1, 2];
    width = 960, height = 480,
    title = title_obs,
    backgroundcolor = :lightgray,
    xgridvisible = false, ygridvisible = false,
    xticks = (xticks_map, lonticklabel.(xticks_map)),
    yticks = (yticks_map, latticklabel.(yticks_map)),
)

age_surf_0 = lerp_snapshots(surf_snap, age_fts.times, frame_times[1])
calV_0 = calV_from_age_surf(age_surf_0)
plt = plotmap!(
    ax, calV_0, gridmetrics;
    colorrange = extrema(levels_mean),
    colormap = cm_mean,
    highclip = highclip_mean,
    colorscale = scale_mean,
    lon_window_start,
)
add_coastlines!(ax)
ylims!(ax, (-90, 90))

N_mean = length(levels_mean) - 1
Colorbar(
    fig[1, 1];
    colormap = cm_mean,
    colorrange = (0, N_mean),
    highclip = highclip_mean,
    ticks = (0:N_mean, [isinteger(x) ? string(Int(x)) : string(x) for x in levels_mean]),
    label = mean_label,
    vertical = true, flipaxis = false,
    height = Relative(0.8),
)
# Zonal-integral side panel (shares the map's latitude axis), as in the static
# figure; 0.28 × map width is the Pasquier 2024 template ratio.
ax_zonal = Axis(
    fig[1, 3];
    width = 270, height = 480,
    title = "zonal integral",
    xgridvisible = false, ygridvisible = false,
    yticks = (yticks_map, latticklabel.(yticks_map)),
    xlabel = rich("% v", subscript("tot"), " / °lat"),
)
zint_obs = Observable(zonal_integral(calV_0, Az_surf, lat2D))
lines!(ax_zonal, zint_obs, LAT_BIN_CENTRES; color = :black, linewidth = 2)
xlims!(ax_zonal, (0, 1.05 * zint_max))
ylims!(ax_zonal, (-90, 90))
hideydecorations!(ax_zonal; ticks = false, grid = false)

# Fit the figure to the fixed-size panels, rounded up to even pixel dimensions
# (required by the H.264 encoder).
resize_to_layout!(fig)
resize!(fig, (2 .* cld.(size(fig.scene), 2))...)

outputfile = joinpath(plot_dir, "$(calV_tag)_$(leg_tag)_movie$(omega_suffix).mp4")
@info "Recording $n_frames frames → $outputfile"
flush(stdout); flush(stderr)

# Under TRAF the forcing FTS are reversed in time, so increasing sim-time runs
# backwards through the calendar. Play the frames in reverse so the adjoint
# movie advances in calendar order, and label the title by calendar month
# (= stop_time − t for TRAF; = t for the forward leg).
month_s = year_s / 12
play_order = TRAF ? reverse(1:n_frames) : (1:n_frames)
record(fig, outputfile, play_order; framerate) do i
    age_surf_i = lerp_snapshots(surf_snap, age_fts.times, frame_times[i])
    cv = calV_from_age_surf(age_surf_i)
    plt.color[] = repeat(vec(cv); inner = 4)
    zint_obs[] = zonal_integral(cv, Az_surf, lat2D)
    cal_month = (TRAF ? (stop_time - frame_times[i]) : frame_times[i]) / month_s
    title_obs[] = TRAF ?
        @sprintf(
            "Surface ventilation %s — %s %s (calendar month %.1f)",
            leg_label_long, parentmodel, time_window, cal_month,
        ) :
        @sprintf(
            "Surface ventilation %s — %s %s (t = %.1f months)",
            leg_label_long, parentmodel, time_window, cal_month,
        )
end

@info "animate_ventilation.jl complete — saved $outputfile"
flush(stdout); flush(stderr)
