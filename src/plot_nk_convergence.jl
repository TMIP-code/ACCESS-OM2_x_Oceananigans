"""
Plot Newton–Krylov convergence (1-year drift norm) against simulated years.

Reads the tiny `nk_convergence.csv` tables written by
`scripts/analysis/nk_convergence_table.py` (one per NK solve) and draws one
line per solve on a log y-axis.

The x-axis is `eff_sim_years`: simulated years invested in each iterate (the
initial age is at 0), excluding the evaluation of its own residual and the work
that restarts throw away (the Φ! calls a job completed after its last residual,
and the restart's re-evaluation of that residual), i.e. the cost of the same
solve as one uninterrupted job. Restart rows (`restart == 1`) duplicate the previous
residual and are dropped. Use `--x sim_years` for the raw count including the
discarded work, or `--x eff_phi_wall_hours` / `phi_wall_hours` for wall time.

Usage (login node is fine — it only reads a few small CSVs):
```
julia --project src/plot_nk_convergence.jl --output convergence.png \\
    "wthp age=path/to/nk_convergence.csv" "wthp re-emergence=path/to/other.csv" ...
```
Options: `--x COLUMN` (default eff_sim_years), `--y COLUMN` (default
vol_rms_drift_years), `--px PX_PER_UNIT` (default 2).
Series whose label ends in "re-emergence" (or contains "adjoint"/"traf") are
dashed; series sharing the label's first word share a colour.
"""

using CairoMakie
using MakieExtra

function parse_args(args)
    opts = Dict("--output" => "nk_convergence.png", "--x" => "eff_sim_years", "--y" => "vol_rms_drift_years", "--px" => "2")
    series = Tuple{String, String}[]
    i = 1
    while i <= length(args)
        a = args[i]
        if haskey(opts, a)
            opts[a] = args[i + 1]
            i += 2
        else
            occursin("=", a) || error("expected LABEL=path.csv, got: $a")
            label, path = split(a, "="; limit = 2)
            push!(series, (String(label), String(path)))
            i += 1
        end
    end
    isempty(series) && error("no LABEL=path.csv series given")
    return opts, series
end

function read_table(path)
    lines = readlines(path)
    header = split(lines[1], ",")
    rows = [split(l, ",") for l in lines[2:end] if !isempty(strip(l))]
    return Dict(String(h) => [parse(Float64, r[c]) for r in rows] for (c, h) in enumerate(header))
end

const XLABELS = Dict(
    # "eff_sim_years" => "Simulated years invested in the iterate (work discarded at restarts removed)",
    "eff_sim_years" => "Simulated years",
    "sim_years" => "Simulated years (all, including work discarded at restarts)",
    # "eff_phi_wall_hours" => "Wall time inside Φ (hours; work discarded at restarts removed)",
    "eff_phi_wall_hours" => "Wall time inside Φ (hours; work discarded at restarts removed)",
    "phi_wall_hours" => "Wall time inside Φ (hours; all)",
)
const YLABELS = Dict(
    "vol_rms_drift_years" => "Volume-weighted RMS\n1-year drift (years)",
    "max_drift_years" => "Max |1-year drift| (years)",
    "mean_drift_years" => "Mean |1-year drift| (years)",
)

opts, series = parse_args(ARGS)
xcol, ycol = opts["--x"], opts["--y"]

# Colour by the label's first word (e.g. the experiment), in fixed order;
# line style by leg (solid = forward age, dashed = adjoint / re-emergence).
palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
groups = unique(first.(split.(first.(series))))
length(groups) <= length(palette) || error("more than $(length(palette)) colour groups")
isadjoint(label) = occursin(r"re-emergence|adjoint|traf"i, label)

# fig = Figure(; size = (900, 520), fontsize = 14)
fig = Figure(; size = (500, 500), fontsize = 14)
ax = Axis(
    fig[1, 1];
    yscale = log10,
    yticks = LogTicks(-10:0),
    # yticks = BaseMulTicks([1]),
    yminorticks = BaseMulTicks(2:9),
    # ytickformat = EngTicks(),
    xlabel = get(XLABELS, xcol, xcol),
    ylabel = get(YLABELS, ycol, ycol),
    # title = "Newton–Krylov convergence",
    # xgridcolor = (:black, 0.08), ygridcolor = (:black, 0.08),
    yminorticksvisible = true,
    xminorticksvisible = true,
    xminorticks = 0:10:300,
    xticks = 0:50:300,
)
for (label, path) in series
    t = read_table(path)
    keep = t["restart"] .== 0
    x, y = t[xcol][keep], t[ycol][keep]
    color = palette[findfirst(==(first(split(label))), groups)]
    scatterlines!(
        ax, x, y;
        color, label, linewidth = 2, markersize = 9,
        linestyle = isadjoint(label) ? :dash : :solid,
        marker = isadjoint(label) ? :rect : :circle,
    )
    println(label, ": ", length(x), " residuals, final ", ycol, " = ", y[end], " at ", xcol, " = ", x[end])
end

# Twin y-axis on the right (same log scale and limits, no grid): the drift is in
# years, so mark where it equals 1 day, 1 hour, 1 minute and 1 second.
year_s = 365.25 * 86400
ax_right = Axis(
    fig[1, 1];
    yscale = log10,
    yaxisposition = :right,
    yticks = ([year_s, 30*86400, 86400, 3600, 60, 1, 0.1] ./ year_s, ["1 yr", "1 month", "1 d", "1 hr", "1 min", "1 s", "0.1 s"]),
    xgridvisible = false, ygridvisible = false,
    backgroundcolor = :transparent,
)
hidespines!(ax_right)
hidexdecorations!(ax_right)
linkyaxes!(ax, ax_right)

axislegend(ax; position = :rt, framevisible = false)

save(opts["--output"], fig; px_per_unit = parse(Float64, opts["--px"]))
println("Saved ", opts["--output"])
