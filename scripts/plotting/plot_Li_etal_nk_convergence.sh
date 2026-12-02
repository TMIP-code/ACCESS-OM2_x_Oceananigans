#!/bin/bash
# NK convergence (1-year drift vs simulated years) for the four Li et al.
# OM2-01 solves: {wthp, wthmp} × {age (forward), re-emergence time (adjoint)}.
#
# 1. Rebuilds each run's `nk_convergence.csv` from its NK logs
#    (scripts/analysis/nk_convergence_table.py), next to the Newton iterates.
# 2. Plots all four (src/plot_nk_convergence.jl).
#
# Light enough for the login node (reads logs + four tiny CSVs) — no PBS job:
#   bash scripts/plotting/plot_Li_etal_nk_convergence.sh
# Extra arguments go to the plot script, e.g. `--x eff_phi_wall_hours`,
# `--y max_drift_years`, `--px 4`, `--output other.png`.

set -euo pipefail

cd /home/561/bp3051/Projects/TMIP/ACCESS-OM2_x_Oceananigans

PARENT_MODEL=ACCESS-OM2-01
TIME_WINDOW=2040-2050
MC=cgridtransports_wparent_upwind3_AB2_kH30_kVML25e-3_kVBG75e-7_mkappaV_LBS
outdir=outputs/comparisons/Li_etal_meltwater
mkdir -p "$outdir"

series=()
for E in wthp wthmp; do
    for S in "" _traf; do
        EXP=01deg_jra55v13_ryf9091_qian_$E
        csv=outputs/$PARENT_MODEL/$EXP/$TIME_WINDOW/periodic/$MC$S/1x4/NK_Q4x4/nk_convergence.csv
        echo "##### $E$S"
        python3 scripts/analysis/nk_convergence_table.py --csv "$csv" \
            logs/julia/$PARENT_MODEL/$EXP/$TIME_WINDOW/periodic/NK/${MC}${S}_Pardiso_prec_*.log
        if [ -z "$S" ]; then
            series+=("$E age=$csv")
        else
            series+=("$E re-emergence=$csv")
        fi
    done
done

julia --project src/plot_nk_convergence.jl \
    --output "$outdir/nk_convergence.png" "$@" "${series[@]}"
