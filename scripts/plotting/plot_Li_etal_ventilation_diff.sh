#!/bin/bash

#PBS -P y99
#PBS -l mem=48GB
#PBS -q express
#PBS -l ncpus=12
#PBS -l storage=gdata/xp65+gdata/ik11+gdata/cj50+scratch/y99+gdata/y99

#PBS -l jobfs=4GB
#PBS -o logs/PBS/
#PBS -e logs/PBS/
#PBS -l wd

# Surface-ventilation difference (wthmp − wthp) for the Li et al. (2023) OM2-01
# experiments — the ventilation counterpart of plot_Li_etal_meltwater_diff.sh.
# Runs plot_ventilation.jl in its EXPERIMENT_B mode (both experiments at the
# same TIME_WINDOW; diff row = B − A = meltwater effect) and writes next to the
# age-difference panels under outputs/comparisons/Li_etal_meltwater/{MC}/.
# Forward leg → 𝒱↑ (calVup); add TRAF=yes for the adjoint 𝒱↓ (calVdown).
# Resources match plotventilation at 0.1° (6 min / 16 GB observed).
#
# Example (forward):
#   PARENT_MODEL=ACCESS-OM2-01 TIME_WINDOW=2040-2050 GRID_HZ=4 \
#   ADVECTION_SCHEME=upwind3 PARTITION=1x4 \
#   qsub -v PARENT_MODEL,TIME_WINDOW,GRID_HZ,ADVECTION_SCHEME,PARTITION \
#     scripts/plotting/plot_Li_etal_ventilation_diff.sh

set -euo pipefail

repo_root=/home/561/bp3051/Projects/TMIP/ACCESS-OM2_x_Oceananigans
cd $repo_root

# A = baseline (wind+thermal only) is the script's EXPERIMENT; B = with meltwater.
export EXPERIMENT=${EXPERIMENT_A:-01deg_jra55v13_ryf9091_qian_wthp}
export EXPERIMENT_B=${EXPERIMENT_B:-01deg_jra55v13_ryf9091_qian_wthmp}
export LABEL_A=${LABEL_A:-"wthp (WT)"}
export LABEL_B=${LABEL_B:-"wthmp (WT+MW)"}
source scripts/env_defaults.sh

export VENT_PLOT_DIR=outputs/comparisons/Li_etal_meltwater/$MODEL_CONFIG

echo "Ventilation diff: A=$EXPERIMENT  B=$EXPERIMENT_B  MC=$MODEL_CONFIG  TRAF=$TRAF"
log_dir=logs/julia/$PARENT_MODEL/comparisons/Li_etal_meltwater/$LOG_TW_TAG
mkdir -p "$log_dir"
job_id="${PBS_JOBID:-interactive}"
julia --project src/plot_ventilation.jl &> "$log_dir/ventilation_${MODEL_CONFIG}_${job_id}.log"
echo "Done running plot_ventilation.jl (EXPERIMENT_B mode)"
