#!/bin/bash

#PBS -P y99
#PBS -l mem=48GB
#PBS -q express
#PBS -l ncpus=12
#PBS -l walltime=01:00:00
#PBS -l storage=gdata/xp65+gdata/ik11+gdata/cj50+scratch/y99+gdata/y99

#PBS -l jobfs=4GB
#PBS -o logs/PBS/
#PBS -e logs/PBS/
#PBS -l wd

# Read-only probe of how much of the grid the adaptive vertically implicit
# advection (VERT_IMPLICIT_ADV=yes, AdaptiveVerticallyImplicitDiscretization)
# would treat implicitly for the prescribed monthly w, across the TIMESTEP_MULT
# ladder. CPU only, no model run, one w snapshot in memory at a time.
# 12 CPUs × 4 GB (NCI charging granularity); OM2-1 needs far less.
#
# Submitted via the driver's `probeVIA` step, e.g.:
#   PARENT_MODEL=ACCESS-OM2-1 JOB_CHAIN=probeVIA bash scripts/driver.sh
#   PARENT_MODEL=ACCESS-OM2-025 VIA_CFL=0.3 JOB_CHAIN=probeVIA bash scripts/driver.sh
#
# Optional: VIA_CFL (default 0.5), VIA_MAX_DT_HOURS (default 18),
# VIA_PLOTS (yes|no), WALLTIME_PROBE. See docs/VIA_coverage.md.

set -euo pipefail

repo_root=/home/561/bp3051/Projects/TMIP/ACCESS-OM2_x_Oceananigans
cd $repo_root
source scripts/env_defaults.sh

log_dir=logs/julia/$PARENT_MODEL/$EXPERIMENT/$LOG_TW_TAG/probe
mkdir -p "$log_dir"
job_id="${PBS_JOBID:-interactive}"
echo "Probing VIA coverage for $EXPERIMENT ($TIME_WINDOW), VIA_CFL=$VIA_CFL"
julia --project src/probe_VIA_coverage.jl &> "$log_dir/VIA_${job_id}.log"
echo "Done. Log: $log_dir/VIA_${job_id}.log"
