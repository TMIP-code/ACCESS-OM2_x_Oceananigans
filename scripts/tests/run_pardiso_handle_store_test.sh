#!/bin/bash

#PBS -P y99
#PBS -l mem=48GB
#PBS -q express
#PBS -l ngpus=0
#PBS -l ncpus=12
#PBS -l storage=gdata/xp65+gdata/ik11+gdata/cj50+scratch/y99+gdata/y99

#PBS -l jobfs=4GB
#PBS -o logs/PBS/
#PBS -e logs/PBS/
#PBS -l wd

# Probe MKL Pardiso's handle store/restore (save a factor in one process, reuse it in
# another) on the saved NK preconditioner matrix Q from the offline-factor benchmark.
# The two phases run as separate julia processes. See test/test_pardiso_handle_store.jl.

set -euo pipefail

repo_root=/home/561/bp3051/Projects/TMIP/ACCESS-OM2_x_Oceananigans
cd $repo_root
source scripts/env_defaults.sh

export OFFLINE_BENCH_DIR=${OFFLINE_BENCH_DIR:-$repo_root/outputs/$PARENT_MODEL/$EXPERIMENT/$TIME_WINDOW/TM/$MODEL_CONFIG/Q$LUMP_AND_SPRAY/offline_bench}
[ -f "$OFFLINE_BENCH_DIR/Q.jld2" ] || { echo "ERROR: $OFFLINE_BENCH_DIR/Q.jld2 not found (run JOB_CHAIN=TMofflinefact first)" >&2; exit 1; }

job_id="${PBS_JOBID:-interactive}"
log_dir=logs/julia/$PARENT_MODEL/$EXPERIMENT/$LOG_TW_TAG/test
mkdir -p "$log_dir"

for ph in factor reuse; do
    export PARDISO_STORE_PHASE=$ph
    log_file="$log_dir/pardiso_handle_store_${MODEL_CONFIG}_Q${LUMP_AND_SPRAY}_${ph}_${job_id}.log"
    echo "=== phase=$ph  ->  $log_file ==="
    julia --project test/test_pardiso_handle_store.jl &> "$log_file"
    echo "phase=$ph done"
done

echo "Done running test/test_pardiso_handle_store.jl"
