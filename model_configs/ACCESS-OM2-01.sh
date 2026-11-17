# Model-specific config for ACCESS-OM2-01 (0.1°, eddy-resolving)
# Sourced by env_defaults.sh — provides MODEL_SHORT and walltimes.
#
# NOTE: OM2-01 is eddy-resolving and does NOT use GM parameterization.
# The intake catalog has no ty_trans_rho_gm (or analogues). Scripts that
# read GM variables must treat them as optional for OM2-01 — see
# README § Model notes and src/compute_MOC_rho_timeseries.py.
#
# Walltimes below are placeholders; most of the OM2-* pipeline has not
# been exercised at 0.1°. Adjust when you run.

MODEL_SHORT=OM2-01

# --- GPU queue (H200 needed for 0.1° — 256 GB per H200) ---
GPU_QUEUE=${GPU_QUEUE:-gpuhopper}

# --- Partition (1x4 — four H200 ranks needed for OM2-01 memory; LBS wins) ---
PARTITION=${PARTITION:-1x4}

# --- Velocity source (cgridtransports — OM2-01 has no separate mass-transport intake) ---
VELOCITY_SOURCE=${VELOCITY_SOURCE:-cgridtransports}

# --- Tracer timestep multiplier (Δt = M·Δt_base) ---
# M=1 (Δt=400s). M=2 (Δt=800s) is CFL-unstable here: with monthly κV the age
# field develops sharp fronts that push centered2 advection over its Courant
# limit in the energetic mid-latitude bands → age blow-up (~1e73 yr). Halving
# Δt (M=1) is stable on all ranks; verified run1yr 169643216 (M=1) vs the
# M=2 blow-up 169631164. See also weno5 as an alternative if M=2 is wanted.
TIMESTEP_MULT=${TIMESTEP_MULT:-1}

# --- Wet-cell count of the (serial) immersed grid, per EXPERIMENT (the Qian
# runs use a different bathymetry than the IAF cycles: grid.jld2 files differ).
# Values are the serial `Nidx` printed by every 0.107 TM build of that
# experiment (6 cycle4 builds, 4 Qian builds); the 1x4 per-rank counts sum to
# them exactly. compute_wet_mask errors on mismatch (serial grids only).
# Unknown experiment → "" → check skipped; add its count here once validated.
case "${EXPERIMENT:-}" in
    01deg_jra55v140_iaf_cycle4)                                         _wet_default=351532308 ;;
    01deg_jra55v13_ryf9091_qian_wthp|01deg_jra55v13_ryf9091_qian_wthmp) _wet_default=351923295 ;;
    *)                                                                  _wet_default="" ;;
esac
WET_CELLS_EXPECTED=${WET_CELLS_EXPECTED-$_wet_default}
unset _wet_default

# --- NK preconditioner coarsening (large matrix → 4x4 to fit Pardiso budget) ---
LUMP_AND_SPRAY=${LUMP_AND_SPRAY:-4x4}

# --- Diffusivities (m²/s) — scaled from OM2-1 for 0.1° resolution ---
# κH ÷10 (dx ÷10 ⇒ √area ÷10):                        300 → 30
# κV ÷√15 (√(level-ratio 1.5 × dx-ratio 10)=√15≈3.87),
#   rounded to clean values (≈÷4): 0.1 → 0.025, 3e-5 → 7.5e-6.
KAPPA_H=${KAPPA_H:-30}
KAPPA_V_ML=${KAPPA_V_ML:-25e-3}
KAPPA_V_BG=${KAPPA_V_BG:-75e-7}

# --- CPU queue (megamem for 0.1° — partition + TMbuild need >1 TB) ---
CPU_QUEUE=${CPU_QUEUE:-megamem}

# --- Preprocessing ---
WALLTIME_PREP=12:00:00
PREP_NCPUS=32
PREP_MEM=2048GB
PREP_QUEUE=megamem
WALLTIME_GRID=02:00:00
WALLTIME_VEL=06:00:00
VEL_NCPUS=16
VEL_MEM=512GB
VEL_QUEUE=hugemem
# clo: same envelope as vel for now (OM2-01 default 47GB express OOMed)
WALLTIME_CLO=06:00:00
CLO_NCPUS=16
CLO_MEM=512GB
CLO_QUEUE=hugemem
PARTITION_WALLTIME=02:00:00
# Partition build holds the FULL global velocity FieldTimeSeries (12 monthly
# snapshots × u/v/w) on EVERY rank — each rank reads the global field then slices
# its own piece — so memory ≈ RANKS × (12 × global-field-with-halos) + GC overhead,
# NOT one ~6GB field. Peak ~370GB/rank observed for 1x4 at Hz=2 (1.47TB total) and
# ~256GB/rank for 1x8 (2.05TB). Hz=4 adds ~5% (larger z-halo). 400GB/rank covers
# Hz=4 1x4 (1.6TB) with headroom; megamem queue (3TB max) needed for 1x8 (~2.9TB).
PARTITION_QUEUE=megamem
PARTITION_MEM_PER_RANK=400

# --- Standard runs ---
WALLTIME_RUN_1YEAR=${WALLTIME_RUN_1YEAR:-04:00:00}
WALLTIME_RUN_10YEARS=24:00:00
WALLTIME_RUN_100YEARS=48:00:00
WALLTIME_RUN_LONG=48:00:00

# --- Newton-Krylov solver ---
# 48h: OM2-01 NK is the largest solve (351M unknowns, 1x4 H200) and untested at
# this resolution; request the max to avoid a walltime kill on first run.
WALLTIME_NK=48:00:00

# --- Transport matrix ---
# OM2-01 TMbuild dominates by sparsity detection (3h 12m at 351M wet cells;
# job 169134142). Extrapolated total ≈5.5 h; budget 10 h for margin.
WALLTIME_TM_BUILD=10:00:00
# Overridable: the monthly TMavg build (create_monthly_matrices.jl) does 12
# Jacobians serially at OM2-01 (~11 h), so allow a larger budget via env.
WALLTIME_TM_SNAPSHOT=${WALLTIME_TM_SNAPSHOT:-08:00:00}
WALLTIME_TM_SOLVE=04:00:00
# TMbuild at OM2-01 ran OOM at the default 192 GB (job 169132266 used 186 GB
# before SIGKILL). Push to hugemem max usable: 48 CPU / 1470 GB (PBS rejects
# 1536 GB as exceeding hugemem per-node mem). Refine downward only after we
# see a successful run; safety > efficiency here.
TMBUILD_QUEUE=hugemem
TMBUILD_NCPUS=48
TMBUILD_MEM=1470GB

# --- Plotting ---
WALLTIME_PLOT=00:30:00
# Overridable: plotNK at OM2-01 renders full-res figures from the 25-snapshot FTS.
WALLTIME_PLOT_NK=${WALLTIME_PLOT_NK:-02:00:00}
