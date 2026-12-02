# Adaptive vertically implicit advection (`VERT_IMPLICIT_ADV`) × timestep multiplier

Branch `vertically_implicit_advection_test` (off `main`). Oceananigans fork
`briochemc/Oceananigans.jl` rev `bp/offline_ACCESS-OM2_v4` = **0.117.0**
(main is on 0.107.7). Companion docs:
[timestep_multiplier.md](timestep_multiplier.md) (explicit `M` walls),
[timestep_multiplier_NK.md](timestep_multiplier_NK.md) (NK at larger `M`),
[VIA_coverage.md](VIA_coverage.md) (where the split activates).

## Verdict (2026-11-19)

**VIA does not help on OM2-1 or OM2-025. It does help on OM2-01 with
upwind3**, the production NK scheme, in standalone 1-year runs:

| Grid | Does VIA allow a larger stable Δt? | Net speedup |
|---|---|---|
| OM2-1 (centered2) | one rung only (AB2 M=4 → 6) | **none** — a VIA step costs 1.5× |
| OM2-025 (centered2, upwind3) | one rung only with centered2 (AB2 M≤3 → 4), none with upwind3 | **none** — still slower than explicit SRK3 M=9 |
| OM2-01 (centered2) | not tested; inert at M=2 with the default cap | — |
| **OM2-01 (upwind3, AB2)** | **yes: M=1 → M=3** (explicit fails at M=2 and M=3; VIA fails at M=6 and M=9) | **≈ 2× per simulated year** (estimate, see below) |

M=3 is the VIA wall there (M=4 is not a valid multiplier). Not yet shown:
that the gain carries over to the NK solve.

## Goal and idea

Increase the tracer time step (`Δt = M·Δt_base`, `TIMESTEP_MULT`) past the
explicit stability walls by treating vertical advection implicitly.
Oceananigans 0.117 adds `AdaptiveVerticallyImplicitDiscretization(; cfl)`
(Shchepetkin 2015 / CROCO): where the vertical Courant number
`α = |w| Δt/Δz` exceeds `cfl`, only the capped part is advected explicitly
and the rest goes first-order upwind into the implicit tridiagonal solve
already used for κV. Horizontal advection stays explicit, so VIA can only
remove walls caused by vertical hot spots.

## What exists on this branch

| Piece | Where |
|---|---|
| `VERT_IMPLICIT_ADV=yes\|no` (default no), `VIA_CFL` (0.5); `MODEL_CONFIG` tag `_VIA` (`_VIAcfl<v>`); `TM_MODEL_CONFIG` auto-derived without the tag | [scripts/env_defaults.sh](../scripts/env_defaults.sh), [scripts/driver.sh](../scripts/driver.sh) |
| `vertical_time_discretization_from_env()`, `advection_from_scheme(s; time_discretization)` | [src/shared_utils/config.jl](../src/shared_utils/config.jl), used in [src/setup_model.jl](../src/setup_model.jl) |
| Matrix builds **refuse** the flag (traced Jacobian of the explicit tendency would omit `wⁱ`); NK reuses the explicit TM as preconditioner | [src/matrix_setup.jl](../src/matrix_setup.jl), [src/create_snapshot_matrices.jl](../src/create_snapshot_matrices.jl) |
| `JOB_CHAIN=probeVIA` — offline coverage of `α > cfl` per `M`/month (CPU) | [src/probe_VIA_coverage.jl](../src/probe_VIA_coverage.jl), doc [VIA_coverage.md](VIA_coverage.md) |
| `WET_CELLS_EXPECTED` per model **and experiment** (OM2-1 cycle6 2707869; OM2-025 cycle6 36952668; OM2-01 cycle4 351532308, Qian wthp/wthmp 351923295 — a different bathymetry) → `compute_wet_mask` errors on mismatch; unknown experiment → skipped | [model_configs/](../model_configs/), [src/shared_utils/grid.jl](../src/shared_utils/grid.jl) |
| `JOB_CHAIN=tmsym bash scripts/test_driver.sh` — M symmetry, lump/spray, fold halo probe, wet mask vs parent `kmt` | [test/test_TM_symmetry.jl](../test/test_TM_symmetry.jl) |
| `JOB_CHAIN=gridmetrics bash scripts/test_driver.sh` — distributed vs serial grid, bit-exact | [test/test_grid_metrics_distributed.jl](../test/test_grid_metrics_distributed.jl) |

### 0.107 → 0.117 fixes already made (expect more on untested paths: plotting, TRAF, GM-Redi, OM2-01)

| Change | Commit |
|---|---|
| `JLD2Writer(overwrite_existing)` → `overwrite_files` | `129b744` |
| `_update_zstar_scaling!` kernel → `update_zstar_scaling!(grid, η)` | `47618b8` |
| Active cells map: `get_active_cells_map(grid, Val(:xyz))` (`Val(:interior)` → `nothing` silently); map is passed to `launch!` as the workspec, no keyword | `a84db2b` |
| **Tripolar fold**: `Tripolar(…, FaceFolded)` — the mapping's fold-type parameter now sets the Zipper pivot; the old 3-arg / `RightFaceFolded` forms give a U-pivot (centre) fold | `972891c` |
| Distributed loader: `Distributed` method must take the same `fold_topology` kwarg (kw calls dispatch only among kw-accepting methods); `MutableVerticalDiscretization` built from `fieldnames` (11 → 17 fields); `FullyConnected` → `Connected` | `6f04de6`, `f179c5b` |

> [!WARNING]
> **The fold regression silently changed the ocean.** With the wrong pivot,
> tracer halos at j = Ny+1 were filled from row Ny−1 (structurally
> asymmetric Jacobian → NK `lump_and_spray` error) **and the eastern half of
> the fold row's bathymetry was overwritten by its mirror** (164 spurious wet
> + 50 spurious dry cells). Every run before `972891c` on this branch was
> invalid. Post-fix: wet mask identical to 0.107 and to the parent `kmt` in
> all 108,000 OM2-1 columns; TMs structurally identical to the 0.107 build.
> The `WET_CELLS_EXPECTED` guard exists so this can never pass unnoticed
> again. OM2-01 values come from the serial 0.107 TM builds (the per-rank
> 1x4 counts in run logs sum to them exactly); the cycle4 value was
> re-confirmed on 0.117 by the serial `probeVIA` job 184266183 (guard active,
> 351532308 wet cells). The Qian value is not yet exercised on 0.117.

> [!WARNING]
> **Runs before `515dd01` exit 0 even when unstable** (we saw 1e28–1e80 yr
> with exit 0), so read the `max(age)` column for those. Since `515dd01`,
> `error_on_unphysical_age` (`src/shared_utils/simulation.jl`) fails any
> 1-year run with a non-finite or > 10,000 yr wet-cell age (`MPI.Abort` on
> distributed runs).

## Usage

```bash
# standalone pair
PARENT_MODEL=ACCESS-OM2-1 TIMESTEP_MULT=6 VERT_IMPLICIT_ADV=no  JOB_CHAIN=run1yr bash scripts/driver.sh
PARENT_MODEL=ACCESS-OM2-1 TIMESTEP_MULT=6 VERT_IMPLICIT_ADV=yes JOB_CHAIN=run1yr bash scripts/driver.sh
# NK: explicit TM first (or on disk), then NK with the flag
PARENT_MODEL=ACCESS-OM2-1 TIMESTEP_MULT=6 VERT_IMPLICIT_ADV=no  JOB_CHAIN=TMbuild bash scripts/driver.sh
PARENT_MODEL=ACCESS-OM2-1 TIMESTEP_MULT=6 VERT_IMPLICIT_ADV=yes [TMBUILD_JOB=<id>] JOB_CHAIN=NK bash scripts/driver.sh
```

Outputs: `…/{standardrun,periodic}/<MC>_VIA_DTx<M>/`. The Julia log header
prints `VERT_IMPLICIT_ADV = yes` and `AdaptiveVerticallyImplicitDiscretization(cfl=0.5)`.

## Results (all on the corrected fold)

All runs: 1968-1977, wparent, monthly κV. ✓ = stable 1-year run, ✗ = blew up.

### OM2-01 — upwind3, AB2, cgridtransports, 1x4_LBS H200 (the case that pays)

| `M` (Δt) | explicit | VIA | sim wall expl / VIA | Jobs |
|---|---|---|---|---|
| 2 (13 min) | ✗ 2e39 yr on rank 1 | ✓ max 1.6 yr, `VIA_CFL=0.25` (0.5 is inert at M=2) | 29.3 / 41.8 min | 184515927 / 929 |
| 3 (20 min) | ✗ NaN at t ≈ 0.8 yr | ✓ max 1.6 yr, `VIA_CFL=0.5` | — / 29.7 min | 184515930 / 931 |
| 6 (40 min) | not run (fails at M=2, 3) | ✗ NaN at t ≈ 0.18 yr, first on rank 3 | — | — / 184586686 |
| 6 (40 min) | not run | ✗ `VIA_CFL=0.25`: completes, 6e280 yr on rank 3 | — / 17.1 min | — / 184685081 |
| 9 (1 h) | not run | ✗ NaN at t ≈ 0.13 yr, first on rank 3 | — | — / 184587459 |

- Stable ranks agree between explicit and VIA to ~1e-8 yr, so VIA changes
  nothing where it is not needed.
- M=6 fails on rank 3 (northernmost band) at both caps; halving the cap
  only delays it, so that wall is probably not vertical.
- A VIA step costs ~1.5× an explicit step here. Explicit M=1 was not rerun;
  scaling the explicit M=2 step cost gives ≈ 58 min per simulated year, so
  **VIA M=3 (29.7 min) is ≈ 2× faster** and VIA M=2 at cap 0.25 ≈ 1.4×.
- `probeVIA` (184266183, [VIA_coverage.md](VIA_coverage.md)): largest
  vertical Courant number is 0.24 at M=1 (Barents shelf edge), so the
  default cap is inert at M=2 and first acts at M=3.
- The older centered2 AB2-M=2 blow-up (169631164) was on the mid-latitude
  ranks, not the rank holding that Barents cell; centered2 + VIA is untested.

### OM2-1 — centered2, AB2, serial V100 (no gain)

| Test | explicit | VIA | Jobs |
|---|---|---|---|
| run1yr M=4 | ✓ | ✓ identical | 183177465 / 466 |
| run1yr M=6 | ✗ | ✓ | 183177467 / 468 |
| run1yr M=12 | ✗ | ✗ identical onset | 184110554 / 555 |
| NK, M=4 vs VIA M=6 | 12:05, mean 789.9 yr | 12:20, mean 807.1 yr | 183182477 / 184110552 |
| NK, both M=4 | 449 s, mean 789.927 yr | 591 s, mean 789.927 yr | 183182477 / 184450955 |

VIA removes the M=6 wall (a vertical hot spot in the Somali upwelling) and
NK converges the same, but a VIA step costs 1.5×, so VIA M=6 only breaks
even with explicit M=4. M=12 is a horizontal wall.

### OM2-025 — totaltransport, 1x2_LBS H200 (no gain)

| Scheme | Integrator, `M` | explicit | VIA | Jobs |
|---|---|---|---|---|
| centered2 | AB2, 4 | ✗ | ✓ (+17 % wall) | 184250902 / 903, rerun 184278168 |
| centered2 | AB2, 6 | ✗ | ✗ | 184250905 / 908 |
| centered2 | SRK3, 18 | ✗ | ✗ | 184250922 / 923 |
| upwind3 | AB2, 6 | ✗ | ✗ | 184450956 / 958 |
| upwind3 | AB2, 12 | ✗ | ✗ | 184450960 / 961 |
| upwind3 | SRK3, 18 | ✗ | ✗ | 184450962 / 964 |

VIA lifts AB2 from M≤3 to M=4 with centered2 and nothing else; AB2-M=4+VIA
is still slower than the explicit SRK3-M=9 production setting. The upwind3
explicit wall below these rungs was not located.

### 0.107 → 0.117 on the converged OM2-1 age (AB2-M=4, centered2, no VIA)

Mean age 790.007 yr (0.107, job 171962525) vs 789.927 yr (0.117, job
183182477). Cell by cell, 0.36 % of cells differ by more than 5 yr (up to
44 yr, deep levels, almost all younger on 0.117). **Decision (user,
2026-11-18): treat this as an upstream Oceananigans bug fix and ignore it.**
The cause was not traced.

## Next steps (for whoever picks this up)

OM2-01 runs cost ~250 SU each on 4 H200s — get the user's go-ahead.

1. **NK at OM2-01 with VIA at AB2-M=3 — blocked by NCI's GPU-idle monitor.**
   Job 185566980 (`INITIAL_AGE=0`, preconditioner = the production upwind1
   `avg` matrix via explicit `TM_MODEL_CONFIG`) ran Φ! #1 in **26.7 min**
   (production M=1: 67 min, so 2.5×), then was killed 31 min into the
   CPU-only Pardiso factorisation: `nci-gpu-monitor: … GPUs have been left
   idle` (exit 271, 1 h 25 used). Nothing to do with VIA; production had the
   same idle phase in October and was not killed, so the monitor looks new.
   Needs either an answer from NCI on the idle limit, or the factorisation
   moved off the idle window (e.g. run it while Φ! #1 is on the GPUs).
   Then compare call count and converged age against
   [OM2-01_upwind3_NK_solve.md](OM2-01_upwind3_NK_solve.md).
2. **Explicit M=1 standalone run once**, to replace the estimated baseline
   behind the ≈ 2× figure.
3. **Housekeeping**: the Qian OM2-01 wet count (351923295) is still
   unexercised on 0.117; merge the 0.117 fixes to `main` only together with
   the Manifest bump.

## Log (condensed)

- 2026-11-03 — Manifest → v4 fork (lazy `oneTBB` artifact had to be fetched
  on the login node via `Pkg.Artifacts.ensure_artifact_installed`). Flag
  wired (`ad96bff`); OM2-1 standalone + NK first pass.
- 2026-11-04/05 — NK `lump_and_spray` failure → fold regression found and
  fixed (`972891c`); all OM2-1 results redone; `WET_CELLS_EXPECTED` guard;
  `probeVIA` added (side agent) and rerun on the corrected grid.
- 2026-11-16/17 — OM2-1 NK VIA M=6: converges, no wall gain; per-step cost
  1.5×. OM2-025: probe, TMbuild, distributed-loader fixes (`6f04de6`,
  `f179c5b`, gridmetrics PASS 184250558), standalone pairs queued.
- 2026-11-18/19 — Unphysical-age error (`515dd01`). 0.107 vs 0.117 ages
  compared and accepted. OM2-025 upwind3 pairs: no rung lifted. OM2-01
  upwind3 pairs: VIA stable at M=2 and M=3, explicit unstable.
- 2026-11-19/20 — OM2-01 upwind3 VIA at M=6 and M=9: both unstable, so
  M=3 is the VIA wall.
- 2026-11-20 — OM2-01 upwind3 VIA M=6 with `VIA_CFL=0.25`: still unstable.
- 2026-12-03 — OM2-01 NK with VIA M=3 (185566980): Φ! 26.7 min, then killed
  by `nci-gpu-monitor` during the Pardiso factorisation.
