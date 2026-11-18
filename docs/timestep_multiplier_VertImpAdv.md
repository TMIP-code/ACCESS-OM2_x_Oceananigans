# Adaptive vertically implicit advection (`VERT_IMPLICIT_ADV`) × timestep multiplier

Branch `vertically_implicit_advection_test` (off `main`). Oceananigans fork
`briochemc/Oceananigans.jl` rev `bp/offline_ACCESS-OM2_v4` = **0.117.0**
(main is on 0.107.7). Companion docs:
[timestep_multiplier.md](timestep_multiplier.md) (explicit `M` walls),
[timestep_multiplier_NK.md](timestep_multiplier_NK.md) (NK at larger `M`),
[VIA_coverage.md](VIA_coverage.md) (where the split activates).

## Goal and idea

Main goal: increase the time-step size to speed up simulations, by treating more terms implicitly. In practice we raise `TIMESTEP_MULT` (`Δt = M·Δt_base`) past the explicit stability walls
found in the companion docs, ultimately at OM2-01 (capped at M=1–2 today).
This is doable because Oceananigans 0.117 adds `AdaptiveVerticallyImplicitDiscretization(; cfl)`
(Shchepetkin 2015 / CROCO): per cell and step, with `α = |w| Δt/Δz`, where
`α > cfl` only the capped `wᵉ = w·cfl/α` is advected explicitly and the rest
goes first-order upwind into the vertically implicit tridiagonal solve already
used for κV. Horizontal advection stays explicit. Hypothesis: the walls are
vertical-CFL hot spots, so this lifts them at ~AB2 per-step cost.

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

## Results (all post-fix, corrected fold)

### OM2-1 — AB2, centered2, totaltransport/wparent/mkappaV, 1968-1977, serial V100

| Test | explicit | VIA | Jobs (explicit / VIA) |
|---|---|---|---|
| run1yr M=4 (6 h)  | ✓ max 1.61, mean 0.710 yr | ✓ identical to ~1e-8 yr | 183177465 / 183177466 |
| run1yr M=6 (9 h)  | ✗ blows up from t≈0.5 yr at (331, 160, 40) | ✓ max 1.54, mean 0.730 yr | 183177467 / 183177468 |
| run1yr M=12 (18 h) | ✗ from t≈0.17 yr at (237, 140, 37) | ✗ identical onset | 184110554 / 184110555 |
| NK M=4 baseline / NK VIA M=6 | Success, 5 Newton it., 67 Φ!, **12:05**, mean 789.9 yr | Success, 5 Newton it., 68 Φ!, **12:20**, mean 807.1 yr | 183182477 / 184110552 |
| NK M=4, explicit / VIA | (same baseline) mean 789.9269 yr, 449 s | Success, 5 Newton it., 67 Φ!, mean 789.9267 yr, 591 s | 183182477 / 184450955 |
| run1yrfast (no I/O) | M=4: 4.06 s | M=4: **6.22 s** (1.53× per step); M=6: 3.96 s | 184121042 / 045 / 046 |

**Conclusions.** The premise holds: the explicit M=6 wall is a vertical hot
spot (Somali upwelling column, same column `probeVIA` flags) and VIA removes
it; NK converges identically at M=6. But there is **no wall-time gain on
OM2-1**: a VIA step costs 1.5× an explicit step, so VIA-M=6 only breaks even
with explicit-M=4, and the NK forward map there is dominated by fixed per-call
overhead anyway (5–6 s per Φ regardless of step count). M=12 is a horizontal /
AB2 wall that VIA cannot touch (both runs fail identically). Mean periodic
age shifts +2.2 % at M=6, the usual `3Δt` surface-relaxation effect.

### OM2-1 — is 0.107 → 0.117 harmless? (NK, AB2-M=4, centered2, no VIA)

Latest converged 0.107 solve of this config: job 171962525 (`OMEGA=all`); its
solution survives as `…_DTx4/NK_Q2x2/newton_iterate_05.jld2` (the 0.117 rerun
183182477 overwrote `age_Pardiso_Q2x2.jld2` and iterates 01–04 only). Inputs
are unchanged between the two.

| | 0.107 (171962525) | 0.117 (183182477) | 0.117 + VIA (184450955) |
|---|---|---|---|
| Newton it. / Φ! calls | 6 G! / 68 | 5 G! / 67 | 5 G! / 67 |
| volume-weighted mean age | 790.0067 yr | 789.9269 yr | 789.9267 yr |
| max age | 2370.8 yr | 2331.9 yr | — |

Cell-by-cell, 0.117 − 0.107 (unweighted, 2,707,869 wet cells): mean −0.06 yr,
rms 0.86 yr, median relative difference 1e-4, **but max 44 yr**: 9,721 cells
(0.36 %) differ by > 5 yr, 97 % of them younger on 0.117, concentrated at
deep levels k = 5–14 in ~3,100 columns (e.g. (236, 229, 9): 807 → 763 yr;
the max-age pocket (57–59, 210–211, 9): 2371 → 2332 yr). NK tolerance is
1e-3 yr, so this is a real, systematic difference in the forward model, not
solver noise. **Cause not identified.** VIA on top of 0.117 at M=4 changes
the mean by 2e-4 yr (it is essentially inert at M=4 on OM2-1).

Verdict: harmless for global metrics (mean age 0.01 %), not bit-harmless for
deep isolated basins (up to 5 %). To attribute it, compare a single tracer
tendency (or one `Φ!` from the same `x`) between `main`/0.107 and this
branch, restricted to those cells.

### OM2-025 — 1968-1977, totaltransport/wparent/mkappaV, 1x2_LBS H200

- `probeVIA` (184111348): the documented wall cell **(1288, 1047, 34)**
  (68°E 77°N, 178 m, w ≈ −3.3 mm/s) is the worst vertical Courant number of
  the grid: α(M=1) = 0.205 → active from M=3, α = 2.5 at SRK3's explicit
  limit M=12, 3.7 at the failing M=18. Only 0.06 % of faces are implicit
  even at M=36. So OM2-025 is where VIA should pay. (Maps for M ≥ 12 OOM'd at
  48 GB; table complete.)
- TMbuild at default M=2 (184121047): passed the wet guard, nnz 255 M, 17 min.
- Standalone pairs (1x2_LBS, per-rank `max_drift_years` at t = 1 yr; all exit 0):

| Integrator | `M` | Δt | explicit | VIA | sim wall expl / VIA | Jobs |
|---|---|---|---|---|---|---|
| AB2  | 4  | 2 h | ✗ 2e11 / 8e43 yr | **✓ max 2.3 / 3.2 yr, mean 0.63 / 0.67** | 2.51 / 2.94 min (+17 %; rerun 184278168, identical drift — the first VIA run's 7.5 min was a node outlier) | 184250902 / 903 |
| AB2  | 6  | 3 h | ✗ Inf | ✗ 6e23 / 5e18 yr | 2.42 / 2.63 min (+9 %) | 184250905 / 908 |
| SRK3 | 18 | 9 h | ✗ Inf | ✗ rank 0 max 2413 yr, rank 1 6e8 yr | 2.28 / 2.52 min (+10 %) | 184250922 / 923 |

**Conclusions.** VIA again removes exactly one rung of vertical wall — AB2
goes from M ≤ 3 to **M=4** (2 h) — and the next rungs (AB2-M=6, SRK3-M=18)
fail with VIA too, so they are horizontal/integrator walls (the doc's
"horizontal CFL ≈ 1.3 at M=18" was right even though the same shelf-edge
cell hosts the vertical maximum). Per-step VIA overhead at this size is only
~10 % (vs 1.5× on OM2-1), but AB2-M=4+VIA (4383 steps) still does not beat
the explicit SRK3-M=9 production setting (1948 steps × 3 stages) or
SRK3-M=12. **With centered2 there is no net speedup from VIA at OM2-025.**

**upwind3 pairs** (same setup, `ADVECTION_SCHEME=upwind3`; all six stopped by
the new unphysical-age check, exit 1):

| Integrator | `M` | explicit | VIA | Jobs |
|---|---|---|---|---|
| AB2  | 6  | ✗ NaN at iter 2700 (t ≈ 0.92 yr) | ✗ completes; rank 0 max 15 yr, rank 1 6e39 yr | 184450956 / 958 |
| AB2  | 12 | ✗ NaN at iter 800 | ✗ NaN at iter 900 | 184450960 / 961 |
| SRK3 | 18 | ✗ NaN at iter 900 (t ≈ 0.9 yr) | ✗ completes; rank 0 max 1.09 yr (stable), rank 1 2e8 yr | 184450962 / 964 |

VIA delays every blow-up and keeps rank 0 clean, but lifts no rung: upwind3
does not remove the horizontal wall at these `M` on OM2-025. The upwind3
explicit wall itself (AB2 M ≤ 4, SRK3 M = 9–12) was not located here.

### OM2-01 — probe only (1968-1977, cycle4, serial CPU)

`probeVIA` 184266183 (table in [VIA_coverage.md](VIA_coverage.md)):
α_max(M=1) = 0.24 at the same Barents shelf-edge downwelling (68°E 77°N,
27–46 m). **At the production-relevant M=2 (13 min) no face exceeds the
0.5 cap, so VIA is inert there**; the documented AB2-M=2 blow-up (monthly
κV, job 169631164) is not a vertical-CFL failure. M=3 (20 min, α = 0.72) is
the first rung where VIA acts; explicit AB2-M=3 failed and SRK3-M=3 passed.
The job also exercised the `WET_CELLS_EXPECTED=351532308` guard on the
0.117 serial grid: passed.

Where job 169631164 (centered2 AB2-M=2, 1x4_LBS) blew up: ranks 1 and 2
(j = 488–1779, 8e49 / 4e73 yr) — the mid-latitude bands. Rank 3
(j = 1780–2700), which holds the Barents worst-α face (j = 2614), stayed
clean (max 2.8 yr), as did rank 0. So that wall is not at the vertical hot
spot. Caveat: stability depends on the summed Courant number over all three
directions, so a cap below the local α (e.g. `VIA_CFL=0.25`) could still
help where vertical is a large share — untested.

### OM2-01 — upwind3 (the NK production scheme), AB2, 1x4_LBS

Production is `cgridtransports_wparent_upwind3_AB2`, M=1 (400 s), ~one
Newton iteration per 48 h job
([OM2-01_upwind3_NK_solve.md](OM2-01_upwind3_NK_solve.md)), so each rung of
`M` is worth a lot. No standalone upwind3 run at M > 1 existed. Submitted
(results to be filled in):

| `M` | explicit | VIA | Jobs |
|---|---|---|---|
| 2 (13 min) | pending | pending, `VIA_CFL=0.25` (0.5 is inert at M=2) | 184515927 / 929 |
| 3 (20 min) | pending | pending, `VIA_CFL=0.5` | 184515930 / 931 |

## Where this leaves the idea

On every grid VIA does exactly what it promises — it removes the one rung
of wall caused by a vertical hot spot (OM2-1 AB2 M=4→6, OM2-025 AB2
M≤3→4) — and converges identically in NK. It has not paid so far, because:
(1) the next rung up is always a horizontal / integrator wall (OM2-1 M=12,
OM2-025 AB2-M=6 and SRK3-M=18, **for upwind3 as well as centered2**);
(2) the per-step overhead is 1.5× on OM2-1 and 10–17 % on OM2-025;
(3) at OM2-01 the scheme is inert at M=2 with cfl = 0.5, and the centered2
M=2 blow-up is in the mid-latitude ranks, not at the vertical hot spot.
The remaining open question is the one that matters for production:
**OM2-01 upwind3**, where the explicit wall above M=1 has never been
measured (pairs submitted, see above).

## Next steps (for whoever picks this up)

1. **Read the OM2-01 upwind3 pairs** (table above). If explicit M=2 is
   already stable, production can go to M=2 without VIA; if only a VIA run
   is stable, run NK with the flag at that rung (TM built with the flag off).
2. **Attribute the 0.107 → 0.117 deep-pocket difference** (up to 44 yr in
   0.36 % of OM2-1 cells) before merging the Manifest bump to `main`.
3. **Locate the upwind3 explicit wall on OM2-025** (AB2 M ∈ {3, 4},
   SRK3 M ∈ {9, 12}) only if OM2-01 shows VIA helping.
4. **Housekeeping**: the Qian OM2-01 wet count (351923295) is still
   unexercised on 0.117; merge the 0.117 fixes to `main` only together with
   the Manifest bump. (Done in `515dd01`: unphysical-age error; diagnostic
   `@info` removed.)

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
- 2026-11-18 — AB2-M=4 VIA rerun: +17 %, outlier explained. 0.107 vs 0.117
  NK compared (mean 0.01 %, deep pockets up to 44 yr). `515dd01`
  unphysical-age error. OM2-025 upwind3 pairs: no rung lifted. OM2-01
  upwind3 AB2 pairs submitted.
