# Timestep multiplier with adaptive vertically implicit advection (`VERT_IMPLICIT_ADV`)

Branch `vertically_implicit_advection_test`. Oceananigans fork
`briochemc/Oceananigans.jl` rev `bp/offline_ACCESS-OM2_v4` (0.117.0).
Companion docs: [timestep_multiplier.md](timestep_multiplier.md)
(explicit stability sweep) and
[timestep_multiplier_NK.md](timestep_multiplier_NK.md) (NK at larger `M`).

## What it is

Oceananigans 0.117 adds the Shchepetkin (2015) / CROCO adaptive split,
`AdaptiveVerticallyImplicitDiscretization(; cfl = 0.5)`. Per cell and per
step, with `α = |w| Δt / Δz`: where `α ≤ cfl` nothing changes; where
`α > cfl` only the CFL-capped `wᵉ = w·cfl/α` is advected explicitly and
the remainder `wⁱ = w − wᵉ` goes first-order upwind into the vertically
implicit tridiagonal solve we already run for κV. Horizontal advection
stays explicit. The hypothesis: the explicit `M` walls in the companion
docs are vertical-CFL hot spots, so this should lift them at ~AB2 cost.

Implementation facts that matter: the scheme's Δt is refreshed every
`update_state!` from `clock.last_Δt` (first step is fully implicit,
`last_Δt = Inf`); the implicit coefficients are linear in the tracer, so
the exact JVP in NK stays exact.

## What was added

| Where | What |
|---|---|
| [scripts/env_defaults.sh](../scripts/env_defaults.sh) | `VERT_IMPLICIT_ADV=yes\|no` (default no), `VIA_CFL` (default 0.5). Tags `MODEL_CONFIG` with `_VIA` (`_VIAcfl<v>` for non-default cfl, `.`→`p`) after the κV tags, before `_TB`/`_LB`/`_DTx`. Derives `TM_MODEL_CONFIG` without the tag. |
| [scripts/driver.sh](../scripts/driver.sh) | Passes both vars to every job. |
| [src/shared_utils/config.jl](../src/shared_utils/config.jl) | `vertical_time_discretization_from_env()`; `advection_from_scheme(s; time_discretization)`. |
| [src/setup_model.jl](../src/setup_model.jl) | Uses it for the tracer advection; logs `Tracer advection time discretization: …`. |
| [src/matrix_setup.jl](../src/matrix_setup.jl), [src/create_snapshot_matrices.jl](../src/create_snapshot_matrices.jl) | Error on `VERT_IMPLICIT_ADV=yes` (see warning). |

Oceananigans 0.107 → 0.117 fallout fixed on this branch so far:
`JLD2Writer(overwrite_existing=…)` → `overwrite_files` (`129b744`);
`_update_zstar_scaling!` kernel → `update_zstar_scaling!(grid, η)`
(`47618b8`); active cells map is `get_active_cells_map(grid, Val(:xyz))`
(`Val(:interior)` now silently returns `nothing`) and is passed to
`launch!` as the workspec, no `active_cells_map` keyword (`a84db2b`).
Expect more on paths not yet exercised (NK, plotting). Also: `size(grid)`
on the tripolar grid is now `(360, 300, 50)` — the "Ny = 301 includes the
fold" note in the project memory no longer holds on 0.117.

Coverage diagnostic: `JOB_CHAIN=probeVIA` (CPU, ~2 min at OM2-1) reports
the fraction of wet faces / columns with `α > cfl` per `M` and per month,
with maps — see [VIA_coverage.md](VIA_coverage.md). OM2-1 numbers: nothing
is implicit up to M=3; M=4 touches 0.0001 % of wet faces, M=6 0.0008 %,
M=12 0.009 % (0.26 % of columns in any month). `α_max` at M=6 is 0.97,
right at the explicit vertical limit — consistent with AB2-M=6 failing
explicitly. Hot spots: the thinnest surface face (k=50) at high latitudes
and the Somali upwelling column (331–332, 160–165, k≈42), i.e. the
blow-up column above.

> [!WARNING]
> **Oceananigans 0.117 fold regression (fixed in `972891c`).** 0.117 takes the
> north Zipper pivot from the `Tripolar` mapping's fold type parameter. The
> loader passed `RightFaceFolded` / nothing, which 0.117 reads as
> `CenterFolded` → U-pivot zipper on our face-folded grid. Effects: tracer
> halos at j = Ny+1 filled from row Ny−1 (asymmetric Jacobian, NK's
> `lump_and_spray` refuses it) **and the eastern half of the fold row's
> bathymetry overwritten by its mirror** (164 spurious wet + 50 spurious dry
> cells, 2707983 ≠ 2707869). Every run before `972891c` on this branch is
> invalid. Diagnosed with `JOB_CHAIN=tmsym bash scripts/test_driver.sh`
> (test/test_TM_symmetry.jl: asymmetric-entry map, halo-fill probe,
> CenterFolded-vs-FaceFolded mask diff, parent-`kmt` comparison). Guard:
> `WET_CELLS_EXPECTED` in model_configs makes `compute_wet_mask` error on
> any wet-count mismatch. Post-fix verification (tmsym 183177464): M
> structurally symmetric, lump/spray + Mc pass, and **every one of the
> 108,000 columns has the same wet-cell count as the parent `kmt`**
> (Σkmt = 2707869 = Nidx; the wrong-fold grid differed in 76 columns).

> [!WARNING]
> **Never build a transport matrix with `VERT_IMPLICIT_ADV=yes`.** The TM is
> the traced Jacobian of the *explicit* tendency, which with the split only
> carries `wᵉ`; the implicit `wⁱ` part would be missing. The matrix scripts
> error on the flag. Build the TM with `no`, run NK with `yes`:
> `TM_MODEL_CONFIG` is auto-derived to the `_VIA`-less TM.

> [!WARNING]
> **`validate_age_field` does not fail on absurd ages.** It warns on
> `max(age) > 1.1× elapsed` and only errors on NaN/Inf, so an unstable run
> can exit 0 (seen here with `max(age) ≈ 1e28–1e80 yr`). Never read exit 0
> as "stable" without the max-age column. Project policy is to error above
> 10,000 yr — fix pending in `src/shared_utils/simulation.jl`.

## Usage

```bash
# standalone, with / without the split
PARENT_MODEL=ACCESS-OM2-1 TIMESTEP_MULT=6 VERT_IMPLICIT_ADV=yes JOB_CHAIN=run1yr bash scripts/driver.sh

# NK: explicit TM first, then NK with the flag
PARENT_MODEL=ACCESS-OM2-1 TIMESTEP_MULT=6 VERT_IMPLICIT_ADV=no  JOB_CHAIN=TMbuild bash scripts/driver.sh
PARENT_MODEL=ACCESS-OM2-1 TIMESTEP_MULT=6 VERT_IMPLICIT_ADV=yes TMBUILD_JOB=<id> JOB_CHAIN=NK bash scripts/driver.sh
```

Outputs land in `…/{standardrun,periodic}/<MC>_VIA_DTx<M>/`. Check the
Julia log for `VERT_IMPLICIT_ADV = yes` and
`AdaptiveVerticallyImplicitDiscretization(cfl=0.5)` in the run header.

## Results — OM2-1, AB2, centered2, totaltransport/wparent/mkappaV (1968-1977)

### Standalone 1-year (`run1yr`)

**Pre-fix runs (wrong fold, kept for reference only):**

| `M` | Δt | explicit | VIA | Job IDs (explicit / VIA) |
|---|---|---|---|---|
| 4  | 6 h  | ✓ | ✓ (identical to ~1e-8 yr) | 182993498 / 182993507 |
| 6  | 9 h  | ✗ blows up from t ≈ 0.5 yr at (331, 160, 40) | ✓ (max 1.70 yr, same as M=4) | 182996809 / 182996810 |
| 12 | 18 h | ✗ | ✗ identical blow-up from t ≈ 0.17 yr at (237, 140, 37) | 183007641 / 183007645 |

The hot spots are far from the fold, so the conclusions are expected to
survive, but they must be confirmed. **Post-fix reruns** (commit `85f421d`):

| `M` | Δt | explicit | VIA | Job IDs (explicit / VIA) |
|---|---|---|---|---|
| 4  | 6 h  | ✓ (max 1.606, mean 0.7097 yr) | ✓ identical to ~1e-8 yr; the explicit 2.4-yr transient at (331, 160, 40) is again absent | 183177465 / 183177466 |
| 6  | 9 h  | ✗ blows up from t ≈ 0.5 yr at (331, 160, 40), max 1e29 yr | ✓ (max 1.54, mean 0.730 yr) | 183177467 / 183177468 |
| 12 | 18 h | ✗ (1e80 yr) | ✗ identical onset at (237, 140, 37) | 184110554 / 184110555 |

Post-fix all three verdicts are unchanged (same cells, same timing).

- **Works**: VIA lifts AB2 from M=4 to **M=6** (1.5× over today's
  production Δt). The explicit M=6 failure is a vertical hot spot in the
  tropical Pacific thermocline — the same column where M=4 shows a
  transient overshoot and where the explicit NK-M=6 forward map crashed —
  and VIA removes it. Cost: +6 % sim wall (mostly I/O anyway).
- **Doesn't**: M=12 is an AB2/horizontal wall (both runs track each other
  digit-for-digit through the onset, i.e. the vertical cap never
  activates there). VIA can't help by construction; SRK3-M=12 already
  works explicitly, so OM2-1 has no further VIA headroom. The real test is
  OM2-025 / OM2-01, whose documented walls are vertical hot spots.

### NK pipeline (`INITIAL_AGE=0`, `TM_SOURCE=const`, Pardiso, `2x2`)

| Chain | `M` | TMbuild | NK | Status | NK wall | Φ! calls | mean age (yr) |
|---|---|---|---|---|---|---|---|
| baseline explicit | 4 | 183153575 ✓ | 183182477 | ✓ Success, 5 Newton it. | 12:05 | 67 | 789.93 |
| VIA | 6 | 183153576 ✓ (explicit) | 184110552 | ✓ Success, 5 Newton it. | 12:20 | 68 | 807.08 |

**No NK wall gain on OM2-1.** Convergence is identical (5 Newton
iterations, 67 vs 68 Φ! calls) but the per-Φ wall is 5–6 s in *both* runs
although M=6 takes 974 steps vs 1461: on OM2-1 (5.4 M cells, V100) the
forward map is dominated by fixed per-call overhead (init, callbacks,
launch latency), not by stepping, and ~half the 12 min is startup +
Pardiso factorisation. The Δt lever can only pay where stepping dominates
— OM2-025 / OM2-01. The mean periodic age moves 790 → 807 yr (2.2 %),
the expected surface-relaxation (3Δt) shift, same order as M=1→4 in
[timestep_multiplier_NK.md](timestep_multiplier_NK.md).

**Per-step cost of the split (`run1yrfast`, no I/O, V100, warm run):**

| Config | Steps | Sim wall | ms/step | Job |
|---|---|---|---|---|
| explicit M=4 | 1461 | 4.06 s | 2.8 | 184121042 |
| VIA M=4      | 1461 | 6.22 s | 4.3 (**1.53×**) | 184121045 |
| VIA M=6      | 974  | 3.96 s | 4.1 | 184121046 |

So on OM2-1 a VIA step costs ~1.5× an explicit step and VIA-M=6 merely
breaks even with explicit-M=4 — zero net gain, consistent with the NK
result. The 1.5× is surprisingly large for a scheme that only adds a
per-face scale and three tridiagonal coefficients; whether it shrinks on
the compute-bound OM2-025/OM2-01 grids (or hides a launch-count issue in
the fork's AVID path) is the next thing to measure there.

The post-fix TMs are structurally identical to the last 0.107 build
(2707869 rows, nnz 18,543,441, 15 colours). Earlier attempts: 183016505-508
and 183048627-632 died in TMbuild on 0.117 API changes; 183049235-239
built on the wrong fold and NK failed in `lump_and_spray` on the resulting
asymmetry.

Ideal NK speedup = 6/4 = 1.5× if the Φ! count is unchanged. No explicit
M=6 NK control (its forward map already fails standalone).

## Results — OM2-025 (1968-1977, totaltransport/wparent/mkappaV, 1x2_LBS)

`probeVIA` (184111348; table in [VIA_coverage.md](VIA_coverage.md)) confirms
the documented wall cell **(1288, 1047, 34)** — 68°E, 77°N, 178 m, w ≈
−3.3 mm/s — is the vertical hot spot: α(M=1) = 0.205, so the cap activates
from M=3 and α reaches 2.5 at SRK3's explicit limit M=12 and 3.7 at the
failing M=18. OM2-025 is therefore the real test of the premise.

| Integrator | `M` | Δt | explicit | VIA | Job IDs (explicit / VIA) |
|---|---|---|---|---|---|
| AB2  | 4  | 2 h   | queued | queued | 184250902 / 184250903 |
| AB2  | 6  | 3 h   | queued | queued | 184250905 / 184250908 |
| SRK3 | 18 | 9 h   | queued | queued | 184250922 / 184250923 |

(Attempts 184121303-310 and 184249458-473 died on the two distributed-grid
issues below; the latter were deleted before running.)

TMbuild at the default M=2 (184121047, CPU, 17 min) **passed the
`WET_CELLS_EXPECTED=36952668` guard** on the serial OM2-025 grid (0.117),
nnz 255,133,958, 14 colours.

> [!WARNING]
> **Distributed grid dispatch bug (self-inflicted, fixed in `6f04de6`).**
> The first OM2-025 pairs died in `load_fts` with "partition halo-size
> mismatch": the partition files were fine (halos 7×7×4, rank-0 Ny = 453),
> but every rank had received the **global** grid. Cause: `2b062f7` gave
> the serial `build_underlying_grid` a `fold_topology` keyword and the
> loader passed it; a Julia call with keywords dispatches only among
> keyword-accepting methods, so the keyword-less `arch::Distributed` method
> was silently bypassed (gridmetrics 184224409: `local_Ny = 300` on both
> ranks, no distributed-builder log line). Both methods now take the
> keyword. Lesson: when adding a keyword to one method of a multi-method
> function, add it to all of them. The distributed builder then hit a real
> 0.117 change — `MutableVerticalDiscretization` grew from 11 to 17 fields
> (Δ⁻¹ and σ⁻¹ scalings) — now built from `fieldnames` (`f179c5b`).
> **Verified** by gridmetrics 184250558: both ranks get their local slabs
> with `TwoSided{Closed, Connected}` / `TwoSided{Connected, FaceFolded}` and
> all metrics match the serial grid bit-for-bit.

## To do

1. ~~Phase 3 NK on OM2-1~~ — done, no wall gain (see above);
   `run1yrNK-plotNK` on the VIA solution optional.
2. ~~Coverage diagnostic `probeVIA`~~ — done for OM2-1 (183182478) and
   OM2-025 (184111348; maps OOM'd at 48 GB after M=9 — rerun with more
   memory or `VIA_PLOTS=no` if the maps are wanted). OM2-01 pending.
3. OM2-025 standalone pairs above; then NK at the best VIA rung vs the
   SRK3-M=9 production baseline (6 h NK — this is where the speedup
   should finally show).
4. OM2-01 (`PARTITION=1x2`): AB2 M ∈ {2, 3, 6, 9, …}; goal is to lift the
   current M=1/2 cap, possibly enough for centered advection again.
5. Make `validate_age_field` error on unphysical ages (warning above).

## Log

- 2026-11-03 — Manifest → v4 fork. Precompile needed the lazy `oneTBB`
  artifact (MKL) fetched on the login node via `Pkg.Artifacts`
  (`ensure_artifact_installed`) — compute nodes have no internet.
- 2026-11-03 — Flag wired (`ad96bff`). Phase 1/2 standalone done (table
  above). Phase 3 attempts 1–2 failed in TMbuild on the zstar and
  active-cells-map API changes; resubmitted after `a84db2b`. `probeVIA`
  added and run (183049014).
- 2026-11-04/05 — NK failed in `lump_and_spray` (asymmetric M) → traced to
  the 0.117 fold-pivot regression (see warning). Fixed (`972891c`); wet
  mask back to 2707869 = 0.107; TMs rebuilt (183153575/6); Phase 1/2
  standalone reruns submitted (183177465-468); `WET_CELLS_EXPECTED` guard
  added. `probeVIA` (183049014) also ran on the wrong fold — rerun needed.
