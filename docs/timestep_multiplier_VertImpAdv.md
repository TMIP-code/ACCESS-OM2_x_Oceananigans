# Timestep multiplier with adaptive vertically implicit advection (`VERT_IMPLICIT_ADV`)

Branch: `vertically_implicit_advection_test`. Oceananigans dependency:
fork `briochemc/Oceananigans.jl` rev `bp/offline_ACCESS-OM2_v4` (0.117.0,
commit `039533c` on this branch updated the Manifest).

Companion docs: [timestep_multiplier.md](timestep_multiplier.md) (1-year
stability sweep, explicit schemes) and
[timestep_multiplier_NK.md](timestep_multiplier_NK.md) (NK pipeline at
larger `M`).

## Why

The explicit stability walls found in the companion docs are set by the
**vertical** Courant number at a handful of cells (the tripolar-fold /
equatorial-jet hot spots), not by the global horizontal CFL. Every
integrator on every resolution hits a wall one divisor step above its
best `M`:

| Model | Best stable (`run1yr`) | Best stable (NK) | Wall |
|---|---|---|---|
| OM2-1   | AB2-M=4 (6 h), SRK3-M=12 (18 h) | AB2-M=4 | AB2-M=6 crashes in Φ |
| OM2-025 | SRK3-M=12 (6 h) | SRK3-M=9 (4.5 h) | SRK3-M=18, fold cell (1288, 1047, ~35) |
| OM2-01  | AB2-M=2 (13.3 min) | untested | AB2-M=3 NaN at iter 1600 |

Oceananigans 0.117 (via the v4 fork) adds the Shchepetkin (2015) / CROCO
**adaptive vertically implicit** advection,
`AdaptiveVerticallyImplicitDiscretization(; cfl = 0.5)`. Per cell and per
step it splits `w = wᵉ + wⁱ` with `wᵉ = w / max(1, α / cfl)` where
`α = |w| Δt / Δz`:

- where `α ≤ cfl` the step is unchanged (fully explicit, same scheme);
- where `α > cfl` only the CFL-capped `wᵉ` goes through the explicit
  scheme and the remainder `wⁱ` is advected by first-order upwind
  **inside the tridiagonal solve we already run** for the implicit
  vertical diffusivity (`VerticallyImplicitTimeDiscretization` κV).

Horizontal advection stays fully explicit. The hope is that this removes
exactly the vertical-CFL hot spots that cap `M`, so a larger `M` becomes
stable at essentially the per-step cost of the explicit scheme (one extra
tridiagonal coefficient per cell; the solve itself is already there).

Implementation notes (from reading the fork's
`src/Advection/adaptive_implicit_vertical_advection.jl` and
`implicit_vertical_advection.jl`):

- The scheme carries a `Ref` Δt that `update_state!` refreshes every step
  from `clock.last_Δt` (`update_adaptive_timesteps!` in
  `update_hydrostatic_free_surface_model_state.jl`), so the explicit
  scaling and the implicit coefficients always see the current Δt. The
  clock starts with `last_Δt = Inf`, so the very first step is fully
  implicit vertically (safe), then settles.
- The implicit coefficients are linear in the tracer and depend only on
  `w`, Δt and Δz. The exact linear JVP used by NK (`JVP_METHOD=exact`,
  `source_rate` toggled to 0) therefore remains exact.
- `needs_implicit_solver(advection) = true` makes the model build the
  implicit solver even if `IMPLICIT_KAPPAV=no`.

## Wiring

| Where | What |
|---|---|
| [scripts/env_defaults.sh](../scripts/env_defaults.sh) | `VERT_IMPLICIT_ADV=${VERT_IMPLICIT_ADV:-no}` (yes/no), `VIA_CFL=${VIA_CFL:-0.5}`. Appends `_VIA` (or `_VIAcfl<v>` with `.`→`p` for non-default cfl) to `MODEL_CONFIG` right after the `_mkappaV`/`_noKV` tags, before `_TB`/`_LB`/`_DTx`. Also strips the tag into `TM_MODEL_CONFIG` so NK reuses the explicit TM as preconditioner. |
| [scripts/driver.sh](../scripts/driver.sh) | Passes `VERT_IMPLICIT_ADV` and `VIA_CFL` in `COMMON_VARS` to every PBS job; echoes them in the header. |
| [src/shared_utils/config.jl](../src/shared_utils/config.jl) | `vertical_time_discretization_from_env()` returns `ExplicitTimeDiscretization()` or `AdaptiveVerticallyImplicitDiscretization(; cfl)`; `advection_from_scheme(s; time_discretization)` forwards it to `Centered`/`UpwindBiased`/`WENO`. |
| [src/setup_model.jl](../src/setup_model.jl) | Builds the tracer advection with the env-selected discretization and logs it. |
| [src/matrix_setup.jl](../src/matrix_setup.jl), [src/create_snapshot_matrices.jl](../src/create_snapshot_matrices.jl) | **Error** on `VERT_IMPLICIT_ADV=yes`: the TM is the traced Jacobian of the explicit tendency, which with the split would omit `wⁱ`. Build the TM with `VERT_IMPLICIT_ADV=no` and run NK with `yes`; `TM_MODEL_CONFIG` is derived automatically. |

Output directory for a VIA run, e.g. OM2-1 defaults:

```
outputs/ACCESS-OM2-1/1deg_jra55_iaf_omip2_cycle6/1968-1977/standardrun/totaltransport_wparent_centered2_AB2_kH300_kVML1e-1_kVBG3e-5_mkappaV_VIA_DTx4/
```

(the explicit control is the same path without `_VIA`).

Verifying the flag reached the job: the Julia log prints
`- VERT_IMPLICIT_ADV = yes (VIA_CFL = 0.5)` and
`Tracer advection time discretization: AdaptiveVerticallyImplicitDiscretization(cfl=0.5)`
in the run-configuration block, and the `tracer_advection` `@show` names the
`TD` type parameter.

## Plan

All on OM2-1 for now (single GPU, cheap). OM2-01 is the ultimate target
(currently capped at `M=1` in production — see
[timestep_multiplier.md § OM2-01](timestep_multiplier.md#om2-01-δt_base--400-s)),
and a large enough `M` there might even allow centered advection again,
but that is for later.

1. **Smoke test at the production `M`** — `run1yr` with and without the
   flag at the OM2-1 defaults (`TIMESTEP_MULT=4`, AB2, centered2,
   totaltransport, wparent, mkappaV). Both must complete with sane
   `max(age)`; the VIA run should agree closely with the explicit one
   (where `α ≤ 0.5` everywhere the schemes are identical).
2. **Next divisor up** — `TIMESTEP_MULT=6` (Δt = 9 h) for both. Expect the
   explicit AB2 run to blow up (as in the NK doc) and the VIA run to
   survive. Then `M=12` (18 h) if 6 passes.
3. **NK pipeline** — TMbuild/TMsolve with `VERT_IMPLICIT_ADV=no` at the
   chosen `M`, then NK + run1yrNK with `yes`, compare Φ! count and NK wall
   against the explicit AB2-M=4 / SRK3-M=12 baselines in
   [timestep_multiplier_NK.md](timestep_multiplier_NK.md).
4. **OM2-01** — repeat step 2's ladder (M ∈ {2, 3, 6, 9, 18, …}) with
   `PARTITION=1x2`.

Submission pattern (driver, one invocation per flag value):

```bash
for VIA in no yes; do
  PARENT_MODEL=ACCESS-OM2-1 VERT_IMPLICIT_ADV=$VIA \
    JOB_CHAIN=run1yr bash scripts/driver.sh
done
# next rung: add TIMESTEP_MULT=6 (then 12)
```

## Results

### Phase 1 — OM2-1 `run1yr`, production `M=4` (Δt = 6 h), AB2, centered2

Pass = exit 0, finite `max(age)` of order a few years at t = 1 yr (see
`validate_age_field` line in the Julia log). Sim wall is the Julia-internal
`Simulation is stopping after running for …` value (includes ~69 s of
output I/O at this resolution, see the companion doc).

| `VERT_IMPLICIT_ADV` | Status | Sim wall (s) | Max age (yr) | Mean age (yr) | Job ID |
|---|---|---|---|---|---|
| no  | ✅ exit 0 | 64.9 | 1.691 | 0.710 | 182993498 (first try 182990497 ✗ API) |
| yes | ✅ exit 0 | 65.3 | 1.691 | 0.710 | 182993507 (first try 182990498 ✗ API) |

Max / mean here are `max_drift_years` / `mean_drift_years` from the
`1-year drift residual` block (= age at t = 1 yr since `INITIAL_AGE=0`);
the volume-weighted RMS is 0.98147 yr in both. The two runs agree to
~1e-8 yr at t = 1 yr — i.e. the final state is bitwise-close, because at
Δt = 6 h the split only ever activates at a handful of cells.

Where it *does* activate is telling. The progress log's `max(age)`
hot spot differs in exactly one snapshot:

| t (yr) | explicit max(age) @ (i,j,k) | VIA max(age) @ (i,j,k) |
|---|---|---|
| 0.500 | 1.2 @ (331, 163, 44) | 1.2 @ (331, 163, 44) |
| 0.583 | 1.1 @ (332, 168, 45) | 1.1 @ (332, 168, 45) |
| 0.667 | **2.4 @ (331, 160, 40)** | **1.2 @ (332, 170, 45)** |
| 0.750 | 1.3 @ (305, 299, 25) | 1.3 @ (305, 299, 25) |

The explicit run's transient 2.4-yr overshoot at (331, 160, 40) is the
same tropical-Pacific column where the explicit AB2-M=6 NK forward map
blew up (`(331, 160, 39)`, [timestep_multiplier_NK.md § Failure modes](timestep_multiplier_NK.md#failure-modes)).
With VIA that overshoot is gone (1.2 yr, elsewhere) — the vertical-CFL
cap is biting precisely at the cell that sets the explicit wall. The
overshoot is transient at M=4 (both runs end at the same (305, 299, 25)
raw max), which is consistent with M=4 being stable and M=6 not.

Reference (explicit, from timestep_multiplier.md, older MODEL_CONFIG
cgridtransports/wdiagnosed): AB2-M=4 → 78.1 s, max 1.855 yr, mean
0.977 yr (job 168060703). Not directly comparable (different velocity
source / w formulation), hence the fresh explicit control above.

### Phase 2 — OM2-1 `run1yr`, `M=6` (9 h) and `M=12` (18 h)

**The explicit `M=6` row is the control that must fail.** The ✗ for
AB2-M=6 in [timestep_multiplier.md](timestep_multiplier.md#om2-1-δt_base--5400-s)
was never a standalone `run1yr`: it is the NK inner forward map crashing
(Φ! call #16), under the older cgridtransports/wdiagnosed config. No
standalone OM2-1 log or output dir at `_DTx6`/`_DTx12` existed before
this phase. If the explicit M=6 run turns out stable at today's defaults,
M=6 is not a discriminating rung and the test moves to M=12 (where AB2
stalled in NK and SRK2 went to signed garbage standalone).

| `M` | Δt | `VERT_IMPLICIT_ADV` | Status | Sim wall (s) | Max age (yr) | Job ID |
|---|---|---|---|---|---|---|
| 6  | 9 h  | no  | ✗ **unstable** (exit 0!) | 65.4 | 7.1e+28 | 182996809 |
| 6  | 9 h  | yes | ✅ stable | 69.1 | 1.701 | 182996810 |
| 12 | 18 h | no  | ✗ unstable (exit 0!) | — | 8.7e+79 | 183007641 |
| 12 | 18 h | yes | ✗ unstable (exit 0!) | — | 3.3e+78 | 183007645 |

**M=12 verdict — a different wall, and VIA does not touch it.** Both
runs blow up *identically* from the same cell, starting one snapshot
earlier than the M=6 explicit failure and far from the M=6 hot spot:

| t (yr) | explicit max(age) @ (i,j,k) | VIA max(age) @ (i,j,k) |
|---|---|---|
| 0.083 | 0.12 @ (305, 299, 25) | 0.12 @ (305, 299, 25) |
| 0.167 | **13 @ (237, 140, 37)** | **13 @ (237, 140, 37)** |
| 0.250 | 4.0e+05 @ (237, 140, 37) | 4.0e+05 @ (237, 140, 37) |
| 0.333 | 8.7e+10 @ (237, 140, 37) | 8.7e+10 @ (237, 140, 37) |
| 0.500 | 3.4e+25 @ (237, 141, 38) | 3.3e+25 @ (237, 141, 38) |
| 1.000 | 8.7e+79 @ (233, 147, 42) | 3.3e+78 @ (233, 148, 42) |

The two trajectories agree to 2 digits through t = 0.5 yr, i.e. the
vertical-CFL cap is not active anywhere near (237, 140, 37) during the
onset — this instability is **horizontal / integrator-side** (AB2 +
centered-2 at Δt = 18 h, horizontal CFL ≈ 0.65 per
[timestep_multiplier.md](timestep_multiplier.md#om2-1-δt_base--5400-s)),
exactly the regime where SRK2 also failed and only SRK3 survived
explicitly. Vertically implicit advection cannot help there by
construction (horizontal advection stays fully explicit).

**OM2-1 standalone conclusion.** With `VERT_IMPLICIT_ADV=yes`, AB2 +
centered2 goes from M=4 (6 h) to **M=6 (9 h)** — 1.5× over today's
production `TIMESTEP_MULT=4`, 6× over Δt_base, at the per-step cost of
AB2. The next divisor (M=12, 18 h) is an AB2/horizontal wall, so the
remaining headroom on OM2-1 is integrator-side (SRK3-M=12 already works
explicitly, so VIA has nothing left to buy there). The real payoff is
expected at OM2-025 / OM2-01 where the documented walls (fold cell
(1288, 1047, ~35) at OM2-025; every rung at OM2-01) are vertical-CFL
hot spots — to be tested after the NK phase.

**M=6 verdict — the criterion is met.** Explicit AB2 at Δt = 9 h blows up
and VIA at the same Δt does not:

| t (yr) | explicit max(age) @ (i,j,k) | VIA max(age) @ (i,j,k) |
|---|---|---|
| 0.417 | 0.70 @ (330, 158, 44) | 0.70 @ (330, 158, 44) |
| 0.500 | 1.7 @ (331, 160, 40) | 1.1 @ (331, 163, 44) |
| 0.583 | **4.6e+12** @ (331, 160, 42) | 0.99 @ (305, 299, 25) |
| 0.667 | 2.3e+24 @ (332, 165, 39) | 3.6 @ (330, 153, 40) |
| 0.750 | 1.5e+32 @ (332, 164, 40) | 1.3 @ (305, 299, 25) |
| 1.000 | 7.1e+28 @ (332, 171, 41) | 1.7 @ (305, 299, 25) |

- The explicit blow-up starts between t = 0.50 and 0.58 yr in the
  (331, 160, 40) column — the same cell/season as the transient 2.4-yr
  overshoot seen at M=4 (Phase 1) and the NK-M=6 crash cell (331, 160, 39)
  in [timestep_multiplier_NK.md](timestep_multiplier_NK.md#failure-modes).
  Final state: `max = 7.1e28 yr`, `mean_wet = −5.5e23 yr`,
  37,346 negative cells. The velocity-side cause is a vertical-CFL hot
  spot in the tropical Pacific thermocline (k ≈ 40), not horizontal CFL.
- VIA at M=6 ends at `max = 1.7005 yr`, `mean_wet = 0.7301 yr`,
  RMS 0.98292 yr, 40 negative cells — vs 1.6911 / 0.7097 / 0.98147 at
  M=4. The 3.6-yr transient at (330, 153, 40) (t = 0.667 yr) is the
  capped column breathing but recovering; the raw max is back at the
  usual (305, 299, 25) by the next snapshot.
- Cost: VIA sim wall 69.1 s vs explicit 65.4 s (+6 %), with ~69 s of
  that being output I/O at this resolution — i.e. the extra tridiagonal
  coefficient is essentially free. (The M=4 pair was 64.9 / 65.3 s.)

> [!WARNING]
> **`validate_age_field` let the explicit M=6 run exit 0** with
> `max(age) = 7.1e28 yr`: it only *warns* ("Max age exceeds 1.1× elapsed
> time") and hard-fails on NaN/Inf. Same gap already noted for the
> OM2-025 AB2-M=4 and OM2-1 SRK2-M=12 runs in
> [timestep_multiplier.md](timestep_multiplier.md). Project policy is to
> error on > 10,000 yr / non-finite — to be fixed in
> `src/shared_utils/simulation.jl` (separate commit; don't read exit 0
> as "stable" in these tables without the max-age column).

### Phase 3 — NK pipeline (OM2-1, AB2, centered2)

Two chains, same defaults otherwise (`INITIAL_AGE=0`, `TM_SOURCE=const`,
`LINEAR_SOLVER=Pardiso`, `LUMP_AND_SPRAY=2x2`, `JVP_METHOD=exact`):

- **Baseline** — explicit AB2-M=4 (today's production Δt): `TMbuild-NK`
  in one driver call.
- **VIA** — AB2-M=6 with `VERT_IMPLICIT_ADV=yes` for NK. The TM must be
  built explicitly (guard in matrix_setup.jl), so: driver call 1
  `VERT_IMPLICIT_ADV=no TIMESTEP_MULT=6 JOB_CHAIN=TMbuild`; driver call 2
  `VERT_IMPLICIT_ADV=yes TIMESTEP_MULT=6 TMBUILD_JOB=<id> JOB_CHAIN=NK`
  (NK's preconditioner path resolves to the `_DTx6` TM without `_VIA`
  via the auto-derived `TM_MODEL_CONFIG`).

No explicit AB2-M=6 NK control is run: its forward map already fails
standalone (Phase 2), and it crashed in the earlier NK campaign.

| Chain | M | VIA | TMbuild | NK | Status | NK wall | Φ! calls | Final ‖G‖_∞ | mean age (yr) |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 4 | no  | 183048627 | 183048629 | queued | — | — | — | — |
| VIA      | 6 | yes | 183048630 (explicit) | 183048632 | queued | — | — | — | — |

First attempt (183016505/506 and 183016507/508) died in TMbuild on
another 0.117 API change (`_update_zstar_scaling!` kernel replaced by
`update_zstar_scaling!(grid, η)`), fixed in commit `47618b8`; the NK jobs
were cancelled by `afterok`.

Ideal NK speedup VIA/baseline = 6/4 = 1.5× if Φ! count is unchanged.

## Log

- 2026-11-03 — Manifest updated to the v4 fork (0.117.0). The CPU/GPU
  precompile jobs from `pkg_update_project.sh` (182983427 / 182984378)
  exited 0 but left 19 direct deps unprecompiled: `MKL_jll` needs the
  **lazy** `oneTBB` artifact, which `Pkg.update`/`Pkg.instantiate` skip by
  design and which compute nodes cannot fetch (no internet). Installed it
  on the login node with `Pkg.Artifacts.ensure_artifact_installed` and
  resubmitted the precompile pair (182986882 CPU → 182986883 GPU).
  `oneTBB_jll` was already in the main-branch Manifest, so this was latent,
  not new to v4. The resubmitted pair finished cleanly (24 deps built) before
  Phase 1 was submitted, so no `afterok` chaining was needed.
- 2026-11-03 — Phase 1 submitted (commit `ad96bff`): 182990497 (explicit)
  and 182990498 (`VERT_IMPLICIT_ADV=yes`), both `gpuvolta`, 30 min walltime.
  **Both failed (exit 1, ~4 min)** at `setup_age_simulation` →
  `JLD2Writer`: Oceananigans 0.117 renamed the keyword `overwrite_existing`
  to `overwrite_files`. Not VIA-related: the VIA log shows the model built
  with `AdaptiveVerticallyImplicitDiscretization(cfl=0.5)` on
  `Centered(order=2)` at Δt = 21600 s. Fixed at the 5 call sites
  (commit `129b744`) and resubmitted: 182993498 (explicit) / 182993507
  (VIA). Expect further 0.107→0.117 API fallout further down the scripts
  (NK, plotting) — fix as encountered.
- 2026-11-03 — Phase 1 resubmits both pass (182993498 / 182993507);
  Phase 2 M=6 submitted (182996809 / 182996810): explicit ✗ (1e28 yr),
  VIA ✓ (1.70 yr). M=12 submitted (183007641 explicit / 183007645 VIA).
- 2026-11-03 — M=12: both ✗ identically (AB2/horizontal wall). Phase 3
  submitted (183016505-508); TMbuild ✗ on `_update_zstar_scaling!`
  (0.117 API). Fixed (`47618b8`), resubmitted: baseline 183048627 →
  183048629, VIA 183048630 → 183048632.
