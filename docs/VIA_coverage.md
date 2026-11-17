# VIA coverage probe (`probeVIA`): how much of the grid goes implicit?

Offline, read-only diagnostic for the adaptive vertically implicit tracer
advection (`VERT_IMPLICIT_ADV=yes`, Oceananigans 0.117
`AdaptiveVerticallyImplicitDiscretization(; cfl)`; see
[timestep_multiplier_VertImpAdv.md](timestep_multiplier_VertImpAdv.md)). It
answers, for the prescribed monthly `w` of a parent model and every valid
`TIMESTEP_MULT` M, *which* and *how many* cell faces the scheme would switch
to its implicit first-order-upwind branch — without running the model.

Script: [src/probe_VIA_coverage.jl](../src/probe_VIA_coverage.jl) (CPU only).
PBS wrapper: [scripts/debugging/probe_VIA_coverage.sh](../scripts/debugging/probe_VIA_coverage.sh).
Driver step: `probeVIA` (no dependencies; sibling of `probeCFL`).

## What is measured

The split is purely kinematic. At every `(Center, Center, Face)` point — where
`w` lives — the scheme evaluates (`explicit_velocity_scaleᶜᶜᶠ` in the fork's
`src/Advection/adaptive_implicit_vertical_advection.jl`)

```
α(i,j,k) = |w(i,j,k)| · Δt · Δz⁻¹ᶜᶜᶠ(i,j,k)
```

and wherever `α > cfl` it caps the explicit vertical velocity to
`wᵉ = w · cfl/α` and advects the remainder `wⁱ = w − wᵉ` with first-order
upwind inside the implicit tridiagonal solve. The probe calls such a face
**implicit-active**. Since `Δt = M · Δt_base`, `α(M) = M · α(1)` exactly, so
one pass over the 12 snapshots gives the whole `TIMESTEP_MULT` ladder (the
valid divisors of `N_base = year / Δt_base`, capped at `Δt ≤ 18 h` as in
[timestep_multiplier.md § Valid multipliers](timestep_multiplier.md#valid-multipliers)).

Counting convention:

- **Faces, not cells.** The face is the thing that is split; each active face
  adds one implicit-upwind coupling between the two cells it separates.
  Faces `k = 1` (sea floor / bottom boundary) and `k = Nz+1` (surface) carry
  `w = 0` and are never active.
- **Wet faces only**: `!peripheral_node(i, j, k, grid, Center(), Center(),
  Face())` on the immersed-boundary grid, i.e. faces between two wet cells
  (checked against `compute_wet_mask`: a face is wet iff both adjacent cells
  are). OM2-1 has 2 638 170 wet faces vs 2 707 983 wet cells.
- **Wet columns**: columns with at least one wet cell (`compute_wet_mask`).
- `Δz` is the resting (η = 0, z★ scaling σ = 1) partial-cell thickness, as in
  the offline runs: plain `Δz⁻¹ᶜᶜᶠ` on the static grid.
- `Cyclical` linear-in-time interpolation makes intermediate `w` a convex
  combination of neighbouring snapshots, so the per-snapshot α bounds α over
  the year cell-wise.

Reported per M (stdout table, also `VIA_coverage_table.tsv`):

| column | meaning |
|---|---|
| `face% mean` / `max` | active wet faces / all wet faces, mean and max over the 12 snapshots |
| `col% mean` / `any` | wet columns with ≥ 1 active face: mean over snapshots / in at least one snapshot |
| `maxcnt` | largest per-column count of active faces in a single snapshot |
| `maxΣ` | largest per-column Σ over the 12 snapshots |
| `α_max` | largest `|w| Δt / Δz` over all wet faces and snapshots (= M × α_max(1)) |

plus the `(i,j,k)` / lon / lat / depth / `w` of the largest α and the smallest
M with any active face. A per-level TSV (`VIA_coverage_profile_k.tsv`) gives
the snapshot-mean active fraction of wet faces at each face level k, one
column per M.

## How to run

```bash
PARENT_MODEL=ACCESS-OM2-1 JOB_CHAIN=probeVIA bash scripts/driver.sh
PARENT_MODEL=ACCESS-OM2-025 TIME_WINDOW=1999-2008 JOB_CHAIN=probeVIA bash scripts/driver.sh
PARENT_MODEL=ACCESS-OM2-1 VIA_CFL=0.3 JOB_CHAIN=probeVIA bash scripts/driver.sh
```

Knobs (all via the usual env plumbing in `scripts/env_defaults.sh`):

| env var | default | effect |
|---|---|---|
| `VIA_CFL` | 0.5 | the `cfl` of the adaptive split; also tags the output dir (`cfl0p5`, `cfl0p3`, …) |
| `VIA_MAX_DT_HOURS` | 18 | cap of the practical ladder (`Δt ≤` this) |
| `VIA_PLOTS` | yes | `no` skips the PNG maps (fast table-only run) |
| `TIME_WINDOW`, `EXPERIMENT` | per model | which preprocessed `monthly/` directory to read |
| `VELOCITY_SOURCE`, `W_FORMULATION`, `PRESCRIBED_W_SOURCE` | per model | the w file is chosen exactly as `setup_model.jl` does: `w_from_{total,mass}_transport_monthly.jld2` for `wprescribed`+`parent`, the saved `w_diagnosed*_monthly.jld2` for `diagnosed` / `wdiagnosed` |
| `TIMESTEP_MULT` | per model | only marks the "current" row in the table; the whole ladder is always probed |
| `WALLTIME_PROBE` | 01:00:00 | PBS walltime |

Resources: express queue, 12 CPUs × 4 GB. OM2-1 runs in ~3 min (grid + 12
snapshots, one snapshot in memory at a time via the `OnDisk` backend, so it
scales to OM2-01). Can also be run on a login node for OM2-1:
`PARENT_MODEL=ACCESS-OM2-1 source scripts/env_defaults.sh && julia --project src/probe_VIA_coverage.jl`.

## Outputs

`outputs/{PM}/{EXP}/{TW}/probe_VIA/cfl{VIA_CFL}/` (log in
`logs/julia/{PM}/{EXP}/{TW}/probe/VIA_<jobid>.log`):

| file | content |
|---|---|
| `VIA_coverage_table.tsv` | the per-M table above |
| `VIA_coverage_profile_k.tsv` | per-level snapshot-mean active fraction, one column per M |
| `VIA_coverage.jld2` | `counts[i,j,t,m]` (Int32 active faces per column, snapshot, ladder entry), `sum_counts`, `max_counts`, `active_k[k,t,m]`, `α1max_col[i,j]` (per-column max α at M=1 — threshold map), ladder, times, wet masks, worst-face metadata |
| `VIA_sum_M{M}.png` | map of Σ over the 12 snapshots of per-column active faces |
| `VIA_max_M{M}.png` | map of the max over snapshots |
| `VIA_months_M{M}.png` | 3×4 panel, one map per snapshot |
| `VIA_profile_k.png` | the per-level profile, one line per M |

Maps are on the tripolar cell centres (`plotmap!` quads, 20°E-centred), land
in grey, zero-count ocean in white, counts in a discrete viridis ramp; every
active column is additionally ringed in red because at 1° they are a handful
of isolated cells that would otherwise vanish at figure resolution. Maps are
only written for M with at least one active face in some snapshot.

## Results — ACCESS-OM2-01, 1968-1977, cfl = 0.5

PBS job `184266183.gadi-pbs` (`01deg_jra55v140_iaf_cycle4`, corrected fold,
3600 × 2700 × 75, 345 457 069 wet faces, 6 075 239 wet columns; normal
queue, 48 CPU, 93 GB used, 10 min, `VIA_PLOTS=no`).

```
   M         Δt    face% mean     face% max     col% mean      col% any   maxcnt     maxΣ      α_max
   1      7 min             0             0             0             0        0        0     0.2399   ← current TIMESTEP_MULT
   2     13 min             0             0             0             0        0        0     0.4799
   3     20 min     6.827e-06     1.274e-05     6.858e-05     0.0003127       21       45     0.7198
   6     40 min     0.0001657     0.0002513      0.000978      0.003193       32      191       1.44
   9     1.00 h     0.0006019      0.000816      0.003624       0.01104       35      264      2.159
  18     2.00 h      0.004581      0.005961       0.02782       0.08079       38      358      4.319
  27     3.00 h       0.01286       0.01612       0.07669        0.2141       40      413      6.478
  54     6.00 h       0.05736       0.06755        0.3268         0.843       44      483      12.96
  81     9.00 h        0.1209        0.1387         0.676         1.678       54      549      19.44
 162    18.00 h        0.3748        0.4147         2.016         4.772       66      673      38.87
largest α: snapshot 10 at (i=3224,j=2614,k=63) zF=-27.5m lon=67.73 lat=77.07  w=-0.002267 m/s  α(M=1)=0.2399
smallest M with any active face: 3;  M at which the worst face becomes active: M > 2.08
```

**Nothing is implicit at M=2** (α_max = 0.48 < 0.5): with the default cfl
the scheme is inert exactly at the rung OM2-01 production would like to
reach, so the documented AB2-M=2 blow-up (monthly κV, job 169631164) cannot
be a vertical-CFL failure. The worst face is the same Barents shelf-edge
downwelling as OM2-025's wall cell (68°E, 77°N; here at 27–46 m, w ≈
2–3 mm/s), with the Weddell shelf (0°E, 70°S) and the equatorial Pacific
(242°W) next.

## Results — ACCESS-OM2-025, 1968-1977, cfl = 0.5

PBS job `184111348.gadi-pbs` (corrected fold, 1440 × 1080 × 50,
35 981 747 wet faces, 970 921 wet columns). The table completed; the job
was then SIGKILLed at the 48 GB cap while plotting the M ≥ 12 maps (maps
exist for M = 3, 4, 6, 9) — rerun with more memory or `VIA_PLOTS=no`.

```
   M         Δt    face% mean     face% max     col% mean      col% any   maxcnt     maxΣ      α_max
   1     30 min             0             0             0             0        0        0     0.2052
   2     1.00 h             0             0             0             0        0        0     0.4103   ← current TIMESTEP_MULT
   3     1.50 h     3.474e-06     1.945e-05     4.291e-05      0.000206        5       13     0.6155
   4     2.00 h       4.4e-05     7.782e-05      0.000412      0.001442       12       60     0.8207
   6     3.00 h     0.0002879     0.0003752      0.002292       0.00618       16      137      1.231
   9     4.50 h      0.001293      0.001542       0.01132       0.02884       17      190      1.847
  12     6.00 h      0.003209      0.003616       0.02797       0.07035       19      209      2.462
  18     9.00 h       0.01025       0.01087       0.08489        0.2089       25      226      3.693
  36    18.00 h       0.06046         0.064        0.4414         1.026       39      425      7.386
largest α: snapshot 12 at (i=1288,j=1047,k=34) zF=-177.7m lon=67.91 lat=77.22  w=-0.003379 m/s  α(M=1)=0.2052
smallest M with any active face: 3;  M at which the worst face becomes active: M > 2.44
```

The worst face is the documented OM2-025 wall cell (1288, 1047, ~35) in
[timestep_multiplier.md](timestep_multiplier.md) — a Barents/Kara shelf-edge
downwelling of 3 mm/s at 178 m — and it leads 8 of the 12 months; the others
are the equatorial Pacific (154, 485, 42–43) and the Somali upwelling
(1324, 535, 43), the same family as OM2-1's (331, 160, 42). Even at M=36
(18 h) only 0.06 % of wet faces / 1 % of columns are ever implicit.

## Results — ACCESS-OM2-1, 1968-1977, cfl = 0.5

`w_from_total_transport_monthly.jld2` (`VELOCITY_SOURCE=totaltransport`,
`W_FORMULATION=wprescribed`, `PRESCRIBED_W_SOURCE=parent`), 360 × 300 × 50,
2 638 060 wet faces, 69 809 wet columns. PBS job `183182478.gadi-pbs`
(commit `47cc6f9`, **corrected tripolar fold** — see the fold-regression
warning in [timestep_multiplier_VertImpAdv.md](timestep_multiplier_VertImpAdv.md)).
The first run, `183049014` (commit `a6384c8`), used the mis-folded grid
(2 638 170 faces / 69 813 columns); its table differed only in the 4th
significant digit at M = 12, so the conclusions below are unchanged.

```
   M         Δt    face% mean     face% max     col% mean      col% any   maxcnt     maxΣ      α_max
   1     1.50 h             0             0             0             0        0        0     0.1623
   2     3.00 h             0             0             0             0        0        0     0.3247
   3     4.50 h             0             0             0             0        0        0      0.487
   4     6.00 h     0.0001042     0.0004928      0.001432      0.008595        8       14     0.6494   ← current TIMESTEP_MULT
   6     9.00 h     0.0007834       0.00235      0.008237       0.03581       13       31      0.974
  12    18.00 h      0.008715       0.01342       0.08893        0.255        17      141      1.948
largest α: snapshot 4 at (i=284,j=275,k=50) zF=-2.3m lon=7.66 lat=78.11  w=-7.507e-05 m/s  α(M=1)=0.1623
smallest M with any active face: 4;  M at which the worst face becomes active: M > 3.08
```

Per snapshot, active faces for M = (1 2 3 4 6 12):

| snapshot | max α(M=1) | where | active faces |
|---|---|---|---|
| 1 | 0.116 | (251,248,50) 29.5°W 66.1°N, zF −2.3 m | 0 0 0 0 10 201 |
| 2 | 0.136 | (285,276,50) 9.4°E 78.5°N, zF −2.3 m | 0 0 0 3 27 267 |
| 3 | 0.159 | (285,276,50) | 0 0 0 5 27 281 |
| 4 | 0.162 | (284,275,50) 7.7°E 78.1°N | 0 0 0 4 19 191 |
| 5 | 0.115 | (251,248,50) | 0 0 0 0 5 142 |
| 6 | 0.111 | (93,19,50) 172.5°E 72.8°S | 0 0 0 0 13 221 |
| 7 | 0.153 | (331,160,42) 50.5°E 7.5°N, zF −41.7 m | 0 0 0 8 49 354 |
| 8 | 0.142 | (332,165,42) 51.5°E 9.2°N | 0 0 0 13 62 342 |
| 9 | 0.114 | (332,165,42) | 0 0 0 0 24 279 |
| 10 | 0.105 | (93,19,50) | 0 0 0 0 2 172 |
| 11 | 0.109 | (93,19,50) | 0 0 0 0 4 149 |
| 12 | 0.104 | (93,19,50) | 0 0 0 0 6 163 |

Reading:

- With `cfl = 0.5` nothing is implicit up to M = 3 (4.5 h): the largest
  vertical Courant number on the whole grid is 0.49. The split first bites at
  M = 4 (the production Δt = 6 h) on ~14 column-snapshots in the year, and
  even at M = 12 (18 h) it touches only 0.009 % of wet faces on average
  (0.013 % in the worst month) and 0.26 % of columns at some point in the
  year — a handful of hot spots, up to 17 faces deep in one column.
- The hot spots are (i) the near-surface face `k = 50` (zF = −2.3 m, the
  thinnest layer) in the Nordic/Barents seas, the Irminger basin and the Ross
  Sea shelf (winter convection / ice-edge columns), and (ii) the Somali
  upwelling at `(331-332, 160-165, k≈42)`, zF ≈ −42 m, in boreal summer
  (snapshots 7-9) — the same `(331,160,40)` column where the explicit AB2
  overshoot was found in the VIA 1-year tests. At M = 12 the Somali column
  also lights up down to ~1000 m (`VIA_profile_k.png`).
- Consistent with the explicit stability wall: AB2 M = 6 blows up without
  VIA, and at M = 6 the global α_max is 0.97, i.e. the faces that go implicit
  are exactly the ones at (or beyond) the explicit vertical CFL limit.

PBS job (via `PARENT_MODEL=ACCESS-OM2-1 JOB_CHAIN=probeVIA bash scripts/driver.sh`):
`183049014.gadi-pbs`, submitted 2026-11-03 22:40, finished with exit 0 in
2 min 24 s using 5.7 GB (express, 12 CPUs); its log
`logs/julia/ACCESS-OM2-1/1deg_jra55_iaf_omip2_cycle6/1968-1977/probe/VIA_183049014.gadi-pbs.log`
reproduces the table above verbatim.
