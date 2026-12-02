#!/usr/bin/env python3
"""Residual vs simulated years (and wall time) for one Newton–Krylov solve.

Chains the logs of one NK solve (the first job plus its `INITIAL_AGE=latest`
restarts, in chronological = job-ID order) into a single small table with one
row per residual evaluation `G(x) = Φ(x) − x`.

Every completed `Φ!` call is one simulated year, whether it is a residual
evaluation (`source_rate=1.0`) or a GMRES Jacobian–vector product
(`source_rate=0.0`), and logs its own wall time (`Φ! call #k done (…s)`).
The cumulative counters therefore include everything actually integrated:
JVPs, the residual re-evaluation at the start of each restart, and work done
after the last residual of a job that was then killed.

Columns
-------
  jobid             PBS job the residual was evaluated in
  newton            residual index within that job (1 = restart re-evaluation
                    of the previous job's last iterate, when `restart` is 1)
  restart           1 if this row is the first residual of a restart job
  sim_years         cumulative completed Φ! calls (= simulated years) so far
  jvps              JVP Φ! calls since the previous residual row
  phi_wall_hours    cumulative wall time spent inside Φ! so far
  eff_sim_years     simulated years invested in the iterate whose drift this
                    row reports, for the same solve run as one uninterrupted
                    job. Unlike sim_years it excludes (a) the Φ! call that
                    evaluates this row's own residual — so the initial age
                    sits at 0 — and (b) the work a restart throws away: the
                    Φ! calls a job completed after its last residual
                    (unfinished GMRES, lost at the kill) and the restart's
                    re-evaluation of that same residual.
  eff_phi_wall_hours  the same for phi_wall_hours
  vol_rms_drift_years, max_drift_years, mean_drift_years
                    norms of the 1-year drift Φ(x) − x, in years

`phi_wall_hours` counts only time inside Φ! (not setup, factorisation or the
preconditioner solves), and Φ! calls cut off by a walltime kill are not counted.

Usage
-----
  scripts/analysis/nk_convergence_table.py --csv out.csv LOG [LOG ...]
"""

import argparse
import csv
import re
import sys

RE_START = re.compile(r"Φ! call #\d+ starting \(source_rate=([0-9.eE+-]+)\)")
RE_DONE = re.compile(r"Φ! call #\d+ done \(([0-9.eE+-]+)s\)")
RE_GRES = re.compile(r"G! residual")
RE_JOBID = re.compile(r"(\d+)\.gadi-pbs")
DRIFT_KEYS = ("vol_rms_drift_years", "max_drift_years", "mean_drift_years")
RE_DRIFT = {k: re.compile(k + r"\s*=\s*([0-9.eE+-]+)") for k in DRIFT_KEYS}

COLUMNS = ["jobid", "newton", "restart", "sim_years", "jvps", "phi_wall_hours",
           "eff_sim_years", "eff_phi_wall_hours", *DRIFT_KEYS]


def jobid_of(path):
    m = RE_JOBID.search(path)
    return int(m.group(1)) if m else 0


def build_rows(logs):
    rows = []
    sim_years = 0          # completed Φ! calls so far (all logs)
    wall_s = 0.0           # wall seconds inside completed Φ! calls so far
    jvps = 0               # completed JVP calls since the last residual row
    eff_years = 0          # sim_years minus work discarded by restarts
    eff_wall_s = 0.0
    prev = (0, 0.0)        # (sim_years, wall_s) at the previous residual row
    last_call_s = 0.0      # wall seconds of the most recent completed Φ! call
    for i_log, path in enumerate(sorted(logs, key=jobid_of)):
        newton = 0
        cur = None          # residual row still collecting its drift norms
        is_jvp = False      # role of the Φ! call currently running
        with open(path, "r", errors="replace") as fh:
            for line in fh:
                m = RE_START.search(line)
                if m:
                    is_jvp = abs(float(m.group(1))) < 1e-12
                    continue
                m = RE_DONE.search(line)
                if m:
                    sim_years += 1
                    last_call_s = float(m.group(1))
                    wall_s += last_call_s
                    jvps += is_jvp
                    continue
                if RE_GRES.search(line):
                    newton += 1
                    restart = newton == 1 and i_log > 0 and bool(rows)
                    if not restart:
                        # Work since the previous residual (same job, or the
                        # very first residual) was all used.
                        eff_years += sim_years - prev[0]
                        eff_wall_s += wall_s - prev[1]
                    prev = (sim_years, wall_s)
                    cur = {
                        "jobid": jobid_of(path),
                        "newton": newton,
                        "restart": int(restart),
                        "sim_years": sim_years,
                        "jvps": jvps,
                        "phi_wall_hours": round(wall_s / 3600, 3),
                        # minus the residual evaluation that just completed
                        "eff_sim_years": eff_years - 1,
                        "eff_phi_wall_hours": round((eff_wall_s - last_call_s) / 3600, 3),
                        **{k: None for k in DRIFT_KEYS},
                    }
                    rows.append(cur)
                    jvps = 0
                    continue
                if cur is not None:
                    for k, rx in RE_DRIFT.items():
                        if cur[k] is None:
                            dm = rx.search(line)
                            if dm:
                                cur[k] = float(dm.group(1))
    return rows, sim_years, wall_s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="NK solve logs of ONE solve (any order; sorted by job ID)")
    ap.add_argument("--csv", default=None, help="write the table to this CSV file")
    args = ap.parse_args()

    rows, sim_years, wall_s = build_rows(args.logs)
    if not rows:
        sys.exit("no `G! residual` blocks found in the given logs")

    print(" ".join(f"{c:>20}" if c in DRIFT_KEYS else f"{c:>14}" for c in COLUMNS))
    for r in rows:
        print(" ".join(
            f"{r[c]:>20.3e}" if c in DRIFT_KEYS and r[c] is not None else f"{str(r[c]):>14}"
            for c in COLUMNS
        ))
    print(f"total: {sim_years} simulated years, {wall_s / 3600:.1f} h inside Φ! "
          f"({len(args.logs)} logs)")

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} rows -> {args.csv}")


if __name__ == "__main__":
    main()
