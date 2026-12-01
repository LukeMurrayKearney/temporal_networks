"""Check a copy of the construction-v2 sweep results against the plan, file by file.

    python3 verify_v2.py                 # markers, shards, network shards
    python3 verify_v2.py --series        # ... and every daily series opens and is complete
    python3 verify_v2.py --logs          # ... and every transmission log that should exist does
    python3 verify_v2.py --logs --only icc0365     # only the cells whose name contains this

Run it where the results are (the cluster, or the laptop after fetch_results.sh).  The sweep
writes its files once and never edits them, and fetch_results.sh therefore skips any file that is
already here; a file copied while it was still being written would stay truncated for ever.  This
script finds such files, and units of the plan that are missing, so that they can be removed and
fetched again.  It reads only.

A unit is one network realisation at one rate (ten epidemics).  For each unit of the plan
(v2_plan.py, dense_betas_v2.json) it checks that

* the done-marker exists and counts ten epidemics;
* the shard has exactly those ten epidemics (sim_rep 0 to 9), each with a final size, its
  generation counts and its seeds;
* with --series, each epidemic's daily series exists and decompresses to its end;
* with --logs, each epidemic that infected anyone has a transmission log with exactly as many
  rows as people infected (compared only for an epidemic run to its end, max_days = -1),
  wherever the plan keeps logs (the 21 grid rates of the temporal arms), and decompresses to
  its end.

It needs only the standard library.  Exit status 1 if anything is wrong.
"""
import argparse
import csv
import gzip
import json
import os
import sys

import v2_plan as P

SIM_REPS = 10


def gz_rows(path):
    """Data rows of a gzipped CSV, read to the end (which checks the CRC), or None if broken."""
    try:
        with gzip.open(path, "rt", newline="") as f:
            n = sum(1 for _ in f)
        return n - 1
    except (OSError, EOFError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--series", action="store_true")
    ap.add_argument("--logs", action="store_true")
    ap.add_argument("--only", default=None, help="check only the cells whose name contains this")
    ap.add_argument("--arms", nargs="+", default=P.ARMS, choices=P.ARMS)
    ap.add_argument("--list", type=int, default=40, help="how many problems to print (default 40)")
    a = ap.parse_args()

    plan = P.plan()
    grid = set(P.btag(b) for b in plan["grid"])
    problems, n_units, n_ok, n_series, n_logs, n_epidemics = [], 0, 0, 0, 0, 0
    missing_units = 0
    for arm in a.arms:
        out = P.out_dir(arm)
        temporal = arm.endswith("temporal")
        betas = P.all_betas(arm)
        for model in plan["models"]:
            for icc in (plan["iccs"] if temporal else [None]):
                for cell in P.cell_stems(arm, model, icc):
                    if a.only and a.only not in cell:
                        continue
                    if not os.path.exists(os.path.join(out, "shards", "network_%s.csv" % cell)):
                        problems.append(("no network shard", os.path.join(out, "shards", "network_%s.csv" % cell)))
                    for b in betas:
                        n_units += 1
                        stem = "%s__beta%08d" % (cell, P.btag(b))
                        marker = os.path.join(out, "_done", stem + ".done")
                        shard = os.path.join(out, "shards", "runs_%s.csv" % stem)
                        if not os.path.exists(marker):
                            missing_units += 1
                            problems.append(("unit not finished (no marker)", marker))
                            continue
                        try:
                            m = json.load(open(marker))
                        except ValueError:
                            problems.append(("marker unreadable", marker)); continue
                        if m.get("n_runs") != SIM_REPS:
                            problems.append(("marker counts %r epidemics" % m.get("n_runs"), marker)); continue
                        if not os.path.exists(shard):
                            problems.append(("no shard", shard)); continue
                        with open(shard, newline="") as f:
                            rows = list(csv.DictReader(f))
                        reps = sorted(int(r["sim_rep"]) for r in rows if r.get("sim_rep") not in (None, ""))
                        bad = reps != list(range(SIM_REPS))
                        for r in rows:
                            for k in ("final_size", "n_seeds", "n_gen1", "n_gen2", "seed_nodes", "sim_seed", "n_nodes"):
                                if r.get(k) in (None, ""):
                                    bad = True
                        if bad:
                            problems.append(("shard incomplete", shard)); continue
                        ok = True
                        n_epidemics += len(rows)
                        for r in rows:
                            name = "%s__rep%d.csv.gz" % (stem, int(r["sim_rep"]))
                            infected = int(float(r["final_size"])) - int(float(r["n_seeds"]))
                            if a.series:
                                f = os.path.join(out, "daily_series", name)
                                if not os.path.exists(f):
                                    problems.append(("no daily series", f)); ok = False
                                elif gz_rows(f) is None:
                                    problems.append(("daily series truncated", f)); ok = False
                                else:
                                    n_series += 1
                            if a.logs and temporal and P.btag(b) in grid and infected > 0:
                                f = os.path.join(out, "transmission_logs", name)
                                if not os.path.exists(f):
                                    problems.append(("no transmission log", f)); ok = False
                                else:
                                    n = gz_rows(f)
                                    if n is None:
                                        problems.append(("transmission log truncated", f)); ok = False
                                    elif n != infected and int(float(r.get("max_days") or -1)) < 0:
                                        problems.append(("transmission log has %d rows for %d infections"
                                                         % (n, infected), f)); ok = False
                                    else:
                                        n_logs += 1
                        n_ok += ok
    print("units in the plan%s: %d; complete and consistent: %d; not finished: %d"
          % ("" if not a.only else " (cells containing %r)" % a.only, n_units, n_ok, missing_units))
    print("epidemics read: %d" % n_epidemics
          + ("; daily series read to the end: %d" % n_series if a.series else "")
          + ("; transmission logs read to the end: %d" % n_logs if a.logs else ""))
    other = [p for p in problems if not p[0].startswith("unit not finished")]
    if problems:
        print("\n%d problem(s), of which %d other than unfinished units:" % (len(problems), len(other)))
        for why, path in (other + [p for p in problems if p not in other])[: a.list]:
            print("  %-34s %s" % (why, os.path.relpath(path, P.HERE)))
        if len(problems) > a.list:
            print("  ... (--list N prints more)")
        if other:
            print("\nA truncated or incomplete file here that is whole on the cluster: delete the local "
                  "copy and fetch again.")
        sys.exit(1)
    print("nothing wrong")


if __name__ == "__main__":
    main()
