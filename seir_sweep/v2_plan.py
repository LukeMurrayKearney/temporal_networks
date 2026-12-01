"""Rates, jobs and progress of the sweep under construction v2.

Read by run_v2.slurm, submit_v2.sh and status_v2.sh, so that the three cannot disagree.

    python v2_plan.py jobs [--chunks K] [--arms ARM ...]   one line per cluster job: name, arm,
                                                           model, icc, chunk, chunks, CPUs, hours,
                                                           units finished, units in all
    python v2_plan.py betas ARM CHUNK NCHUNKS grid|dense|all
    python v2_plan.py status                               done markers against the plan

It uses the standard library only, imports nothing of the sweep, and is written to run under any
Python from 2.7 on, because submit_v2.sh and status_v2.sh are run on a login node whose own
python may be old.  Everything it needs (the grid rates, the dense rates, the contact models,
the persistence levels, the output folders) is in dense_betas_v2.json, which dense_betas_v2.py
writes from config.py.

The sweep
---------
Every architecture is run at n = 100,000 on ten networks per contact model (and, for a temporal
arm, per persistence level), ten epidemics per network and rate, at

* the 21 grid rates of config.BETAS, shared by all architectures, and
* the architecture's dense rates (dense_betas_v2.py).

Jobs
----
* A temporal arm: one job per contact model, persistence level and chunk of rates, with one
  CPU per network (10 CPUs).  The rates of a variant, grid and dense together and sorted, are
  dealt out in turn to the chunks (rate i goes to chunk i mod K), which balances their cost
  because cost varies smoothly with the rate.  A job keeps transmission logs for its grid rates
  and none for its dense rates.
* A static arm: one job, both contact models, 20 CPUs, no transmission logs (a static epidemic
  can be replayed exactly from its seed).

With the default of three chunks that is 2 x 6 x 3 + 2 = 38 jobs.
"""
from __future__ import print_function

import argparse
import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN_FILE = os.path.join(HERE, "dense_betas_v2.json")
ARMS = ["hh_temporal", "nohh_temporal", "hh_static", "nohh_static"]
SIZE = 100000
NET_REPS = 10

# Time limit of a whole variant on 10 CPUs; a job is given its share.  From the recorded run
# times of construction v1 (3,713 and 2,638 CPU-hours for the six variants of each temporal
# arm, so 62 and 44 hours a variant) and the cost of a simulated day under v2 relative to v1,
# timed side by side on whole epidemics (0.80 and 0.93): about 50 and 41 hours a variant, with
# a margin of 1.8 for the slowest network, a slower node and longer epidemics.
VARIANT_HOURS = {"hh_temporal": 90.0, "nohh_temporal": 75.0}
STATIC_HOURS = 12
MAX_HOURS = 48

_PLAN = None


def plan():
    global _PLAN
    if _PLAN is None:
        if not os.path.exists(PLAN_FILE):
            raise SystemExit("dense_betas_v2.json not found: run dense_betas_v2.py first")
        with open(PLAN_FILE) as f:
            _PLAN = json.load(f)
        if _PLAN.get("construction") != "v2":
            raise SystemExit("dense_betas_v2.json is not a plan for construction v2")
    return _PLAN


def btag(b):
    """The integer the runners key a rate by (done markers, seeds, file names)."""
    return int(round(b * 1e6))


def all_betas(arm):
    p = plan()
    seen, out = set(), []
    for b in sorted(list(p["grid"]) + list(p["arms"][arm]["betas"])):
        if btag(b) not in seen:
            seen.add(btag(b))
            out.append(float(b))
    return out


def chunk_betas(arm, i, k, which):
    grid = set(btag(b) for b in plan()["grid"])
    betas = all_betas(arm)[i::k]
    if which == "grid":
        return [b for b in betas if btag(b) in grid]
    if which == "dense":
        return [b for b in betas if btag(b) not in grid]
    return betas


def icc_tag(icc):
    return "na" if icc is None else "%04d" % int(round(icc * 1000))


def cell_stems(arm, model, icc):
    """The cell ids (done-marker stems) of the networks a job runs."""
    models = plan()["models"] if model in (None, "-", "") else [model]
    stems = []
    for m in models:
        for r in range(NET_REPS):
            if arm == "hh_temporal":
                stems.append("%s__icc%s__n%d__net%d" % (m, icc_tag(icc), SIZE, r))
            else:
                stems.append("%s__%s__icc%s__n%d__net%d" % (arm, m, icc_tag(icc), SIZE, r))
    return stems


def out_dir(arm):
    p = plan()
    return os.path.join(HERE, p["out_main"] if arm == "hh_temporal" else p["out_structure"])


def job_progress(job):
    """(finished, total) units of a job; a unit is one network at one rate."""
    icc = None if job["icc"] == "-" else float(job["icc"])
    stems = cell_stems(job["arm"], job["model"], icc)
    betas = chunk_betas(job["arm"], job["chunk"], job["nchunks"], "all")
    done_dir = os.path.join(out_dir(job["arm"]), "_done")
    done = sum(os.path.exists(os.path.join(done_dir, "%s__beta%08d.done" % (s, btag(b))))
               for s in stems for b in betas)
    return done, len(stems) * len(betas)


def jobs(chunks, arms):
    p = plan()
    out = []
    for arm in arms:
        if arm.endswith("temporal"):
            hours = int(min(MAX_HOURS, math.ceil(VARIANT_HOURS[arm] / float(chunks))))
            for model in p["models"]:
                for icc in p["iccs"]:
                    for c in range(chunks):
                        out.append({"name": "v2_%s_%s_icc%g_c%d" % (arm, model, icc, c),
                                    "arm": arm, "model": model, "icc": repr(float(icc)),
                                    "chunk": c, "nchunks": chunks, "cpus": NET_REPS,
                                    "hours": hours})
        else:
            out.append({"name": "v2_%s" % arm, "arm": arm, "model": "-", "icc": "-", "chunk": 0,
                        "nchunks": 1, "cpus": NET_REPS * len(p["models"]),
                        "hours": STATIC_HOURS})
    return out


def status():
    p = plan()
    total_done = total_want = 0
    for arm in ARMS:
        n_betas = len(all_betas(arm))
        iccs = p["iccs"] if arm.endswith("temporal") else [None]
        for model in p["models"]:
            for icc in iccs:
                stem = cell_stems(arm, model, icc)[0][:-1]          # "...__net"
                done = len(glob.glob(os.path.join(out_dir(arm), "_done", stem + "*__beta*.done")))
                want = NET_REPS * n_betas
                total_done += done
                total_want += want
                label = "%s %s" % (arm, model) + ("" if icc is None else " icc %g" % icc)
                print("%-38s %5d of %5d  (%5.1f%%)" % (label, done, want, 100.0 * done / want))
    print("%-38s %5d of %5d  (%5.1f%%)   [a unit is one network at one rate: ten epidemics]"
          % ("all", total_done, total_want, 100.0 * total_done / total_want))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["jobs", "betas", "status"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--chunks", type=int, default=3)
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    args = ap.parse_args()

    if args.cmd == "jobs":
        if args.rest:
            raise SystemExit("jobs takes --chunks and --arms only")
        if args.chunks < 2:
            raise SystemExit("at least two chunks: a whole hh_temporal variant does not fit in 48 h")
        for job in jobs(args.chunks, args.arms):
            done, total = job_progress(job)
            print(job["name"], job["arm"], job["model"], job["icc"], job["chunk"], job["nchunks"],
                  job["cpus"], job["hours"], done, total)
    elif args.cmd == "betas":
        if len(args.rest) != 4 or args.rest[0] not in ARMS or args.rest[3] not in ("grid", "dense", "all"):
            raise SystemExit("usage: v2_plan.py betas ARM CHUNK NCHUNKS grid|dense|all")
        arm, i, k, which = args.rest[0], int(args.rest[1]), int(args.rest[2]), args.rest[3]
        print(" ".join(repr(x) for x in chunk_betas(arm, i, k, which)))
    else:
        status()


if __name__ == "__main__":
    main()
