"""Rates, jobs and progress of the sweep under construction v2.

Read by run_v2.slurm, submit_v2.sh and status_v2.sh, so that the three cannot disagree.  Uses
the standard library only, so it runs with whatever python a login node has.

    python3 v2_plan.py jobs [--chunks K] [--arms ARM ...]   one line per cluster job: name, arm,
                                                            model, icc, chunk, chunks, CPUs, hours,
                                                            units finished, units in all
    python3 v2_plan.py betas ARM CHUNK NCHUNKS grid|dense|all
    python3 v2_plan.py status                               done markers against the plan

The sweep
---------
Every architecture is run at n = 100,000 on ten networks per contact model (and, for a temporal
arm, per persistence level), ten epidemics per network and rate, at

* the 21 grid rates of config.BETAS, shared by all architectures, and
* the architecture's dense rates of dense_betas_v2.json (dense_betas_v2.py).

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

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import config as C                    # noqa: E402  (standard library only)

PLAN_FILE = HERE / "dense_betas_v2.json"
ARMS = ["hh_temporal", "nohh_temporal", "hh_static", "nohh_static"]
SIZE = 100_000
NET_REPS = 10

# Time limit of a whole variant on 10 CPUs; a job is given its share.  From the recorded run
# times of construction v1 (3,713 and 2,638 CPU-hours for the six variants of each temporal
# arm, so 62 and 44 hours a variant) and the cost of a simulated day under v2 relative to v1,
# timed side by side on whole epidemics (0.80 and 0.93): about 50 and 41 hours a variant, with
# a margin of 1.8 for the slowest network, a slower node and longer epidemics.
VARIANT_HOURS = {"hh_temporal": 90.0, "nohh_temporal": 75.0}
STATIC_HOURS = 12
MAX_HOURS = 48


def btag(b: float) -> int:
    return int(round(b * 1e6))


def plan() -> dict:
    if not PLAN_FILE.exists():
        raise SystemExit(f"{PLAN_FILE.name} not found: run dense_betas_v2.py first")
    return json.loads(PLAN_FILE.read_text())


def all_betas(arm: str) -> list[float]:
    dense = plan()["arms"][arm]["betas"]
    seen, out = set(), []
    for b in sorted(list(C.BETAS) + list(dense)):
        if btag(b) not in seen:
            seen.add(btag(b))
            out.append(float(b))
    return out


def chunk_betas(arm: str, i: int, k: int, which: str) -> list[float]:
    grid = {btag(b) for b in C.BETAS}
    betas = all_betas(arm)[i::k]
    if which == "grid":
        return [b for b in betas if btag(b) in grid]
    if which == "dense":
        return [b for b in betas if btag(b) not in grid]
    return betas


def cell_stems(arm: str, model: str | None, icc: float | None) -> list[str]:
    """The done-marker stems (cell ids) of the networks a job runs."""
    models = C.MODELS if model in (None, "-", "") else [model]
    stems = []
    for m in models:
        if arm == "hh_temporal":
            stems += [f"{m}__icc{int(round(icc * 1000)):04d}__n{SIZE}__net{r}" for r in range(NET_REPS)]
        else:
            tag = "na" if icc is None else f"{int(round(icc * 1000)):04d}"
            stems += [f"{arm}__{m}__icc{tag}__n{SIZE}__net{r}" for r in range(NET_REPS)]
    return stems


def job_progress(job: dict) -> tuple[int, int]:
    """(finished, total) units of a job; a unit is one network at one rate."""
    import config_structure as CS
    out_dir = C.OUT_DIR if job["arm"] == "hh_temporal" else CS.OUT_DIR
    icc = None if job["icc"] == "-" else float(job["icc"])
    stems = cell_stems(job["arm"], job["model"], icc)
    betas = chunk_betas(job["arm"], job["chunk"], job["nchunks"], "all")
    done = sum((out_dir / "_done" / f"{s}__beta{btag(b):08d}.done").exists()
               for s in stems for b in betas)
    return done, len(stems) * len(betas)


def jobs(chunks: int, arms: list[str]) -> list[dict]:
    out = []
    for arm in arms:
        if arm.endswith("temporal"):
            hours = min(MAX_HOURS, math.ceil(VARIANT_HOURS[arm] / chunks))
            for model in C.MODELS:
                for icc in C.ICC_TARGETS:
                    for c in range(chunks):
                        out.append({"name": f"v2_{arm}_{model}_icc{icc:g}_c{c}", "arm": arm,
                                    "model": model, "icc": repr(icc), "chunk": c,
                                    "nchunks": chunks, "cpus": NET_REPS, "hours": hours})
        else:
            out.append({"name": f"v2_{arm}", "arm": arm, "model": "-", "icc": "-", "chunk": 0,
                        "nchunks": 1, "cpus": NET_REPS * len(C.MODELS), "hours": STATIC_HOURS})
    return out


def status() -> None:
    import config_structure as CS
    total_done = total_want = 0
    for arm in ARMS:
        n_betas = len(all_betas(arm))
        out_dir = C.OUT_DIR if arm == "hh_temporal" else CS.OUT_DIR
        for model in C.MODELS:
            iccs = C.ICC_TARGETS if arm.endswith("temporal") else [None]
            for icc in iccs:
                if arm == "hh_temporal":
                    stem = f"{model}__icc{int(round(icc * 1000)):04d}__n{SIZE}__net"
                else:
                    tag = "na" if icc is None else f"{int(round(icc * 1000)):04d}"
                    stem = f"{arm}__{model}__icc{tag}__n{SIZE}__net"
                done = len(glob.glob(str(out_dir / "_done" / f"{stem}*__beta*.done")))
                want = NET_REPS * n_betas
                total_done += done
                total_want += want
                label = f"{arm} {model}" + ("" if icc is None else f" icc {icc:g}")
                print(f"{label:38s} {done:5d} of {want:5d}  ({100 * done / want:5.1f}%)")
    print(f"{'all':38s} {total_done:5d} of {total_want:5d}  ({100 * total_done / total_want:5.1f}%)"
          f"   [each is one network at one rate: ten epidemics]")
    if C.CONSTRUCTION != "v2":
        print("NOTE: SEIR_CONSTRUCTION is not v2, so the folders counted are those of construction v1.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jobs")
    j.add_argument("--chunks", type=int, default=3)
    j.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    b = sub.add_parser("betas")
    b.add_argument("arm", choices=ARMS)
    b.add_argument("chunk", type=int)
    b.add_argument("nchunks", type=int)
    b.add_argument("which", choices=["grid", "dense", "all"])
    sub.add_parser("status")
    args = ap.parse_args()

    if args.cmd == "jobs":
        if args.chunks < 2:
            raise SystemExit("at least two chunks: a whole hh_temporal variant does not fit in 48 h")
        for job in jobs(args.chunks, args.arms):
            done, total = job_progress(job)
            print(job["name"], job["arm"], job["model"], job["icc"], job["chunk"], job["nchunks"],
                  job["cpus"], job["hours"], done, total)
    elif args.cmd == "betas":
        print(" ".join(repr(x) for x in chunk_betas(args.arm, args.chunk, args.nchunks, args.which)))
    else:
        status()


if __name__ == "__main__":
    main()
