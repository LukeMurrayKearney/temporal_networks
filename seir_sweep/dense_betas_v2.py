"""Dense transmission rates for construction v2, chosen BEFORE the full sweep is run.

For construction v1 the extra rates between R0 = 0.2 and 6 were chosen from the finished
21-rate grid (dense_betas.py), so the grid had to be run, fetched and analysed before the dense
round could be planned.  Here the reproduction number of each grid rate is first measured
cheaply on one machine, so that the grid and the dense rates can be submitted to the cluster
together (submit_v2.sh).

    SEIR_CONSTRUCTION=v2 python3 dense_betas_v2.py --calibrate -j 4   # about an hour on 4 cores
    SEIR_CONSTRUCTION=v2 python3 dense_betas_v2.py                    # writes dense_betas_v2.json

Calibration
-----------
R0 is the pooled number of infections in generation 2 over the number in generation 1, the
index cases being generation 0 (generations.py).  It needs only the first three generations and
does not depend on the size of the population while those generations are a small part of it,
so each variant (architecture, contact model and, for a temporal arm, persistence level) is
measured on CAL_NETS networks of CAL_N people built by the sweeps' own builders, with many index
cases per epidemic (``schedule``) and each epidemic stopped after CAL_DAYS days, by when the
second generation is complete to within a few per cent.  The grid rates up to CAL_BETA_MAX are
measured; more epidemics are run at the lowest rates, where few index cases infect anyone, and
fewer index cases are used at the highest, where three generations would otherwise be a
noticeable part of a small population.  A point rests on 60 to 160 index cases, which leaves
about a tenth of noise in it, so each variant's points are smoothed by a cubic in log rate
fitted to log R0 by weighted least squares (``SmoothCurve``).
The calibration only places the dense rates.  No result of the chapter is read from it: every
rate's R0 is measured again, at full size, in the sweep itself.

How the rates are chosen
------------------------
As in dense_betas.py, with the generation-based R0 in place of the index cases' offspring that
script used: for an arm with n grid rates whose R0 (mean over the arm's variants) lies in
[R0_LO, R0_HI], DENSITY * n targets are laid evenly in R0 across the window, the target nearest
each existing rate is removed, and each remaining target is turned into a rate by inverting
every variant's calibrated R0(rate) curve (the smoothed curve; proportional to the rate below
the lowest measured point) and taking the geometric mean over the variants.  Rates are rounded to three significant figures.  Each
architecture has its own list, shared by its contact models and persistence levels.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as C                     # noqa: E402
import config_structure as CS          # noqa: E402

CAL_FILE = HERE / "dense_betas_v2_calibration.csv"
OUT = HERE / "dense_betas_v2.json"

R0_LO, R0_HI = 0.2, 6.0
DENSITY = 5
SIG_FIGS = 3

CAL_N = 20_000
CAL_NETS = 2
CAL_DAYS = 25
CAL_BETA_MAX = 85.0
CAL_MIN_GEN1 = 20            # a rate enters a variant's curve with at least this many gen-1 cases
CAL_SEED = 20261201


def schedule(beta: float) -> tuple[int, int]:
    """(epidemics per network, index cases per epidemic) at a rate."""
    if beta <= 0.25:
        return 4, 20
    if beta < 3.0:
        return 3, 20
    return 3, 10

ARMS = ["hh_temporal", "nohh_temporal", "hh_static", "nohh_static"]


def variants(arm: str) -> list[tuple[str, float | None]]:
    if arm.endswith("temporal"):
        return [(m, i) for m in C.MODELS for i in C.ICC_TARGETS]
    return [(m, None) for m in C.MODELS]


def cal_betas() -> list[float]:
    return [b for b in C.BETAS if b <= CAL_BETA_MAX]


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def _cal_task(task) -> list[dict]:
    arm, model, icc, k = task
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from gillespie_seir import SEIRParams, simulate_seir
    code = [ARMS.index(arm), C.MODELS.index(model), -1 if icc is None else int(round(icc * 1000)), k]
    seed = int(np.random.SeedSequence([CAL_SEED, 1, *[c + 1000 for c in code]]).generate_state(1)[0])
    if arm == "hh_temporal":
        from builders import build_realisation
        real = build_realisation(model, icc, CAL_N, seed)
    else:
        from builders_structure import build_realisation
        real = build_realisation(arm, model, icc, CAL_N, seed)
    edges_fn = real.edges_fn()
    rows = []
    for beta in cal_betas():
        n_runs, n_seeds = schedule(beta)
        g1 = g2 = 0
        days = final = 0.0
        t0 = time.perf_counter()
        for rep in range(n_runs):
            rng = np.random.default_rng(np.random.SeedSequence(
                [CAL_SEED, 2, *[c + 1000 for c in code], int(round(beta * 1e6)), rep]))
            seeds = rng.choice(real.n_nodes, size=n_seeds, replace=False).tolist()
            traj = simulate_seir(n_nodes=real.n_nodes, edges_fn=edges_fn,
                                 params=SEIRParams(beta=beta, sigma=C.SIGMA, gamma=C.GAMMA),
                                 initial_infected=seeds, rng=rng, max_days=CAL_DAYS)
            for t in traj.transmissions:
                if t.target_generation == 1:
                    g1 += 1
                elif t.target_generation == 2:
                    g2 += 1
            days += float(traj.times[-1])
            final += len(traj.transmissions)
        rows.append({"arm": arm, "model": model, "icc": np.nan if icc is None else icc, "net": k,
                     "beta": beta, "runs": n_runs, "index_cases": n_runs * n_seeds,
                     "n_gen1": g1, "n_gen2": g2, "mean_days": days / n_runs,
                     "mean_infections": final / n_runs,
                     "seconds": time.perf_counter() - t0, "n_nodes": real.n_nodes})
    return rows


def calibrate(workers: int, arms: list[str]) -> None:
    tasks = [(arm, m, i, k) for arm in arms for (m, i) in variants(arm) for k in range(CAL_NETS)]
    # temporal tasks are the long ones: start them first
    tasks.sort(key=lambda t: not t[0].endswith("temporal"))
    done = pd.read_csv(CAL_FILE) if CAL_FILE.exists() else None
    if done is not None:
        have = {(r.arm, r.model, None if pd.isna(r.icc) else float(r.icc), int(r.net))
                for r in done[["arm", "model", "icc", "net"]].drop_duplicates().itertuples()}
        tasks = [t for t in tasks if (t[0], t[1], t[2], t[3]) not in have]
    print(f"{len(tasks)} calibration task(s) on {workers} worker(s); n = {CAL_N}, "
          f"{CAL_DAYS} days, {len(cal_betas())} rates", flush=True)
    t0 = time.perf_counter()
    with Pool(workers) as pool:
        for i, rows in enumerate(pool.imap_unordered(_cal_task, tasks), 1):
            df = pd.DataFrame(rows)
            df.to_csv(CAL_FILE, mode="a", header=not CAL_FILE.exists(), index=False)
            r = rows[0]
            print(f"[{i}/{len(tasks)}] {r['arm']} {r['model']} icc {r['icc']} net {r['net']}: "
                  f"{sum(x['seconds'] for x in rows):.0f}s  ({time.perf_counter() - t0:.0f}s elapsed)",
                  flush=True)


# ---------------------------------------------------------------------------
# Choosing the rates
# ---------------------------------------------------------------------------

def round_sig(x: float, sig: int = SIG_FIGS) -> float:
    return float(f"{x:.{sig}g}")


def btag(b: float) -> int:
    """The integer the runners key a rate by (done markers, seeds, file names)."""
    return int(round(b * 1e6))


class SmoothCurve:
    """Monotone R0(rate) for one variant: a cubic in log rate fitted to log R0.

    Points are weighted by the reciprocal of the variance of the log ratio, 1/n_gen1 + 1/n_gen2.
    If the cubic is not increasing over the measured range a quadratic is used, then a line.
    Below the lowest measured rate R0 is proportional to the rate, which is what transmission
    does when every contact transmits with a small probability.
    """

    def __init__(self, beta, g1, g2):
        beta, g1, g2 = (np.asarray(x, float) for x in (beta, g1, g2))
        keep = (g1 >= CAL_MIN_GEN1) & (g2 > 0)
        lb, lr = np.log(beta[keep]), np.log(g2[keep] / g1[keep])
        w = 1.0 / (1.0 / g1[keep] + 1.0 / g2[keep])
        self.points = {float(b): float(r) for b, r in zip(beta[keep], g2[keep] / g1[keep])}
        xs = np.linspace(lb.min(), lb.max(), 2000)
        for deg in (3, 2, 1):
            coef = np.polyfit(lb, lr, deg, w=np.sqrt(w))
            ys = np.polyval(coef, xs)
            if np.all(np.diff(ys) > 0):
                break
        else:
            raise RuntimeError("no increasing fit")
        self.degree, self.xs, self.ys = deg, xs, ys
        res = lr - np.polyval(coef, lb)
        self.rms_log_residual = float(np.sqrt(np.average(res ** 2, weights=w)))

    def predict(self, b):
        lb = np.log(b)
        if lb < self.xs[0]:
            return float(np.exp(self.ys[0] + lb - self.xs[0]))
        return float(np.exp(np.interp(lb, self.xs, self.ys)))

    def beta_at(self, r0):
        lr = np.log(r0)
        if lr < self.ys[0]:
            return float(np.exp(self.xs[0] + lr - self.ys[0]))
        if lr > self.ys[-1]:
            return float("nan")
        return float(np.exp(np.interp(lr, self.ys, self.xs)))


def plan_arm(cal: pd.DataFrame, arm: str) -> dict:
    c = cal[cal["arm"] == arm]
    curves, names, table = [], [], {}
    for model, icc in variants(arm):
        g = c[(c["model"] == model) & (c["icc"].isna() if icc is None else np.isclose(c["icc"], icc))]
        if g["net"].nunique() < CAL_NETS:
            raise RuntimeError(f"{arm} {model} {icc}: calibration incomplete")
        s = g.groupby("beta")[["n_gen1", "n_gen2"]].sum()
        curve = SmoothCurve(s.index.to_numpy(float), s["n_gen1"].to_numpy(), s["n_gen2"].to_numpy())
        curves.append(curve)
        name = f"{model}|{'' if icc is None else icc}"
        names.append(name)
        table[name] = {"measured": {f"{b:g}": r for b, r in curve.points.items()},
                       "degree": curve.degree, "rms_log_residual": curve.rms_log_residual}

    grid = {b: float(np.mean([f.predict(b) for f in curves])) for b in C.BETAS if b <= CAL_BETA_MAX}
    existing = {b: r for b, r in grid.items() if R0_LO <= r <= R0_HI}
    n_old = len(existing)
    targets = list(np.linspace(R0_LO, R0_HI, DENSITY * n_old))
    for r0 in existing.values():
        targets.pop(int(np.argmin(np.abs(np.array(targets) - r0))))

    taken = {btag(b) for b in C.BETAS}
    new = []
    for t in targets:
        betas = [f.beta_at(t) for f in curves]
        if not all(np.isfinite(betas)) or min(betas) <= 0:
            raise RuntimeError(f"{arm}: cannot invert R0(rate) at R0 = {t:.3f}")
        b = round_sig(float(np.exp(np.mean(np.log(betas)))))
        if btag(b) in taken:
            continue
        taken.add(btag(b))
        new.append({"beta": b, "target_r0": float(t),
                    "calibrated_r0_range": [float(min(f.predict(b) for f in curves)),
                                            float(max(f.predict(b) for f in curves))]})
    new.sort(key=lambda d: d["beta"])
    spread = [max(f.beta_at(2.0) for f in curves) / min(f.beta_at(2.0) for f in curves)]
    return {
        "variants": names,
        "calibrated_r0": table,
        "grid_r0_mean_over_variants": {f"{b:g}": r for b, r in grid.items()},
        "existing_betas_in_window": [float(b) for b in existing],
        "n_existing_in_window": n_old,
        "rate_at_r0_2": {n: f.beta_at(2.0) for n, f in zip(names, curves)},
        "spread_of_rate_at_r0_2": float(spread[0]),
        "new": new,
        "betas": [d["beta"] for d in new],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("-j", "--workers", type=int, default=4)
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    args = ap.parse_args()
    if C.CONSTRUCTION != "v2":
        raise SystemExit("set SEIR_CONSTRUCTION=v2: these rates are for construction v2")
    if args.calibrate:
        calibrate(args.workers, args.arms)
        return

    cal = pd.read_csv(CAL_FILE)
    plan = {
        "construction": C.CONSTRUCTION, "r0_window": [R0_LO, R0_HI], "density": DENSITY,
        "grid": list(C.BETAS), "size": 100_000, "sim_reps": 10,
        # for v2_plan.py, which imports nothing of the sweep
        "models": list(C.MODELS), "iccs": list(C.ICC_TARGETS),
        "out_main": C.OUT_DIR.name, "out_structure": CS.OUT_DIR.name,
        "calibration": {"n": CAL_N, "networks": CAL_NETS, "days": CAL_DAYS,
                        "runs_and_index_cases": {f"{b:g}": list(schedule(b)) for b in cal_betas()},
                        "min_gen1": CAL_MIN_GEN1, "file": CAL_FILE.name},
        "arms": {},
    }
    for arm in ARMS:
        plan["arms"][arm] = plan_arm(cal, arm)
    OUT.write_text(json.dumps(plan, indent=1))
    for arm, p in plan["arms"].items():
        g = p["grid_r0_mean_over_variants"]
        print(f"{arm:14s} grid rates in window {p['n_existing_in_window']:2d} -> +{len(p['betas']):3d} new "
              f"({p['betas'][0]:g} .. {p['betas'][-1]:g}); R0 = 2 near rate "
              f"{float(np.exp(np.mean(np.log(list(p['rate_at_r0_2'].values()))))):.3g} "
              f"(variants within a factor {p['spread_of_rate_at_r0_2']:.2f})")
        print("               calibrated R0 at the grid rates: "
              + " ".join(f"{b}:{r:.2f}" for b, r in g.items()))
    print("wrote", OUT.name)


if __name__ == "__main__":
    main()
