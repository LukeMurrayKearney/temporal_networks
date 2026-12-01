"""Generation counts per run, and the reproduction number built from them.

R0 in this project is the average number of secondary cases caused by the
people the index cases infect. Index cases are generation 0, the people they
infect generation 1, and so on, so

    R0 = (infections in generation 2) / (infections in generation 1),

pooled over every run at a given beta (the data-driven-networks paper's
sum(I3)/sum(I2), whose numbering starts the seeds at generation 1). Index cases
are chosen at random; the people they infect were reached along contacts, so
their offspring is the reproduction number the epidemic actually runs at.

Every run now records ``n_gen1`` and ``n_gen2``. Runs made before that are
backfilled into side files, one per (network realisation, beta), next to the
shards:

    <outputs dir>/gen_counts/<cell>__beta<tag>.csv
        cell, beta, beta_tag, sim_rep, n_gen1, n_gen2, method,
        final_size_recorded, final_size_replay, exact

``method`` is ``log`` when the counts were read from the run's transmission log,
``record`` when the run had no transmissions at all (so both counts are zero),
and ``replay`` when the run was simulated again from its recorded seeds. A
replayed run is checked against the recorded final size: ``exact`` says whether
it is the same epidemic. Static arms replay exactly; temporal arms do when the
network realisation's betas are replayed in the order they were first run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SIDE_COLUMNS = ["cell", "beta", "beta_tag", "sim_rep", "n_gen1", "n_gen2", "method",
                "final_size_recorded", "final_size_replay", "exact"]


def btag(beta: float) -> str:
    return f"{int(round(float(beta) * 1e6)):08d}"


def gen_counts(tdf: pd.DataFrame) -> tuple[int, int]:
    """(infections in generation 1, infections in generation 2) of one run."""
    if tdf is None or tdf.empty:
        return 0, 0
    g = tdf["target_generation"].to_numpy()
    return int((g == 1).sum()), int((g == 2).sum())


def gen_row(tdf: pd.DataFrame) -> dict:
    """The per-run columns every run records."""
    n1, n2 = gen_counts(tdf)
    return {"n_gen1": n1, "n_gen2": n2,
            "r0_gen": (n2 / n1) if n1 > 0 else float("nan")}


def side_path(out_dir: Path, cell: str, beta: float) -> Path:
    return Path(out_dir) / "gen_counts" / f"{cell}__beta{btag(beta)}.csv"


def recorded_rows(out_dir: Path, cell: str, beta: float) -> pd.DataFrame | None:
    """The recorded runs of one (cell, beta), from its shard."""
    f = Path(out_dir) / "shards" / f"runs_{cell}__beta{btag(beta)}.csv"
    if not f.exists():
        return None
    return pd.read_csv(f, usecols=["sim_rep", "final_size", "n_seeds"])


def write_side(out_dir: Path, cell: str, beta: float, records: list[dict]) -> Path:
    f = side_path(out_dir, cell, beta)
    f.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.insert(0, "beta_tag", btag(beta))
    df.insert(0, "beta", beta)
    df.insert(0, "cell", cell)
    tmp = f.with_suffix(".tmp")
    df[SIDE_COLUMNS].to_csv(tmp, index=False)
    tmp.replace(f)                       # never leave a half-written side file
    return f


def from_logs(out_dir: Path, cell: str, beta: float) -> list[dict] | None:
    """Counts for every recorded run of one (cell, beta) from its logs, or None
    if any run that transmitted has no log on disk."""
    rec = recorded_rows(out_dir, cell, beta)
    if rec is None or not len(rec):
        return None
    tlog = Path(out_dir) / "transmission_logs"
    out = []
    for r in rec.itertuples():
        f = tlog / f"{cell}__beta{btag(beta)}__rep{int(r.sim_rep)}.csv.gz"
        if f.exists():
            n1, n2 = gen_counts(pd.read_csv(f, usecols=["target_generation"]))
            method = "log"
        elif int(r.final_size) <= int(r.n_seeds):
            n1, n2, method = 0, 0, "record"      # nobody was infected
        else:
            return None
        out.append({"sim_rep": int(r.sim_rep), "n_gen1": n1, "n_gen2": n2,
                    "method": method, "final_size_recorded": int(r.final_size),
                    "final_size_replay": np.nan, "exact": True})
    return out


def backfill_from_logs(out_dir: Path, cell: str, betas: list[float]) -> dict:
    """Write side files for every beta of one cell whose logs are complete."""
    done = skipped = present = 0
    for b in betas:
        if side_path(out_dir, cell, b).exists():
            present += 1
            continue
        recs = from_logs(out_dir, cell, b)
        if recs is None:
            skipped += 1
            continue
        write_side(out_dir, cell, b, recs)
        done += 1
    return {"cell": cell, "status": "ok", "written": done, "no_logs": skipped,
            "already": present}


def load_side_files(out_dir: Path) -> pd.DataFrame:
    files = sorted((Path(out_dir) / "gen_counts").glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=SIDE_COLUMNS)
    return pd.concat([pd.read_csv(f, dtype={"beta_tag": str}) for f in files],
                     ignore_index=True)


def pooled_r0(n1: np.ndarray, n2: np.ndarray) -> tuple[float, float]:
    """Pooled ratio sum(n2)/sum(n1) and its delta-method standard error."""
    n1, n2 = np.asarray(n1, float), np.asarray(n2, float)
    s1 = n1.sum()
    if s1 <= 0:
        return float("nan"), float("nan")
    r = n2.sum() / s1
    se = float(np.sqrt(((n2 - r * n1) ** 2).sum()) / s1) if n1.size > 1 else float("nan")
    return float(r), se


def attach(runs: pd.DataFrame, out_dirs) -> pd.DataFrame:
    """Add ``n_gen1``, ``n_gen2`` and ``r0_gen`` to a runs table.

    Runs that recorded the counts themselves keep them; the rest are filled from
    the side files in each of ``out_dirs``. Runs with neither stay NaN.
    """
    side = pd.concat([load_side_files(d) for d in out_dirs], ignore_index=True)
    key = (runs["cell"] + "|" + runs["beta"].map(btag) + "|"
           + runs["sim_rep"].astype(int).astype(str))
    for c in ("n_gen1", "n_gen2"):
        if c not in runs:
            runs[c] = np.nan
    if len(side):
        skey = (side["cell"] + "|" + side["beta_tag"].astype(str).str.zfill(8) + "|"
                + side["sim_rep"].astype(int).astype(str))
        s = side.set_index(skey)[["n_gen1", "n_gen2"]]
        s = s[~s.index.duplicated(keep="last")]
        for c in ("n_gen1", "n_gen2"):
            runs[c] = runs[c].fillna(key.map(s[c]))
    for c in ("n_gen1", "n_gen2"):
        runs[c] = pd.to_numeric(runs[c], errors="coerce").astype(float)
    n1 = runs["n_gen1"].where(runs["n_gen1"] > 0)       # 0 -> NaN, no 0/0
    runs["r0_gen"] = runs["n_gen2"] / n1
    return runs


def r0_points(d: pd.DataFrame, complete_only: bool = True) -> pd.DataFrame:
    """R0 at each beta of a runs table: pooled n_gen2 / n_gen1 over its runs.

    With ``complete_only`` a beta is left out unless every one of its runs has
    generation counts, so a partly backfilled beta never stands in for the whole.
    """
    rows = []
    for b, g in d.groupby("beta"):
        ok = g["n_gen1"].notna() & g["n_gen2"].notna()
        if not ok.any() or (complete_only and not ok.all()):
            continue
        r, se = pooled_r0(g.loc[ok, "n_gen1"], g.loc[ok, "n_gen2"])
        if np.isfinite(r):
            rows.append((float(b), r, se, int(ok.sum())))
    return pd.DataFrame(rows, columns=["beta", "r0", "sem", "n_runs"])


# ---------------------------------------------------------------------------
# The beta -> R0 curve fitted to those measurements
#
# Wherever the analysis reads something "at R0 = 2" (or any other target), the
# beta it reads at comes from this curve, fitted per variant to the R0 measured
# in the simulations, never from the R0 a beta was planned to give. The form is
# the data-driven-networks paper's tau -> R0 fit (paper_figs_no_lockdown1,
# band_log_fit): R0 - 1 = c + a log1p(b beta), over the betas whose measured R0
# lies in [FIT_R0_MIN, FIT_R0_MAX). Against the Hill curve fitted over the whole
# grid it removes a bias of 0.05-0.15 in R0 around R0 = 2 (checked on the dense
# grid), and its scatter there is that of a single measured point.
# ---------------------------------------------------------------------------

FIT_R0_MIN, FIT_R0_MAX = 1.0, 5.2


def r0_curve(beta, a: float, b: float, c: float) -> np.ndarray:
    """R0 at ``beta`` on the fitted curve, R0 - 1 = c + a log1p(b beta), floored at 1."""
    x = np.asarray(beta, dtype=float)
    return 1.0 + np.maximum(c + a * np.log1p(b * x), 0.0)


class BetaR0Fit:
    """One variant's fitted beta -> R0 curve. It is used only over the betas it
    was fitted on: outside them ``r0`` is NaN and ``beta_at`` finds nothing."""

    def __init__(self, params, beta_lo: float, beta_hi: float, rms: float, n_points: int):
        self.params = tuple(float(p) for p in params)
        self.beta_lo, self.beta_hi = float(beta_lo), float(beta_hi)
        self.rms, self.n_points = float(rms), int(n_points)

    def r0(self, beta) -> np.ndarray:
        x = np.asarray(beta, dtype=float)
        inside = (x >= self.beta_lo * (1 - 1e-9)) & (x <= self.beta_hi * (1 + 1e-9))
        return np.where(inside, r0_curve(x, *self.params), np.nan)

    def beta_at(self, target: float) -> float:
        """The beta at which the curve reaches ``target``, or NaN if it does not
        within the fitted betas."""
        from scipy.optimize import brentq
        lo, hi = self.beta_lo, self.beta_hi
        f = lambda x: float(r0_curve(x, *self.params)) - target       # noqa: E731
        if not (f(lo) < 0 < f(hi)):
            return float("nan")
        return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-10))


def fit_beta_r0(beta, r0, through=None, sem=None) -> BetaR0Fit | None:
    """Fit the beta -> R0 curve to measured (beta, R0) points; None if fewer than
    four fall in the fit window or the fit fails.

    ``sem`` (standard errors of the points) weights the fit by precision. It is
    used where the points differ greatly in precision: the static arms, whose R0
    near 2 was also measured from thousands of shortened epidemics per rate
    (thesis_chapter/r0_precise.py) beside the sweep's 100 epidemics per rate.
    Without it every point counts equally, as in the fits that planned the sweep.

    ``through=(beta*, R0*)`` instead constrains the curve to pass through a point
    (two free parameters, a and b; c follows from the constraint).
    """
    from scipy.optimize import curve_fit
    beta, r0 = np.asarray(beta, dtype=float), np.asarray(r0, dtype=float)
    m = np.isfinite(beta) & np.isfinite(r0) & (r0 >= FIT_R0_MIN) & (r0 < FIT_R0_MAX)
    if m.sum() < 4:
        return None
    b, y = beta[m], r0[m]
    kw = {}
    if sem is not None:
        sd = np.asarray(sem, dtype=float)[m]
        ok = np.isfinite(sd) & (sd > 0)
        sd = np.where(ok, sd, np.nanmedian(sd[ok]) if ok.any() else 1.0)
        kw = {"sigma": sd, "absolute_sigma": True}
    try:
        if through is None:
            p, _ = curve_fit(r0_curve, b, y, p0=[1.0, 1.0 / np.median(b), 0.0],
                             bounds=([0.0, 0.0, -np.inf], [np.inf, np.inf, np.inf]),
                             maxfev=100_000, **kw)
        else:
            bs, rs = float(through[0]), float(through[1])
            c_of = lambda a_, b_: (rs - 1.0) - a_ * np.log1p(b_ * bs)       # noqa: E731
            f = lambda x, a_, b_: r0_curve(x, a_, b_, c_of(a_, b_))         # noqa: E731
            q, _ = curve_fit(f, b, y, p0=[1.0, 1.0 / np.median(b)],
                             bounds=([0.0, 0.0], [np.inf, np.inf]), maxfev=100_000, **kw)
            p = [q[0], q[1], c_of(q[0], q[1])]
    except (RuntimeError, ValueError):
        return None
    rms = float(np.sqrt(np.mean((r0_curve(b, *p) - y) ** 2)))
    fit = BetaR0Fit(p, b.min(), b.max(), rms, int(m.sum()))
    fit.through = None if through is None else (float(through[0]), float(through[1]))
    fit.weighted = sem is not None
    return fit


# ---------------------------------------------------------------------------
# R0 at a rate from its neighbours, without the curve's form
# ---------------------------------------------------------------------------

LOCAL_LO, LOCAL_HI = 0.75, 1.3      # the window, as multiples of the reference R0 at the rate


def local_r0(beta, r0, sem, ref, at_beta, at_ref, lo=LOCAL_LO, hi=LOCAL_HI, min_pts=5, deg=1):
    """R0 at ``at_beta`` estimated from the measured points around it: a
    polynomial in ln(beta) (a straight line by default), fitted by least squares
    weighted by precision to the points whose reference R0 ``ref`` lies between
    ``lo`` and ``hi`` times the reference R0 there, ``at_ref``. The reference
    (the fitted curve) only chooses which points are near; the estimate does not
    depend on its form. Returns {"R0", "se", "n", "slope", "chi2", "dof"} or None.
    """
    beta, r0, sem, ref = (np.asarray(x, dtype=float) for x in (beta, r0, sem, ref))
    m = (np.isfinite(beta) & np.isfinite(r0) & np.isfinite(sem) & (sem > 0) & np.isfinite(ref)
         & (ref >= lo * at_ref) & (ref <= hi * at_ref))
    if m.sum() < max(min_pts, deg + 2) or np.ptp(beta[m]) <= 0:
        return None
    x, y, sd = np.log(beta[m] / at_beta), r0[m], sem[m]
    X = np.vander(x, deg + 1, increasing=True)
    W = 1.0 / sd ** 2
    A = X.T @ (X * W[:, None])
    try:
        cov = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return None
    b = cov @ (X.T @ (W * y))
    res = (y - X @ b) / sd
    return {"R0": float(b[0]), "se": float(np.sqrt(cov[0, 0])), "n": int(m.sum()), "slope": float(b[1]),
            "chi2": float(res @ res), "dof": int(m.sum() - deg - 1)}


def _pava(y, w):
    """Weighted isotonic (non-decreasing) regression by pooling adjacent violators."""
    v, wt, n = list(map(float, y)), list(map(float, w)), [1] * len(y)
    i = 0
    while i < len(v) - 1:
        if v[i] > v[i + 1] + 1e-15:
            tot = wt[i] + wt[i + 1]
            v[i] = (v[i] * wt[i] + v[i + 1] * wt[i + 1]) / tot
            wt[i] = tot; n[i] += n[i + 1]
            del v[i + 1], wt[i + 1], n[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.repeat(v, n)


class LocalR0:
    """The local estimate of R0 (``local_r0``) at every measured rate of one
    variant, made non-decreasing in the rate, and interpolated in ln(beta)
    between rates. This, not the fitted curve, is the R0 a simulated rate is
    placed at in figures and when an outcome is read at some other R0."""

    def __init__(self, beta, r0, sem, ref_fit: BetaR0Fit):
        beta, r0, sem = (np.asarray(x, dtype=float) for x in (beta, r0, sem))
        ok = np.isfinite(beta) & np.isfinite(r0) & np.isfinite(sem) & (sem > 0)
        beta, r0, sem = beta[ok], r0[ok], sem[ok]
        ref = ref_fit.r0(beta)
        at = np.unique(beta[np.isfinite(ref)])
        rows = []
        for b in at:
            e = local_r0(beta, r0, sem, ref, b, float(ref_fit.r0([b])[0]))
            if e is not None:
                rows.append((b, e["R0"], e["se"], e["n"]))
        t = np.array(rows) if rows else np.zeros((0, 4))
        self.beta, self.raw, self.se, self.n = t[:, 0], t[:, 1], t[:, 2], t[:, 3]
        self.iso = _pava(self.raw, 1.0 / self.se ** 2) if len(t) else self.raw
        self.beta_lo = float(self.beta.min()) if len(t) else float("nan")
        self.beta_hi = float(self.beta.max()) if len(t) else float("nan")

    def r0(self, beta) -> np.ndarray:
        x = np.atleast_1d(np.asarray(beta, dtype=float))
        if not len(self.beta):
            return np.full(x.shape, np.nan)
        inside = (x >= self.beta_lo * (1 - 1e-9)) & (x <= self.beta_hi * (1 + 1e-9))
        y = np.interp(np.log(np.clip(x, 1e-300, None)), np.log(self.beta), self.iso)
        return np.where(inside, y, np.nan)

    def beta_at(self, target: float) -> float:
        """The lowest rate at which the estimate reaches ``target`` (NaN if it does not)."""
        if not len(self.beta) or not (self.iso[0] <= target <= self.iso[-1]):
            return float("nan")
        x = self.iso + 1e-9 * np.arange(len(self.iso))        # strictly increasing for the inverse
        return float(np.exp(np.interp(target, x, np.log(self.beta))))
