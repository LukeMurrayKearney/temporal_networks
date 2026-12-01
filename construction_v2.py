"""Corrected constructions: households, few-times-week contacts, and pairing in every layer.

Written December 2026.  Nothing in ``network.py`` or ``temporal.py`` is changed, so the
constructions behind ``seir_sweep/outputs`` and ``seir_sweep/outputs_structure`` stay exactly as
they were and those results can still be rebuilt from their seeds.  The sweeps use what is here
when ``seir_sweep/config.py`` has ``CONSTRUCTION == "v2"``.

1.  Households
    ----------
    The compositions used until now (``analyse households/hh_egos/uk_reconnect_hh_ages.json``)
    list a participant's co-residents and leave out the participant, and a participant who lives
    alone has none.  A household copied from one is therefore a surveyed household with one
    member missing.  They were also drawn as a sample of people meets them, in proportion to
    their size.

    Here a household is the participant together with the co-residents they list, kept when the
    number listed agrees with the household size the participant reports (95.8% of
    participants).  Whole households are drawn, independently, with a weight that starts at the
    reciprocal of household size (a sample of people meets a household in proportion to its size)
    and is calibrated so that, in expectation,

    * the distribution of household size is the one the participants report, per household
      (every participant with a reported size counts, also those whose list is incomplete), and
    * the people in the households have the UK age structure of ``network.AGE_CUMULATIVE``,
      the structure the no-household arms have.

    The calibrated weights are the closest to the reciprocal of size, in Kullback-Leibler
    divergence, that meet both conditions (``calibrate_weights``).  No top-up individuals are
    needed, and a population has exactly the number of people requested.

    Ages are grouped as the contact data group them (5 is in 5-11).  ``network._bin_age`` puts
    the eight boundary ages (5, 12, 18, 30, ...) in the younger group.

2.  Few-times-week contacts
    -----------------------
    In ``temporal.TemporalContacts`` each few-times-week stub has a panel of three or four
    people and, on a day, meets ONE of them with probability p ~ U(1/7, 3/7): 2/7 of a contact
    a day for each stub, and as many again received from the panels a person sits in.  A person
    with c stubs so makes 4c/7 contacts a day where the survey, a diary of one day, records c.

    Here each stub still has a panel of three or four (equal probability), and each relationship
    in it is active on a day with its own probability p ~ U(1/7, 3/7), independently: on average
    3.5 x 2/7 = 1 contact a day for each stub.  The panels are reciprocal.  A panel place of a
    person of age a for a person of age b is paired with a panel place of a person of age b for
    a person of age a (same duration), as the stubs of the other layers are paired, so that a
    relationship fills one place in the panel of each of the two people.  A person with c stubs
    then makes c few-times-week contacts a day on average, and the population makes the number
    the survey records, less the places that find no partner.

3.  Pairing, in every layer
    ----------------------
    Reported contact between two age groups does not balance: people of age a report a
    different total of contacts with people of age b than those report with them.  The original
    construction treats the difference in two ways.  The everyday layer and the single layer of
    the static arms scale the smaller direction up to the larger (``temporal._finalize_stubs``),
    which realises about 118% of the survey's contacts; the one-time layer pairs what it has and
    discards the surplus of the larger direction every day, which realises about 82%.

    Here every layer does the same thing: before pairing, the counts of the two directions are
    both scaled to their mean, with stochastic rounding and never raising a zero
    (``balance_to_mean``).  Neither direction's surplus is discarded and none is invented, so a
    layer realises the survey's total, less the few stubs that find no partner.  The match is
    for the population as a whole: an age group that reports more contact with another than the
    other reports with it ends with fewer contacts than it reported, and the other with more.
    This applies to the everyday layer, the one-time layer (each day), the few-times-week
    panel places and the static arms' single layer.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from network import (
    AGE_CUMULATIVE, CommunityLayer, Household, N_AGE, Node, Population, _AGE_BIN_EDGES,
)
from temporal import (
    N_DUR, TemporalContacts, _match_between_dur, _match_within_dur, nb_raw_sampler,
)
from gillespie_seir import DURATION_WEIGHTS

HERE = Path(__file__).resolve().parent
HOUSEHOLDS_FILE = HERE / "seir_sweep" / "households_v2.json"
RECONNECT_RAW = HERE.parent / "network speed" / "make_egos" / "uk_reconnect"

N_SIZE_BINS = 8                      # reported household sizes 1..7 and "8+"
P_ACTIVE_LOW, P_ACTIVE_HIGH = 1.0 / 7.0, 3.0 / 7.0
PANEL_SIZES = (3, 4)                 # equal probability


# ---------------------------------------------------------------------------
# 1. Households
# ---------------------------------------------------------------------------

def age_group(age) -> int:
    """Age group 0..8 of an age in years: 0-4, 5-11, 12-17, 18-29, 30-39, ..., 60-69, 70+."""
    return int(np.searchsorted(_AGE_BIN_EDGES, float(age), side="right"))


def uk_age_structure() -> np.ndarray:
    """Share of the UK population in each of the nine age groups (``network.AGE_CUMULATIVE``)."""
    return np.diff(np.concatenate(([0.0], AGE_CUMULATIVE)))


def reconnect_households(raw_dir: Path = RECONNECT_RAW) -> dict:
    """Complete households of UK Reconnect, and the household sizes its participants report.

    ``members[i]`` is the age groups of one participant's household, the participant first.  A
    participant is kept when the number of co-residents listed is the reported size less one
    (for "8+": at least seven).  ``reported_size_counts[k-1]`` is the number of participants, of
    all those with a reported size, who report size k (the last bin is "8+").
    """
    import pandas as pd

    hc = pd.read_csv(raw_dir / "reconnect_hh_common.csv")
    hx = pd.read_csv(raw_dir / "reconnect_hh_extra.csv")
    pc = pd.read_csv(raw_dir / "reconnect_participant_common.csv")
    if not (hc["hh_id"].is_unique and hx["hh_id"].is_unique and pc["hh_id"].is_unique):
        raise ValueError("expected one row per household in each Reconnect table")
    age_cols = sorted((c for c in hx.columns if c.startswith("hh_age_")),
                      key=lambda c: int(c.rsplit("_", 1)[1]))
    d = pc.merge(hc, on="hh_id", how="left").merge(hx, on="hh_id", how="left")
    n_participants = len(d)
    d = d[d["hh_size"].notna() & d["part_age_exact"].notna()].copy()

    text = d["hh_size"].astype(str)
    open_ended = text.str.contains("+", regex=False).to_numpy()
    reported = text.str.extract(r"(\d+)")[0].astype(int).to_numpy()
    others = [[age_group(v) for v in row if not np.isnan(v)]
              for row in d[age_cols].to_numpy(dtype=float)]
    n_listed = np.array([len(o) for o in others])
    complete = np.where(open_ended, n_listed + 1 >= reported, n_listed + 1 == reported)
    ego = [age_group(a) for a in d["part_age_exact"]]

    members = [[e] + o for e, o, ok in zip(ego, others, complete) if ok]
    reported_counts = np.bincount(np.minimum(reported, N_SIZE_BINS),
                                  minlength=N_SIZE_BINS + 1)[1:]
    return {
        "survey": "UK Reconnect",
        "n_participants": int(n_participants),
        "n_with_reported_size": int(len(d)),
        "n_complete": int(len(members)),
        "members": members,
        "reported_size_counts": [int(x) for x in reported_counts],
    }


def household_size_target(reported_size_counts) -> np.ndarray:
    """Per-household distribution of size from per-participant counts: weight 1/size."""
    counts = np.asarray(reported_size_counts, dtype=float)
    per_hh = counts / np.arange(1, len(counts) + 1)
    return per_hh / per_hh.sum()


def _design(members):
    size = np.array([len(m) for m in members], dtype=np.int64)
    counts = np.zeros((len(members), N_AGE))
    for i, m in enumerate(members):
        for a in m:
            counts[i, a] += 1
    sbin = np.minimum(size, N_SIZE_BINS) - 1
    return size, counts, sbin


def calibrate_weights(members, size_target, age_target, tol: float = 1e-11,
                      max_iter: int = 200) -> tuple[np.ndarray, dict]:
    """Household weights that give the target size distribution and the target age structure.

    ``w_i = (1 / size_i) exp(x_i . lam)``, where ``x_i`` holds, for household i, its number of
    members in each age group less ``size_i`` times that group's target share, and an indicator
    of its size bin less that bin's target share.  ``sum_i w_i x_i = 0`` states both targets,
    and it is the gradient of the convex function ``sum_i (1 / size_i) exp(x_i . lam)``, which
    is minimised here by Newton's method with step halving.  Among all weights that meet the
    targets these are the closest to ``1 / size`` in Kullback-Leibler divergence.
    """
    size, counts, sbin = _design(members)
    size_target = np.asarray(size_target, dtype=float)
    age_target = np.asarray(age_target, dtype=float)
    x_age = counts - size[:, None] * age_target[None, :]
    x_size = (sbin[:, None] == np.arange(N_SIZE_BINS)[None, :]).astype(float) - size_target[None, :]
    # each block sums to zero along a row, so one column of each is redundant
    X = np.hstack([x_age[:, :-1], x_size[:, :-1]])
    base = 1.0 / size

    def value(lam):
        return float((base * np.exp(X @ lam)).sum())

    lam = np.zeros(X.shape[1])
    f = value(lam)
    converged = False
    for it in range(max_iter):
        w = base * np.exp(X @ lam)
        grad = X.T @ w
        if np.abs(grad).max() / w.sum() < tol:
            converged = True
            break
        hess = (X * w[:, None]).T @ X
        step = np.linalg.solve(hess, -grad)
        t = 1.0
        while True:
            new = value(lam + t * step)
            if np.isfinite(new) and new <= f + 1e-4 * t * float(grad @ step):
                break
            t *= 0.5
            if t < 1e-12:
                raise RuntimeError("calibration: line search failed")
        lam, f = lam + t * step, new
    if not converged:
        raise RuntimeError("calibration did not converge: are the targets attainable?")

    w = base * np.exp(X @ lam)
    w = w / w.sum()
    got_size = np.array([w[sbin == k].sum() for k in range(N_SIZE_BINS)])
    got_age = (w[:, None] * counts).sum(axis=0)
    got_age = got_age / got_age.sum()
    b = base / base.sum()
    info = {
        "iterations": int(it),
        "max_abs_error_size": float(np.abs(got_size - size_target).max()),
        "max_abs_error_age": float(np.abs(got_age - age_target).max()),
        "effective_sample": float(1.0 / (w ** 2).sum()),
        "effective_sample_base": float(1.0 / (b ** 2).sum()),
        "max_over_median_ratio_to_base": float((w / b).max() / np.median(w / b)),
        "min_over_median_ratio_to_base": float((w / b).min() / np.median(w / b)),
        "kl_from_base": float((w * np.log(w / b)).sum()),
        "mean_household_size": float((w * size).sum()),
    }
    return w, info


def prepare_households(raw_dir: Path = RECONNECT_RAW, out: Path = HOUSEHOLDS_FILE) -> dict:
    """Build the household file the sweeps read (run where the raw survey files are)."""
    hh = reconnect_households(raw_dir)
    hh["size_target"] = [float(x) for x in household_size_target(hh["reported_size_counts"])]
    hh["age_target"] = [float(x) for x in uk_age_structure()]
    w, info = calibrate_weights(hh["members"], hh["size_target"], hh["age_target"])
    hh["weights"] = [float(x) for x in w]
    hh["calibration"] = info
    out.write_text(json.dumps(hh))
    return hh


_HOUSEHOLDS = None


def load_households(path: Path = HOUSEHOLDS_FILE) -> dict:
    global _HOUSEHOLDS
    if _HOUSEHOLDS is None or _HOUSEHOLDS.get("_path") != str(path):
        hh = json.loads(Path(path).read_text())
        hh["_path"] = str(path)
        hh["_size"] = np.array([len(m) for m in hh["members"]], dtype=np.int64)
        cum = np.cumsum(np.asarray(hh["weights"], dtype=float))
        hh["_cum"] = cum / cum[-1]
        _HOUSEHOLDS = hh
    return _HOUSEHOLDS


def build_population(n_nodes: int, rng: np.random.Generator, households: dict | None = None):
    """A population of exactly ``n_nodes`` people in whole recorded households.

    Households are drawn independently with probability proportional to their calibrated
    weight.  A household that does not fit in the places that remain is drawn again, which
    touches only the last few of some forty thousand.  Returns what
    ``seir_comparison_common.build_population`` returns:
    ``(pop, nodes_by_age, hh_by_node, household_sizes, household_edges)``.
    """
    hh = load_households() if households is None else households
    members, size, cum = hh["members"], hh["_size"], hh["_cum"]
    mean_size = float(hh["calibration"]["mean_household_size"])

    chosen: list[int] = []
    total = 0
    while total < n_nodes:
        k = int((n_nodes - total) / mean_size * 1.02) + 64
        for t in np.searchsorted(cum, rng.random(k), side="right"):
            s = int(size[t])
            if total + s > n_nodes:
                continue
            chosen.append(int(t))
            total += s
            if total == n_nodes:
                break

    nodes: dict[int, Node] = {}
    hhs: list[Household] = []
    nid = 0
    for h_id, t in enumerate(chosen):
        mem = []
        for a in members[t]:
            node = Node(node_id=nid, age=int(a), household_id=h_id)
            nodes[nid] = node
            mem.append(node)
            nid += 1
        hhs.append(Household(hh_id=h_id, members=mem))
    pop = Population(households=hhs, nodes=nodes,
                     layers={"community": CommunityLayer(name="community", edges=[])})

    nodes_by_age: dict[int, list[int]] = {a: [] for a in range(N_AGE)}
    for i, node in pop.nodes.items():
        nodes_by_age[node.age].append(i)
    hh_by_node = {m.node_id: h.hh_id for h in pop.households for m in h.members}
    household_sizes = {h.hh_id: h.size for h in pop.households}
    household_edges = [e for h in pop.households for e in h.edges()]
    return pop, nodes_by_age, hh_by_node, household_sizes, household_edges


# ---------------------------------------------------------------------------
# 2. Few-times-week contacts
# ---------------------------------------------------------------------------

def _round_to(counts: np.ndarray, factor: float, rng: np.random.Generator) -> np.ndarray:
    """``counts * factor`` rounded up with probability equal to the fractional part."""
    z = counts.astype(np.float64) * factor
    low = np.floor(z)
    return (low + (rng.random(len(z)) < (z - low))).astype(np.int64)


def balance_to_mean(counts: dict, n_age: int, rng: np.random.Generator) -> dict:
    """Scale the two directions of every pair of different age groups to their mean.

    ``counts[(a, b, d)]`` holds, for each person of age group a, a number of stubs for contacts
    of age b and duration d.  For a != b the totals of ``(a, b, d)`` and ``(b, a, d)`` are both
    brought to their mean by scaling each person's count and rounding it up with probability
    equal to the fractional part, so a zero stays zero and the expected total is the mean.  A
    pair of which one direction has no stub at all is left alone (it cannot be paired).
    """
    out = dict(counts)
    for a in range(n_age):
        for b in range(a + 1, n_age):
            for d in range(N_DUR):
                x, y = out.get((a, b, d)), out.get((b, a, d))
                if x is None or y is None:
                    continue
                nx, ny = int(x.sum()), int(y.sum())
                if nx == 0 or ny == 0 or nx == ny:
                    continue
                target = 0.5 * (nx + ny)
                out[(a, b, d)] = _round_to(x, target / nx, rng)
                out[(b, a, d)] = _round_to(y, target / ny, rng)
    return out


def pair_stubs(counts: dict, nodes_by_age: dict, hh_by_node: dict, rng: np.random.Generator,
               existing: set | None = None) -> list[tuple[int, int, int]]:
    """Pair stubs into ``(u, v, duration)`` contacts.

    A stub of a person of age a for age b and duration d is paired with a stub of a person of
    age b for age a and the same duration (``temporal._match_between_dur`` and
    ``_match_within_dur``, the pairing of the original construction).  A person is not paired
    with themself, with a member of their own household, or with anyone in ``existing``, to
    which the new pairs are added, so no pair occurs twice.
    """
    n_age = len(nodes_by_age)
    ids = {a: np.asarray(nodes_by_age.get(a, []), dtype=np.int64) for a in range(n_age)}
    existing = set() if existing is None else existing

    def pool(a, b, d):
        c = counts.get((a, b, d))
        if c is None or not c.any():
            return np.zeros(0, dtype=np.int64)
        return np.repeat(ids[a], c)

    edges: list[tuple[int, int, int]] = []
    for a in range(n_age):
        for b in range(a, n_age):
            for d in range(N_DUR):
                if a == b:
                    p = pool(a, a, d)
                    if len(p) >= 2:
                        edges.extend(_match_within_dur(p, d, rng, existing, hh_by_node))
                else:
                    pa, pb = pool(a, b, d), pool(b, a, d)
                    if len(pa) and len(pb):
                        edges.extend(_match_between_dur(pa, pb, d, rng, existing, hh_by_node))
    return edges


def build_everyday_edges(params_everyday, nodes_by_age: dict, hh_by_node: dict,
                         household_edges, rng: np.random.Generator,
                         raw_sampler=nb_raw_sampler) -> list[tuple[int, int, int]]:
    """Everyday contacts ``(u, v, duration)``: drawn once, balanced to the mean, paired once.

    The counterpart of ``seir_comparison_common.build_everyday_edges_ud``, which scales the
    smaller direction up to the larger.  As there, a pair that shares a household is excluded.
    """
    existing = {(min(u, v), max(u, v)) for u, v in household_edges}
    raw = {k: np.asarray(c, dtype=np.int64) for k, c in raw_sampler(params_everyday, nodes_by_age, rng).items()}
    counts = balance_to_mean(raw, len(nodes_by_age), rng)
    return pair_stubs(counts, nodes_by_age, hh_by_node, rng, existing)


def build_static_community_edges(params_summed, nodes_by_age: dict, hh_by_node: dict,
                                 household_edges, rng: np.random.Generator,
                                 raw_sampler=nb_raw_sampler) -> list[tuple[int, int, float]]:
    """The static arms' single layer ``(u, v, weight)``, balanced to the mean.

    The counterpart of ``seir_comparison_common.build_static_community_edges``.
    """
    edges = build_everyday_edges(params_summed, nodes_by_age, hh_by_node, household_edges,
                                 rng, raw_sampler=raw_sampler)
    return [(u, v, DURATION_WEIGHTS[d]) for u, v, d in edges]


def panel_places(raw: dict, n_age: int, rng: np.random.Generator) -> dict:
    """Panel places of each person for each (own age, contact age, duration).

    Each stub has a panel of three or four places with equal probability.  The places of the
    two directions of each pair of age groups are then scaled to their mean.
    """
    places = {}
    for key in sorted(raw):
        c = np.asarray(raw[key], dtype=np.int64)
        places[key] = PANEL_SIZES[0] * c + rng.binomial(c, 0.5) * (PANEL_SIZES[1] - PANEL_SIZES[0])
    return balance_to_mean(places, n_age, rng)


def pair_relationships(places: dict, nodes_by_age: dict, hh_by_node: dict,
                       rng: np.random.Generator) -> dict:
    """Pair panel places into relationships: ``{"u", "v", "dur", "p"}`` arrays, one per pair."""
    edges = pair_stubs(places, nodes_by_age, hh_by_node, rng)
    n = len(edges)
    arr = np.asarray(edges, dtype=np.int64).reshape(n, 3)
    return {
        "u": arr[:, 0].copy(), "v": arr[:, 1].copy(), "dur": arr[:, 2].copy(),
        "p": rng.uniform(P_ACTIVE_LOW, P_ACTIVE_HIGH, size=n),
        "n_places": int(sum(int(c.sum()) for c in places.values())),
    }


class TemporalContactsV2(TemporalContacts):
    """``TemporalContacts`` with reciprocal few-times-week panels and a balanced one-time layer.

    ``ftw_panels`` holds the relationships as arrays (``u``, ``v``, ``dur``, ``p``), not the
    per-person panel lists of the parent class.  Each day's one-time counts are drawn exactly as
    in the parent (fresh, or from the persistent rates with the configured noise) and are then
    balanced to the mean before they are paired.  The everyday contacts are handed in, as in the
    parent: build them with ``build_everyday_edges``.
    """

    @staticmethod
    def _build_ftw_panels(params_f, nodes_by_age, hh_by_node, rng, raw_sampler=nb_raw_sampler):
        raw = raw_sampler(params_f, nodes_by_age, rng)
        places = panel_places(raw, len(nodes_by_age), rng)
        rel = pair_relationships(places, nodes_by_age, hh_by_node, rng)
        rel["n_stubs"] = int(sum(int(np.asarray(c).sum()) for c in raw.values()))
        return rel

    def _resample_one_time(self):
        if self.one_time_rates is not None:
            raw = self._one_time_daily_counts()
        else:
            raw = self.raw_sampler(self.nb_params[2], self.nodes_by_age, self.rng)
        raw = {k: np.asarray(c, dtype=np.int64) for k, c in raw.items()}
        counts = balance_to_mean(raw, len(self.nodes_by_age), self.rng)
        # a fresh set each day: one-time contacts do not accumulate
        edges = pair_stubs(counts, self.nodes_by_age, self.hh_by_node, self.rng, existing=set())
        return [(u, v, d, "one_time") for u, v, d in edges]

    def _sample_ftw_day(self):
        rel = self.ftw_panels
        on = self.rng.random(len(rel["p"])) < rel["p"]
        return [(u, v, d, "few_times_week")
                for u, v, d in zip(rel["u"][on].tolist(), rel["v"][on].tolist(),
                                   rel["dur"][on].tolist())]

    @property
    def n_ftw_panels(self) -> int:
        """Number of few-times-week relationships (pairs of people)."""
        return int(len(self.ftw_panels["p"]))

    def ftw_relationship_degree(self, n_nodes: int) -> np.ndarray:
        """Number of few-times-week relationships of each person."""
        rel = self.ftw_panels
        return (np.bincount(rel["u"], minlength=n_nodes)
                + np.bincount(rel["v"], minlength=n_nodes))

    def ftw_expected_daily_degree(self, n_nodes: int) -> np.ndarray:
        """Expected number of few-times-week contacts of each person on a day."""
        rel = self.ftw_panels
        return (np.bincount(rel["u"], weights=rel["p"], minlength=n_nodes)
                + np.bincount(rel["v"], weights=rel["p"], minlength=n_nodes))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prepare", action="store_true",
                    help="build seir_sweep/households_v2.json from the raw Reconnect files")
    args = ap.parse_args()
    if args.prepare:
        h = prepare_households()
        print(f"participants {h['n_participants']}, with a reported size "
              f"{h['n_with_reported_size']}, complete households {h['n_complete']}")
        print("size target (per household):", np.round(100 * np.array(h["size_target"]), 2))
        print("calibration:", json.dumps(h["calibration"], indent=1))
        print("wrote", HOUSEHOLDS_FILE)
