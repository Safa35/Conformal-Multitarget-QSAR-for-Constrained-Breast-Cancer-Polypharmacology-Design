"""A representation-agnostic NSGA-II.

The same engine drives two very different search spaces in this study --
binary feature-subset vectors and molecular graphs -- so the individual type
is opaque to the algorithm. The caller supplies

    evaluate(list_of_individuals) -> (F, G)
        F : (n, n_obj) objective matrix, MINIMIZATION convention
        G : (n,) constraint violation, 0 means feasible

    variate(parents, rng) -> list_of_children

Constraint handling follows Deb's constrained-domination rule: a feasible
individual always dominates an infeasible one, and two infeasible individuals
are compared by the magnitude of their violation. This is what lets the
applicability-domain requirement act as a hard feasibility rule rather than
as another objective to be traded away.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


# --------------------------------------------------------------------------
def fast_non_dominated_sort(F: np.ndarray, G: np.ndarray | None = None) -> list[np.ndarray]:
    """Partition indices into successive non-dominated fronts."""
    n = len(F)
    G = np.zeros(n) if G is None else G
    dominates = np.zeros((n, n), dtype=bool)
    for i in range(n):
        fi, gi = F[i], G[i]
        # constrained domination
        feas_i = gi <= 0
        better_eq = (F <= fi).all(axis=1)
        strictly = (F < fi).any(axis=1)
        obj_dom = better_eq & strictly              # j dominates i on objectives
        feas = G <= 0
        j_dom_i = np.where(
            feas & feas_i, obj_dom,
            np.where(feas & ~feas_i, True,
                     np.where(~feas & ~feas_i, G < gi, False)))
        dominates[:, i] = j_dom_i
    n_dominated = dominates.sum(axis=0)
    fronts, remaining = [], np.ones(n, dtype=bool)
    while remaining.any():
        front = np.flatnonzero(remaining & (n_dominated == 0))
        if len(front) == 0:  # numerical safety net
            front = np.flatnonzero(remaining)
        fronts.append(front)
        remaining[front] = False
        n_dominated = n_dominated - dominates[front].sum(axis=0)
        n_dominated[front] = 10**9
    return fronts


def crowding_distance(F: np.ndarray) -> np.ndarray:
    """Deb's crowding distance within one front."""
    n, m = F.shape
    if n <= 2:
        return np.full(n, np.inf)
    d = np.zeros(n)
    for k in range(m):
        order = np.argsort(F[:, k])
        fk = F[order, k]
        d[order[0]] = d[order[-1]] = np.inf
        span = fk[-1] - fk[0]
        if span <= 0:
            continue
        d[order[1:-1]] += (fk[2:] - fk[:-2]) / span
    return d


def rank_and_crowding(F: np.ndarray, G: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    fronts = fast_non_dominated_sort(F, G)
    rank = np.zeros(len(F), dtype=int)
    crowd = np.zeros(len(F))
    for r, front in enumerate(fronts):
        rank[front] = r
        crowd[front] = crowding_distance(F[front])
    return rank, crowd


def tournament(rank: np.ndarray, crowd: np.ndarray, n: int, rng: np.random.Generator,
               k: int = 2) -> np.ndarray:
    """Binary tournament on (rank, -crowding)."""
    picks = np.empty(n, dtype=int)
    for i in range(n):
        cand = rng.integers(0, len(rank), size=k)
        best = cand[0]
        for c in cand[1:]:
            if rank[c] < rank[best] or (rank[c] == rank[best] and crowd[c] > crowd[best]):
                best = c
        picks[i] = best
    return picks


# --------------------------------------------------------------------------
@dataclass
class History:
    generation: list[int] = field(default_factory=list)
    hypervolume: list[float] = field(default_factory=list)
    n_feasible: list[int] = field(default_factory=list)
    best_objectives: list[list[float]] = field(default_factory=list)


def hypervolume_2d(F: np.ndarray, ref: np.ndarray) -> float:
    """Exact 2-D hypervolume (minimization) -- used for the feature-selection run."""
    P = F[(F <= ref).all(axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[np.argsort(P[:, 0])]
    hv, prev_y = 0.0, ref[1]
    keep = []
    best = np.inf
    for p in P:  # keep only non-dominated points
        if p[1] < best:
            keep.append(p)
            best = p[1]
    for p in keep:
        hv += (ref[0] - p[0]) * (prev_y - p[1])
        prev_y = p[1]
    return float(hv)


def hypervolume_mc(F: np.ndarray, ref: np.ndarray, n_samples: int = 200_000,
                   seed: int = 0) -> float:
    """Monte-Carlo hypervolume for >2 objectives (minimization, box [min, ref])."""
    P = F[(F <= ref).all(axis=1)]
    if len(P) == 0:
        return 0.0
    lo = P.min(axis=0)
    rng = np.random.default_rng(seed)
    pts = rng.uniform(lo, ref, size=(n_samples, len(ref)))
    covered = np.zeros(n_samples, dtype=bool)
    for p in P:
        covered |= (pts >= p).all(axis=1)
    box = float(np.prod(ref - lo))
    return box * covered.mean()


# --------------------------------------------------------------------------
def nsga2(
    init_population: list,
    evaluate: Callable[[list], tuple[np.ndarray, np.ndarray]],
    variate: Callable[[list, np.random.Generator], list],
    n_generations: int = 30,
    pop_size: int | None = None,
    ref_point: np.ndarray | None = None,
    seed: int = 42,
    verbose: bool = True,
    log_every: int = 1,
) -> dict:
    """Run NSGA-II; returns final population, objectives, fronts and history."""
    rng = np.random.default_rng(seed)
    pop = list(init_population)
    pop_size = pop_size or len(pop)
    F, G = evaluate(pop)
    hist = History()

    for gen in range(n_generations):
        rank, crowd = rank_and_crowding(F, G)
        parents_idx = tournament(rank, crowd, pop_size, rng)
        children = variate([pop[i] for i in parents_idx], rng)
        if children:
            Fc, Gc = evaluate(children)
            pop = pop + children
            F = np.vstack([F, Fc])
            G = np.concatenate([G, Gc])

        # environmental selection down to pop_size
        rank, crowd = rank_and_crowding(F, G)
        order = np.lexsort((-crowd, rank))[:pop_size]
        pop = [pop[i] for i in order]
        F, G = F[order], G[order]

        if ref_point is not None:
            feas = F[G <= 0]
            hv = (hypervolume_2d(feas, ref_point) if F.shape[1] == 2
                  else hypervolume_mc(feas, ref_point, seed=seed))
        else:
            hv = np.nan
        hist.generation.append(gen)
        hist.hypervolume.append(hv)
        hist.n_feasible.append(int((G <= 0).sum()))
        hist.best_objectives.append(F.min(axis=0).tolist())
        if verbose and (gen % log_every == 0 or gen == n_generations - 1):
            print(f"  gen {gen:3d}  hv={hv:.4f}  feasible={hist.n_feasible[-1]}/{len(pop)}  "
                  f"best={np.round(F.min(axis=0), 3).tolist()}", flush=True)

    rank, crowd = rank_and_crowding(F, G)
    return {"population": pop, "F": F, "G": G, "rank": rank,
            "crowding": crowd, "history": hist}
