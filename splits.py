"""Data-splitting strategies, from optimistic to prospective-like.

All splits are defined ONCE at the compound level and shared by every target
and every model, so single-task and multi-task models are always scored on
identical test compounds. Each split returns a three-way partition

    train  -- model fitting
    calib  -- conformal calibration only (never seen by the learner)
    test   -- held-out evaluation

Strategies
----------
random    reproduces the protocol of the original study; retained purely to
          quantify how much it inflates performance (analogue bias).
scaffold  deterministic Bemis-Murcko split: whole scaffold groups, largest
          first, go to train; the tail of rare scaffolds forms calib/test.
cluster   Taylor-Butina leader clustering on ECFP4/Tanimoto at a fixed cutoff;
          whole clusters are assigned, which breaks up analogue series more
          aggressively than scaffold splitting.
temporal  split on year of first publication -- the closest retrospective
          proxy for prospective use (Sheridan's time-split validation).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from features import ecfp_matrix, mols_from_smiles

RDLogger.DisableLog("rdApp.*")

from config import CLUSTER_SIM_CUTOFF, SEED, SPLIT_FRACTIONS

FRACS = SPLIT_FRACTIONS  # train, calib, test


# --------------------------------------------------------------------------
# vectorized Tanimoto over packed ECFP bit matrices
# --------------------------------------------------------------------------
def _fp_matrix(smiles: list[str]) -> np.ndarray:
    return ecfp_matrix(mols_from_smiles(smiles)).astype(np.float32)


def tanimoto_block(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Dense Tanimoto similarity between two binary fingerprint blocks."""
    inter = A @ B.T
    a = A.sum(axis=1)[:, None]
    b = B.sum(axis=1)[None, :]
    return inter / np.maximum(a + b - inter, 1e-9)


def max_tanimoto_to_set(A: np.ndarray, B: np.ndarray, exclude_self: np.ndarray | None = None,
                        chunk: int = 1024) -> np.ndarray:
    """Max Tanimoto of each row of A against the whole of B (chunked matmul)."""
    out = np.zeros(len(A), dtype=np.float32)
    for i in range(0, len(A), chunk):
        sl = slice(i, min(i + chunk, len(A)))
        sim = tanimoto_block(A[sl], B)
        if exclude_self is not None:
            # a compound that is itself in B must not match itself
            for r, gi in enumerate(np.arange(sl.start, sl.stop)):
                j = exclude_self[gi]
                if j >= 0:
                    sim[r, j] = -1.0
        out[sl] = sim.max(axis=1)
    return out


def _labels_from_groups(groups: list[list[int]], n: int, fracs=FRACS) -> np.ndarray:
    """Assign whole groups to train/calib/test, largest groups to train."""
    f_tr, f_ca, _ = fracs
    n_tr, n_ca = int(round(f_tr * n)), int(round(f_ca * n))
    lab = np.empty(n, dtype=object)
    filled = 0
    for g in sorted(groups, key=len, reverse=True):
        if filled < n_tr:
            part = "train"
        elif filled < n_tr + n_ca:
            part = "calib"
        else:
            part = "test"
        for i in g:
            lab[i] = part
        filled += len(g)
    return lab


def random_split(n: int, seed: int = 42, fracs=FRACS) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr, n_ca = int(round(fracs[0] * n)), int(round(fracs[1] * n))
    lab = np.empty(n, dtype=object)
    lab[idx[:n_tr]] = "train"
    lab[idx[n_tr:n_tr + n_ca]] = "calib"
    lab[idx[n_tr + n_ca:]] = "test"
    return lab


def murcko_scaffold(smiles: str, generic: bool = True) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    if generic:
        try:
            scaf = MurckoScaffold.MakeScaffoldGeneric(scaf)
        except Exception:
            pass
    return Chem.MolToSmiles(scaf)


def scaffold_split(smiles: list[str], fracs=FRACS) -> tuple[np.ndarray, pd.Series]:
    scaffolds = pd.Series([murcko_scaffold(s) for s in smiles])
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(scaffolds):
        groups[s].append(i)
    return _labels_from_groups(list(groups.values()), len(smiles), fracs), scaffolds


def sphere_exclusion(fp: np.ndarray, sim_cutoff: float = CLUSTER_SIM_CUTOFF, chunk: int = 4096) -> np.ndarray:
    """Sphere-exclusion (leader) clustering on Tanimoto similarity.

    Equivalent in spirit to Taylor-Butina but memory-linear: the full
    n x n distance matrix is never materialized, so it scales to the ~18k
    compounds of this study. The most densely connected compound available is
    taken as each new cluster centroid, and everything within ``sim_cutoff``
    of it is absorbed and excluded from further consideration.
    """
    n = len(fp)
    # neighbour count per compound (density), computed once in chunks
    dens = np.zeros(n, dtype=np.int32)
    for i in range(0, n, chunk):
        sl = slice(i, min(i + chunk, n))
        dens[sl] = (tanimoto_block(fp[sl], fp) >= sim_cutoff).sum(axis=1)

    order = np.argsort(-dens, kind="stable")
    unassigned = np.ones(n, dtype=bool)
    cid = np.full(n, -1, dtype=int)
    k = 0
    for leader in order:
        if not unassigned[leader]:
            continue
        idx = np.flatnonzero(unassigned)
        sims = tanimoto_block(fp[leader:leader + 1], fp[idx])[0]
        members = idx[sims >= sim_cutoff]
        cid[members] = k
        unassigned[members] = False
        k += 1
    return cid


def cluster_split(smiles: list[str], sim_cutoff: float = CLUSTER_SIM_CUTOFF, fracs=FRACS,
                  fp: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Split by whole chemical clusters (sphere exclusion, ECFP4/Tanimoto)."""
    fp = _fp_matrix(smiles) if fp is None else fp
    cid = sphere_exclusion(fp, sim_cutoff)
    groups: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(cid):
        groups[c].append(i)
    return _labels_from_groups(list(groups.values()), len(smiles), fracs), cid


def temporal_split(years: pd.Series, fracs=FRACS) -> np.ndarray:
    """Earliest publications train, latest test; ties resolved deterministically."""
    y = pd.to_numeric(years, errors="coerce")
    y = y.fillna(y.median())
    order = np.argsort(y.values, kind="stable")
    n = len(y)
    n_tr, n_ca = int(round(fracs[0] * n)), int(round(fracs[1] * n))
    lab = np.empty(n, dtype=object)
    lab[order[:n_tr]] = "train"
    lab[order[n_tr:n_tr + n_ca]] = "calib"
    lab[order[n_tr + n_ca:]] = "test"
    return lab


def nearest_train_similarity(fp: np.ndarray, is_train: np.ndarray) -> np.ndarray:
    """Max Tanimoto to the training set, self-matches excluded (AD descriptor)."""
    train_idx = np.flatnonzero(is_train)
    pos_in_train = np.full(len(fp), -1, dtype=int)
    pos_in_train[train_idx] = np.arange(len(train_idx))
    return max_tanimoto_to_set(fp, fp[train_idx], exclude_self=pos_in_train)


def _external_mask(inchikeys: np.ndarray,
                   path: str | Path = "data/processed/external_dual_inhibitors.csv") -> np.ndarray:
    """Compounds held out as the clinical reference set, if that file exists yet."""
    p = Path(path)
    if not p.exists():
        return np.zeros(len(inchikeys), dtype=bool)
    ext = pd.read_csv(p)
    return pd.Series(inchikeys).isin(set(ext.get("inchikey", []))).values


def build_all(mat: pd.DataFrame, seed: int = SEED, cluster_cutoff: float = CLUSTER_SIM_CUTOFF,
              external_path: str | Path = "data/processed/external_dual_inhibitors.csv"
              ) -> pd.DataFrame:
    """All four split assignments + scaffold/cluster ids + AD similarity.

    The clinical reference compounds are marked ``external`` in every split
    column HERE, before the applicability-domain similarity is computed, so
    that a test compound's nearest-training-neighbour distance can never be
    measured against a compound the models are not allowed to see. Doing the
    exclusion downstream would leave the similarity column contaminated.
    """
    smiles = mat["std_smiles"].tolist()
    n = len(smiles)
    fp = _fp_matrix(smiles)
    is_ext = _external_mask(mat["inchikey"].values, external_path)

    out = pd.DataFrame({"inchikey": mat["inchikey"].values, "std_smiles": smiles})
    out["split_random"] = random_split(n, seed=seed)
    out["split_scaffold"], out["scaffold"] = scaffold_split(smiles)
    out["split_cluster"], out["cluster_id"] = cluster_split(smiles, cluster_cutoff, fp=fp)
    out["split_temporal"] = temporal_split(mat["first_year"])
    out["first_year"] = pd.to_numeric(mat["first_year"], errors="coerce").values
    out["is_external"] = is_ext

    for strat in ("random", "scaffold", "cluster", "temporal"):
        out.loc[is_ext, f"split_{strat}"] = "external"
        is_train = (out[f"split_{strat}"] == "train").values
        assert not (is_train & is_ext).any(), "reference compound left in a training set"
        out[f"sim_to_train_{strat}"] = nearest_train_similarity(fp, is_train)
    return out


if __name__ == "__main__":
    from pathlib import Path
    mat = pd.read_parquet("data/processed/activity_matrix.parquet")
    sp = build_all(mat)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    sp.to_parquet("data/processed/splits.parquet", index=False)
    for strat in ("random", "scaffold", "cluster", "temporal"):
        counts = sp[f"split_{strat}"].value_counts().to_dict()
        med = sp.groupby(f"split_{strat}")[f"sim_to_train_{strat}"].median().to_dict()
        print(f"{strat:9s} sizes={counts}  median_sim_to_train={ {k: round(v, 3) for k, v in med.items()} }")
