"""Applicability-domain-constrained multi-objective molecular design.

The optimizer searches molecular space with a fragment-recombination genetic
algorithm and scores candidates with the conformalized surrogate models of
PIK3CA and MTOR -- the one target pair in this dataset with a large
co-measured compound set, i.e. the only place where a dual-activity objective
is supported by data rather than by extrapolation.

Objectives (minimization convention)
    f1  -predicted pIC50(PIK3CA)
    f2  -predicted pIC50(MTOR)
    f3  -QED                        (drug-likeness)
    f4   synthetic accessibility     (Ertl-Schuffenhauer SA score)

Constraint (the contribution)
    A candidate is FEASIBLE only if, for both targets, it lies inside the
    applicability domain: nearest-neighbour Tanimoto to the training set above
    the training 5th percentile AND conformal interval width below the
    training 95th percentile. Point predictions outside that region are not
    treated as knowledge.

The control run replaces the constraint with the usual practice -- trust the
point prediction everywhere -- so the two runs differ in exactly one thing.
"""
from __future__ import annotations

import os
import random
import sys
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, Crippen, Descriptors, QED
from rdkit.Chem import RDConfig
from rdkit.Chem.Scaffolds import MurckoScaffold

from conformal import ConformalRegressor, ad_thresholds
from features import Featurizer
from models import make_single_task
from nsga2 import hypervolume_mc, nsga2
from splits import _fp_matrix, max_tanimoto_to_set, tanimoto_block

RDLogger.DisableLog("rdApp.*")
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # noqa: E402  (RDKit contrib module, path-injected above)

PROC = Path("data/processed")

# hard medicinal-chemistry filters applied to every candidate
from config import (DESIGN_GENERATIONS, DESIGN_MW, DESIGN_POP, DESIGN_REF_POINT,
                    DESIGN_TARGETS, MAX_FRAGMENTS, SEED)

MW_MIN, MW_MAX = DESIGN_MW
LOGP_MAX, HBD_MAX, HBA_MAX, ROTB_MAX, RINGS_MIN, HEAVY_MIN = 6.0, 5, 10, 10, 2, 18


# --------------------------------------------------------------------------
# surrogate
# --------------------------------------------------------------------------
@dataclass
class Surrogate:
    """Conformalized activity predictor for the two design targets."""
    targets: tuple[str, ...] = DESIGN_TARGETS
    models: dict = None
    conformal: dict = None
    ad: dict = None
    train_fp: np.ndarray = None
    featurizer: Featurizer = None

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        return {t: self.models[t].predict(X) for t in self.targets}

    def width(self, X: np.ndarray) -> dict[str, np.ndarray]:
        return {t: self.conformal[t].width(X) for t in self.targets}

    def lower_bound(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Conformal lower confidence bound on activity -- the honest potency."""
        p, w = self.predict(X), self.width(X)
        return {t: p[t] - w[t] / 2.0 for t in self.targets}

    def similarity_to_train(self, smiles: list[str]) -> np.ndarray:
        return max_tanimoto_to_set(_fp_matrix(smiles), self.train_fp)


def fit_surrogate(split: str = "scaffold", learner: str = "lightgbm",
                  alpha: float = 0.2) -> Surrogate:
    """Fit point + conformal models on the train/calib partitions of one split."""
    mat = pd.read_parquet(PROC / "activity_matrix.parquet")
    sp = pd.read_parquet(PROC / "splits.parquet")
    X = np.load(PROC / "X_features.npy")
    ext = pd.read_csv(PROC / "external_dual_inhibitors.csv")
    is_ext = mat["inchikey"].isin(set(ext["inchikey"])).values

    part = sp[f"split_{split}"].values.copy()
    part[is_ext] = "external"          # never train on the reference compounds
    sim_col = sp[f"sim_to_train_{split}"].values

    models, cps, ads = {}, {}, {}
    from experiments import _oof_predict
    for t in DESIGN_TARGETS:
        y = mat[t].values.astype(float)
        obs = np.isfinite(y)
        tr = np.flatnonzero((part == "train") & obs)
        ca = np.flatnonzero((part == "calib") & obs)
        model = make_single_task(learner, seed=SEED).fit(X[tr], y[tr])
        cp = ConformalRegressor(alpha=alpha, seed=SEED)
        cp.fit_difficulty(X[tr], y[tr], _oof_predict)
        cp.calibrate(y[ca], model.predict(X[ca]), X[ca])
        s_thr, w_thr = ad_thresholds(sim_col[tr], cp.width(X[tr]))
        models[t], cps[t], ads[t] = model, cp, {"sim": s_thr, "width": w_thr}
        print(f"  surrogate {t}: n_train={len(tr)} n_calib={len(ca)} "
              f"q={cp.q_:.3f} sim_thr={s_thr:.3f} width_thr={w_thr:.3f}", flush=True)

    train_idx = np.flatnonzero(part == "train")
    return Surrogate(models=models, conformal=cps, ad=ads,
                     train_fp=_fp_matrix(mat["std_smiles"].values[train_idx].tolist()),
                     featurizer=Featurizer.from_feature_table(PROC / "feature_names.csv"))


# --------------------------------------------------------------------------
# chemistry: fragment library and variation operators
# --------------------------------------------------------------------------
def build_fragment_library(smiles: list[str], min_size: int = 3,
                           max_size: int = 26) -> list[str]:
    """BRICS fragments (with attachment points) harvested from potent compounds."""
    frags: set[str] = set()
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        try:
            for f in BRICS.BRICSDecompose(mol, returnMols=False):
                m = Chem.MolFromSmiles(f)
                if m is None:
                    continue
                n_heavy = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1
                              and a.GetSymbol() != "*")
                if min_size <= n_heavy <= max_size:
                    frags.add(f)
        except Exception:
            continue
    return sorted(frags)


def _assemble(fragments: list[str], rng: np.random.Generator,
              max_tries: int = 10) -> str | None:
    """Reassemble fragments into one molecule under BRICS connection rules.

    ``BRICSBuild`` scrambles reagents using the ``random`` module rather than a
    passed-in generator, so the global seed is set from the caller's generator
    to keep the whole search reproducible.
    """
    mols = [Chem.MolFromSmiles(f) for f in fragments]
    mols = [m for m in mols if m is not None]
    if len(mols) < 2:
        return None
    random.seed(int(rng.integers(1 << 30)))
    candidates: list[str] = []
    try:
        builder = BRICS.BRICSBuild(mols, scrambleReagents=True, maxDepth=2)
        for i, prod in enumerate(builder):
            if i >= max_tries:
                break
            try:
                prod.UpdatePropertyCache(strict=False)
                Chem.SanitizeMol(prod)
            except Exception:
                continue
            smi = Chem.MolToSmiles(prod)
            if smi and "*" not in smi and Descriptors.MolWt(prod) >= MW_MIN:
                candidates.append(smi)
    except Exception:
        return None
    if not candidates:
        return None
    return str(rng.choice(candidates))


def crossover(p1: str, p2: str, library: list[str], rng: np.random.Generator) -> str | None:
    """Recombine BRICS fragments drawn from both parents."""
    f1, f2 = _brics_fragments(p1), _brics_fragments(p2)
    if not f1 or not f2:
        return None
    k1 = max(1, len(f1) // 2)
    k2 = max(1, len(f2) // 2)
    chosen = (list(rng.choice(f1, size=min(k1, len(f1)), replace=False)) +
              list(rng.choice(f2, size=min(k2, len(f2)), replace=False)))
    if len(chosen) > MAX_FRAGMENTS:
        chosen = list(rng.choice(chosen, size=MAX_FRAGMENTS, replace=False))
    return _assemble(chosen, rng)


def mutate(p: str, library: list[str], rng: np.random.Generator) -> str | None:
    """Replace one fragment of the parent with a random library fragment."""
    frags = _brics_fragments(p)
    if not frags:
        return None
    frags = list(frags)
    if len(frags) > 1:
        frags.pop(int(rng.integers(len(frags))))
    frags.append(str(rng.choice(library)))
    if len(frags) > MAX_FRAGMENTS:
        frags = list(rng.choice(frags, size=MAX_FRAGMENTS, replace=False))
    return _assemble(frags, rng)


@lru_cache(maxsize=100_000)
def _brics_fragments_cached(smi: str) -> tuple[str, ...]:
    """BRICS decomposition is the dominant cost of the search and parents
    recur across generations, so results are memoized per SMILES."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ()
    try:
        return tuple(sorted(BRICS.BRICSDecompose(mol, returnMols=False)))
    except Exception:
        return ()


def _brics_fragments(smi: str) -> list[str]:
    return list(_brics_fragments_cached(smi))


def passes_property_filters(mol: Chem.Mol) -> bool:
    if mol is None:
        return False
    return (MW_MIN <= Descriptors.MolWt(mol) <= MW_MAX
            and mol.GetNumHeavyAtoms() >= HEAVY_MIN
            and Crippen.MolLogP(mol) <= LOGP_MAX
            and Descriptors.NumHDonors(mol) <= HBD_MAX
            and Descriptors.NumHAcceptors(mol) <= HBA_MAX
            and Descriptors.NumRotatableBonds(mol) <= ROTB_MAX
            and Descriptors.RingCount(mol) >= RINGS_MIN)


# --------------------------------------------------------------------------
# objective evaluation
# --------------------------------------------------------------------------
class DesignProblem:
    """Objective/constraint evaluation with a memoized cache over SMILES."""

    def __init__(self, surrogate: Surrogate, ad_constrained: bool = True,
                 enforce_filters: bool = True):
        self.sur = surrogate
        self.ad_constrained = ad_constrained
        # Medicinal-chemistry filters bound the GENERATOR's search space. When
        # scoring reference compounds they must be off: several approved or
        # clinical-stage drugs legitimately sit outside such rule-based windows
        # (gedatolisib exceeds the 600 Da ceiling, apitolisib has 11 acceptors).
        self.enforce_filters = enforce_filters
        self.cache: dict[str, tuple[np.ndarray, float, dict]] = {}
        self.n_evaluated = 0

    def _score_batch(self, smiles: list[str]) -> None:
        new = [s for s in smiles if s not in self.cache]
        if not new:
            return
        X, valid = self.sur.featurizer.transform(new)
        preds = self.sur.predict(X)
        widths = self.sur.width(X)
        sims = self.sur.similarity_to_train(new)
        self.n_evaluated += len(new)

        for i, smi in enumerate(new):
            mol = Chem.MolFromSmiles(smi)
            rejected = (not valid[i]) or (self.enforce_filters
                                          and not passes_property_filters(mol))
            if rejected:
                self.cache[smi] = (np.array([10.0, 10.0, 10.0, 10.0]), 1e3, {})
                continue
            qed = QED.qed(mol)
            sa = sascorer.calculateScore(mol)
            F = np.array([-preds[DESIGN_TARGETS[0]][i], -preds[DESIGN_TARGETS[1]][i],
                          -qed, sa], dtype=float)
            viol = 0.0
            if self.ad_constrained:
                for t in DESIGN_TARGETS:
                    viol += max(0.0, self.sur.ad[t]["sim"] - sims[i]) * 10.0
                    viol += max(0.0, widths[t][i] - self.sur.ad[t]["width"])
            meta = {"qed": qed, "sa": sa, "sim_to_train": float(sims[i]),
                    **{f"pred_{t}": float(preds[t][i]) for t in DESIGN_TARGETS},
                    **{f"width_{t}": float(widths[t][i]) for t in DESIGN_TARGETS}}
            self.cache[smi] = (F, float(viol), meta)

    def evaluate(self, population: list[str]) -> tuple[np.ndarray, np.ndarray]:
        self._score_batch(population)
        F = np.vstack([self.cache[s][0] for s in population])
        G = np.array([self.cache[s][1] for s in population])
        return F, G

    def table(self, smiles: list[str]) -> pd.DataFrame:
        """Score a list of molecules.

        Candidates that fail to parse, or that fail the generator's property
        filters when those are enforced, carry no metadata and are dropped.
        The surviving positions are returned in the ``source_index`` column so
        that per-individual arrays from the optimizer (rank, crowding) can be
        aligned without assuming a one-to-one correspondence.
        """
        self._score_batch(smiles)
        rows = []
        for i, s in enumerate(smiles):
            F, G, meta = self.cache[s]
            if not meta:
                continue
            rows.append({"source_index": i, "smiles": s, "violation": G, **meta})
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        for t in DESIGN_TARGETS:
            df[f"lower_{t}"] = df[f"pred_{t}"] - df[f"width_{t}"] / 2.0
        df["scaffold"] = [
            Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(Chem.MolFromSmiles(s)))
            for s in df["smiles"]]
        return df


# --------------------------------------------------------------------------
def in_domain(df: pd.DataFrame, surrogate: "Surrogate") -> np.ndarray:
    """Applicability-domain membership under the SAME rule as the constraint.

    A molecule is inside the domain only if it satisfies BOTH targets, so the
    similarity requirement is the STRICTER of the per-target thresholds (their
    maximum) and every per-target width must be under its own ceiling. Using
    the minimum similarity threshold would admit molecules the constraint
    rejects and inflate the reported in-domain fraction.
    """
    sim_needed = max(surrogate.ad[t]["sim"] for t in DESIGN_TARGETS)
    ok = df["sim_to_train"].values >= sim_needed
    for t in DESIGN_TARGETS:
        ok &= df[f"width_{t}"].values <= surrogate.ad[t]["width"]
    return ok


def ad_threshold_table(surrogate: "Surrogate") -> pd.DataFrame:
    """The per-target thresholds actually used, for the record."""
    return pd.DataFrame([{"target": t,
                          "sim_threshold": surrogate.ad[t]["sim"],
                          "width_threshold": surrogate.ad[t]["width"]}
                         for t in DESIGN_TARGETS])


def run_design(surrogate: Surrogate, seeds: list[str], library: list[str],
               ad_constrained: bool, n_generations: int = DESIGN_GENERATIONS,
               pop_size: int = DESIGN_POP,
               seed: int = SEED, tag: str = "constrained") -> dict:
    problem = DesignProblem(surrogate, ad_constrained=ad_constrained)

    def variate(parents: list[str], rng: np.random.Generator) -> list[str]:
        children: list[str] = []
        for i in range(0, len(parents) - 1, 2):
            p1, p2 = parents[i], parents[i + 1]
            c = crossover(p1, p2, library, rng) if rng.random() < 0.7 else None
            if c is None:
                c = mutate(p1, library, rng)
            if c is not None:
                children.append(c)
            c2 = mutate(p2, library, rng)
            if c2 is not None:
                children.append(c2)
        return list(dict.fromkeys(children))  # de-duplicate, keep order

    print(f"[{tag}] NSGA-II  pop={pop_size} gens={n_generations} "
          f"AD_constraint={ad_constrained}", flush=True)
    ref = np.array(DESIGN_REF_POINT)  # hypervolume reference (config)
    res = nsga2(seeds, problem.evaluate, variate, n_generations=n_generations,
                pop_size=pop_size, ref_point=ref, seed=seed, log_every=5)
    res["problem"] = problem
    res["tag"] = tag
    tbl = problem.table(res["population"])
    idx = tbl["source_index"].values if len(tbl) else np.array([], dtype=int)
    res["table"] = tbl
    res["pareto"] = tbl.assign(rank=res["rank"][idx], crowding=res["crowding"][idx],
                               in_ad=in_domain(tbl, surrogate))
    res["n_dropped_from_table"] = len(res["population"]) - len(tbl)
    return res
