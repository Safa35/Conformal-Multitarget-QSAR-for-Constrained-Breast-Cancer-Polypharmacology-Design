"""Bi-objective feature-subset selection with NSGA-II.

The original study compared three arbitrary feature-set sizes (44, 132, 264)
chosen by importance ranking. Importance ranking gives a nested sequence of
subsets and therefore cannot discover a small set of *complementary*
descriptors; and no single size can be optimal for all targets.

Here accuracy and parsimony are optimized simultaneously, so the outcome is a
Pareto front of subsets: for each attainable size, the most accurate subset
found, and for each accuracy level, the smallest subset that reaches it. The
front is a decision object -- the modeller reads off the size at which the
accuracy gain flattens instead of assuming it.

Search space: a binary mask over a candidate pool pre-screened by LightGBM
gain importance (full 2410-descriptor space is reduced to ``pool_size``),
which keeps the number of surrogate fits tractable on CPU.
Evaluation: RMSE on an inner scaffold-disjoint validation split carved out of
the training partition -- the outer test partition is never touched here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from nsga2 import hypervolume_2d, nsga2
from splits import _labels_from_groups, murcko_scaffold

from config import FS_GENERATIONS, FS_POOL, FS_POP, SEED
PROC = Path("data/processed")
OUT = Path("results/tables")


def _inner_split(smiles: list[str], frac_val: float = 0.25) -> np.ndarray:
    """Scaffold-disjoint inner validation split within the training partition."""
    from collections import defaultdict
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(smiles):
        groups[murcko_scaffold(s)].append(i)
    lab = _labels_from_groups(list(groups.values()), len(smiles),
                              fracs=(1 - frac_val, frac_val, 0.0))
    return np.where(lab == "train", "fit", "val")


def _fit_rmse(X: np.ndarray, y: np.ndarray, mask: np.ndarray,
              is_fit: np.ndarray, n_estimators: int = 250) -> float:
    cols = np.flatnonzero(mask)
    if len(cols) < 2:
        return 9.9
    m = LGBMRegressor(n_estimators=n_estimators, learning_rate=0.06, num_leaves=31,
                      min_child_samples=10, colsample_bytree=0.7,
                      random_state=SEED, n_jobs=4, verbose=-1)
    m.fit(X[is_fit][:, cols], y[is_fit])
    pred = m.predict(X[~is_fit][:, cols])
    return float(np.sqrt(np.mean((y[~is_fit] - pred) ** 2)))


def candidate_pool(X: np.ndarray, y: np.ndarray, pool_size: int = 400) -> np.ndarray:
    """Pre-screen descriptors by LightGBM gain importance."""
    m = LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=63,
                      min_child_samples=10, colsample_bytree=0.4,
                      importance_type="gain", random_state=SEED, n_jobs=4, verbose=-1)
    m.fit(X, y)
    imp = m.booster_.feature_importance(importance_type="gain")
    return np.argsort(-imp)[:pool_size]


def run_target(target: str, split: str = "scaffold", pool_size: int = 400,
               pop_size: int = 48, n_generations: int = 25,
               init_density: tuple[float, float] = (0.02, 0.30)) -> dict:
    mat = pd.read_parquet(PROC / "activity_matrix.parquet")
    sp = pd.read_parquet(PROC / "splits.parquet")
    X_all = np.load(PROC / "X_features.npy")
    feat = pd.read_csv(PROC / "feature_names.csv")

    y_all = mat[target].values.astype(float)
    obs = np.isfinite(y_all)
    tr = np.flatnonzero((sp[f"split_{split}"].values == "train") & obs)
    X, y = X_all[tr], y_all[tr]
    inner = _inner_split(mat["std_smiles"].values[tr].tolist())
    is_fit = inner == "fit"

    pool = candidate_pool(X, y, pool_size)
    Xp = X[:, pool]
    names = feat["feature"].values[pool]
    baseline_full = _fit_rmse(X, y, np.ones(X.shape[1], dtype=bool), is_fit)
    baseline_pool = _fit_rmse(Xp, y, np.ones(len(pool), dtype=bool), is_fit)
    print(f"[{target}] n_train={len(tr)} pool={len(pool)} "
          f"RMSE(all {X.shape[1]})={baseline_full:.3f} "
          f"RMSE(pool {len(pool)})={baseline_pool:.3f}", flush=True)

    rng = np.random.default_rng(SEED)
    init = []
    for i in range(pop_size):
        dens = rng.uniform(*init_density)
        init.append(rng.random(len(pool)) < dens)

    cache: dict[bytes, np.ndarray] = {}

    def evaluate(pop: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        F = np.zeros((len(pop), 2))
        for i, mask in enumerate(pop):
            key = np.packbits(mask).tobytes()
            if key not in cache:
                cache[key] = np.array([_fit_rmse(Xp, y, mask, is_fit),
                                       float(mask.sum())])
            F[i] = cache[key]
        return F, np.zeros(len(pop))

    def variate(parents: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
        children = []
        n_bits = len(pool)
        for i in range(0, len(parents) - 1, 2):
            p1, p2 = parents[i], parents[i + 1]
            # uniform crossover
            take = rng.random(n_bits) < 0.5
            c1 = np.where(take, p1, p2)
            c2 = np.where(take, p2, p1)
            for c in (c1, c2):
                # bit-flip mutation, rate 1/n_bits scaled up for sparsity
                flip = rng.random(n_bits) < (3.0 / n_bits)
                c = np.logical_xor(c, flip)
                if c.sum() < 2:
                    c[rng.integers(0, n_bits, size=2)] = True
                children.append(c)
        return children

    ref = np.array([baseline_pool * 1.3, float(len(pool))])
    res = nsga2(init, evaluate, variate, n_generations=n_generations,
                pop_size=pop_size, ref_point=ref, seed=SEED, log_every=5)

    front = res["rank"] == 0
    rows = []
    for mask, F in zip(np.array(res["population"], dtype=object)[front], res["F"][front]):
        rows.append({"target": target, "n_features": int(F[1]), "rmse_val": F[0],
                     "features": "|".join(sorted(names[np.asarray(mask, dtype=bool)]))})
    pareto = pd.DataFrame(rows).sort_values("n_features").reset_index(drop=True)
    return {"pareto": pareto, "history": res["history"],
            "baseline_full": baseline_full, "baseline_pool": baseline_pool,
            "n_evaluations": len(cache), "pool_names": names, "result": res}


def main(targets: tuple[str, ...] = ("PIK3CA", "CDK4"),
         n_generations: int = FS_GENERATIONS, pop_size: int = FS_POP,
         pool_size: int = FS_POOL) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fronts, hists, base = [], [], []
    for t in targets:
        out = run_target(t, n_generations=n_generations, pop_size=pop_size,
                         pool_size=pool_size)
        fronts.append(out["pareto"])
        h = out["history"]
        hists.append(pd.DataFrame({"target": t, "generation": h.generation,
                                   "hypervolume": h.hypervolume}))
        base.append({"target": t, "rmse_all_features": out["baseline_full"],
                     "rmse_pool": out["baseline_pool"],
                     "n_evaluations": out["n_evaluations"]})
        best = out["pareto"].loc[out["pareto"]["rmse_val"].idxmin()]
        print(f"[{t}] front size={len(out['pareto'])}  "
              f"best RMSE={best['rmse_val']:.3f} with {best['n_features']} features",
              flush=True)

    pd.concat(fronts, ignore_index=True).to_csv(OUT / "fs_pareto_front.csv", index=False)
    pd.concat(hists, ignore_index=True).to_csv(OUT / "fs_convergence.csv", index=False)
    pd.DataFrame(base).to_csv(OUT / "fs_baselines.csv", index=False)


if __name__ == "__main__":
    main()
