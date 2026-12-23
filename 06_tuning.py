"""Nested hyperparameter search for the single-task baseline.

The main grid fits LightGBM with one fixed configuration for every target and
every protocol. That is defensible only if tuning would not change the
comparison, and this script tests exactly that rather than assuming it.

Protocol: for each (split, target), a randomized search over 12 LightGBM
configurations is scored on an inner scaffold-disjoint validation set carved
out of the TRAINING partition. The winning configuration is refitted on the
full training partition and scored once on the outer test partition. Tuning
therefore never sees the test data, which is what makes the comparison to the
fixed-configuration result meaningful.

Output: results/tables/hyperparameter_tuning.csv -- fixed versus tuned test
R2/RMSE per split and target, and the selected configuration.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

sys.path.insert(0, "src")

from config import SEED, SPLITS  # noqa: E402
from models import make_single_task, regression_metrics  # noqa: E402
from splits import murcko_scaffold  # noqa: E402

PROC = Path("data/processed")
OUT = Path("results/tables")
N_CONFIGS = 12

SEARCH_SPACE = {
    "n_estimators": [300, 600, 800, 1200],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "num_leaves": [15, 31, 63, 127],
    "min_child_samples": [5, 10, 20, 40],
    "colsample_bytree": [0.1, 0.2, 0.3, 0.5],
    "reg_lambda": [0.0, 1.0, 5.0, 20.0],
}


def sample_configs(rng: np.random.Generator, n: int) -> list[dict]:
    """Draw n configurations uniformly from the grid (indexing a list with an
    integer returns the stored Python scalar, so no unwrapping is needed)."""
    return [{k: v[int(rng.integers(len(v)))] for k, v in SEARCH_SPACE.items()}
            for _ in range(n)]


def inner_validation_mask(smiles: list[str], rng: np.random.Generator,
                          frac_val: float = 0.25) -> np.ndarray:
    """Scaffold-disjoint inner split inside the training partition."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(smiles):
        groups[murcko_scaffold(s)].append(i)
    order = sorted(groups.values(), key=len, reverse=True)
    is_val = np.zeros(len(smiles), dtype=bool)
    n_val = int(round(frac_val * len(smiles)))
    filled = 0
    for grp in reversed(order):           # rare scaffolds first
        if filled >= n_val:
            break
        is_val[grp] = True
        filled += len(grp)
    return is_val


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mat = pd.read_parquet(PROC / "activity_matrix.parquet")
    sp = pd.read_parquet(PROC / "splits.parquet")
    X = np.load(PROC / "X_features.npy")
    genes = [c for c in mat.columns
             if c not in ("inchikey", "std_smiles", "first_year", "n_targets_measured")]

    rows = []
    for strategy in SPLITS:
        col = f"split_{strategy}"
        for g in genes:
            y = mat[g].values
            obs = np.isfinite(y)
            tr = np.flatnonzero((sp[col].values == "train") & obs)
            te = np.flatnonzero((sp[col].values == "test") & obs)
            if len(tr) < 100 or len(te) < 30:
                continue
            rng = np.random.default_rng(SEED)
            is_val = inner_validation_mask(mat["std_smiles"].values[tr].tolist(), rng)
            fit_i, val_i = tr[~is_val], tr[is_val]

            best, best_rmse = None, np.inf
            for cfg in sample_configs(rng, N_CONFIGS):
                m = LGBMRegressor(random_state=SEED, n_jobs=8, verbose=-1,
                                  subsample=0.8, subsample_freq=1, **cfg)
                p = m.fit(X[fit_i], y[fit_i]).predict(X[val_i])
                r = float(np.sqrt(np.mean((p - y[val_i]) ** 2)))
                if r < best_rmse:
                    best, best_rmse = cfg, r

            tuned = LGBMRegressor(random_state=SEED, n_jobs=8, verbose=-1,
                                  subsample=0.8, subsample_freq=1, **best)
            p_tuned = tuned.fit(X[tr], y[tr]).predict(X[te])
            mt = regression_metrics(y[te], p_tuned)

            fixed = make_single_task("lightgbm", seed=SEED)
            p_fixed = fixed.fit(X[tr], y[tr]).predict(X[te])
            mf = regression_metrics(y[te], p_fixed)

            rows.append({"split": strategy, "target": g, "n_train": len(tr), "n_test": len(te),
                         "r2_fixed": mf["r2"], "r2_tuned": mt["r2"],
                         "rmse_fixed": mf["rmse"], "rmse_tuned": mt["rmse"],
                         "delta_r2": mt["r2"] - mf["r2"],
                         "inner_val_rmse": best_rmse,
                         "config": json.dumps(best, sort_keys=True)})
            print(f"[{strategy:9s}] {g:7s} fixed R2={mf['r2']:.3f} tuned R2={mt['r2']:.3f} "
                  f"delta={mt['r2'] - mf['r2']:+.3f}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "hyperparameter_tuning.csv", index=False)
    print("\n--- summary ---", flush=True)
    print(res.groupby("split")[["r2_fixed", "r2_tuned", "delta_r2"]].mean().round(4).to_string(),
          flush=True)
    print(f"\nmean delta R2 over all {len(res)} split-target cells: "
          f"{res['delta_r2'].mean():+.4f}  "
          f"(median {res['delta_r2'].median():+.4f}, max {res['delta_r2'].max():+.4f})",
          flush=True)


if __name__ == "__main__":
    main()
