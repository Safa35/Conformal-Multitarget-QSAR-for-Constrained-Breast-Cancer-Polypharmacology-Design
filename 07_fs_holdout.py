"""Out-of-sample evaluation of the descriptor subsets on the outer test set.

The NSGA-II front is produced by minimizing RMSE on an inner validation split,
so the best inner-validation value is the minimum of several hundred
evaluations and carries a winner's-curse optimism: it is a search objective,
not an estimate of generalization. This script re-fits every front member on
the full training partition and scores it on the outer scaffold-disjoint test
partition, which the selection procedure never touched, and does the same for
the all-descriptor and pooled-descriptor baselines.

The number that belongs in the paper is the test column, not the inner-
validation column.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

sys.path.insert(0, "src")

PROC = Path("data/processed")
OUT = Path("results/tables")
SEED = 42


def _fit_eval(Xtr, ytr, Xte, yte) -> dict:
    m = LGBMRegressor(n_estimators=800, learning_rate=0.03, num_leaves=63,
                      min_child_samples=10, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.3, reg_lambda=1.0,
                      random_state=SEED, n_jobs=8, verbose=-1)
    p = m.fit(Xtr, ytr).predict(Xte)
    err = p - yte
    ss = np.sum((yte - yte.mean()) ** 2)
    return {"rmse_test": float(np.sqrt(np.mean(err ** 2))),
            "mae_test": float(np.mean(np.abs(err))),
            "r2_test": float(1 - np.sum(err ** 2) / ss)}


def main() -> None:
    front = pd.read_csv(OUT / "fs_pareto_front.csv")
    base = pd.read_csv(OUT / "fs_baselines.csv")
    mat = pd.read_parquet(PROC / "activity_matrix.parquet")
    sp = pd.read_parquet(PROC / "splits.parquet")
    X = np.load(PROC / "X_features.npy")
    names = pd.read_csv(PROC / "feature_names.csv")["feature"].values
    pos = {n: i for i, n in enumerate(names)}

    rows = []
    for target in front["target"].unique():
        y = mat[target].values
        obs = np.isfinite(y)
        tr = np.flatnonzero((sp["split_scaffold"].values == "train") & obs)
        te = np.flatnonzero((sp["split_scaffold"].values == "test") & obs)

        for label, cols in (("all 2410 descriptors", np.arange(X.shape[1])),):
            r = _fit_eval(X[np.ix_(tr, cols)], y[tr], X[np.ix_(te, cols)], y[te])
            rows.append({"target": target, "subset": label, "n_features": len(cols),
                         "rmse_val": float(base.loc[base["target"] == target,
                                                    "rmse_all_features"].iloc[0]), **r})

        sub = front[front["target"] == target].sort_values("n_features")
        for _, row in sub.iterrows():
            cols = np.array([pos[f] for f in row["features"].split("|") if f in pos])
            r = _fit_eval(X[np.ix_(tr, cols)], y[tr], X[np.ix_(te, cols)], y[te])
            rows.append({"target": target, "subset": "NSGA-II front member",
                         "n_features": int(row["n_features"]),
                         "rmse_val": float(row["rmse_val"]), **r})

    res = pd.DataFrame(rows)
    res["selected_by_inner_validation"] = False
    for target in res["target"].unique():
        m = (res["target"] == target) & (res["subset"] == "NSGA-II front member")
        res.loc[res.loc[m, "rmse_val"].idxmin(), "selected_by_inner_validation"] = True
    res.to_csv(OUT / "fs_holdout_evaluation.csv", index=False)

    print(res.round(3).to_string(index=False), flush=True)
    print("\n--- the comparison that belongs in the paper ---", flush=True)
    for target in res["target"].unique():
        allf = res[(res["target"] == target) & (res["subset"].str.startswith("all"))]
        pick = res[(res["target"] == target) & res["selected_by_inner_validation"]]
        best = res[(res["target"] == target) & (res["subset"] == "NSGA-II front member")]
        best = best.loc[best["rmse_test"].idxmin()]
        print(f"{target}: all descriptors test RMSE={allf['rmse_test'].iloc[0]:.3f}; "
              f"subset chosen on inner validation ({int(pick['n_features'].iloc[0])} desc) "
              f"test RMSE={pick['rmse_test'].iloc[0]:.3f}; "
              f"best front member on test ({int(best['n_features'])} desc) "
              f"test RMSE={best['rmse_test']:.3f}", flush=True)


if __name__ == "__main__":
    main()
