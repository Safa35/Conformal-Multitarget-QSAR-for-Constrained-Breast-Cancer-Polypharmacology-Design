"""Experiment grid: split strategy x learner, with conformal calibration.

Every model in the grid sees the same compound-level partition, so differences
in reported performance are attributable to the learner and the split, never
to a different test set. The compounds of the external dual-inhibitor
reference set are forced out of train/calib into their own partition and are
therefore invisible to every model reported here.

Outputs:
    results/tables/performance.csv      per split x learner x target: RMSE/MAE/R2/r
    results/tables/conformal.csv        empirical coverage, interval width, and the
                                        error/coverage contrast inside versus outside
                                        the applicability domain, at each nominal level
    results/tables/y_randomization.csv  label-permutation control
    data/processed/predictions.parquet   per-compound predictions and intervals
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor

from conformal import (ConformalRegressor, ad_thresholds, applicability_domain,
                       coverage_report)
from models import MTConfig, MultiTaskRegressor, make_single_task, regression_metrics


def _oof_predict(Xa: np.ndarray, ya: np.ndarray, Xb: np.ndarray) -> np.ndarray:
    """Light learner used only to estimate out-of-fold residual magnitude."""
    m = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                      min_child_samples=10, colsample_bytree=0.4,
                      random_state=SEED, n_jobs=4, verbose=-1)
    return m.fit(Xa, ya).predict(Xb)

from config import ALPHA as ALPHA_AD
from config import CONFORMAL_ALPHAS as ALPHAS
from config import SEED, SPLITS
SINGLE_TASK = ("lightgbm", "xgboost")
PROC = Path("data/processed")
OUT = Path("results/tables")


# --------------------------------------------------------------------------
def load_all() -> dict:
    mat = pd.read_parquet(PROC / "activity_matrix.parquet")
    sp = pd.read_parquet(PROC / "splits.parquet")
    X = np.load(PROC / "X_features.npy")
    feat = pd.read_csv(PROC / "feature_names.csv")
    genes = [c for c in mat.columns
             if c not in ("inchikey", "std_smiles", "first_year", "n_targets_measured")]
    assert (mat["inchikey"].values == sp["inchikey"].values).all(), "row order mismatch"
    assert len(X) == len(mat), f"X has {len(X)} rows, matrix has {len(mat)}"

    ext_path = PROC / "external_dual_inhibitors.csv"
    ext = pd.read_csv(ext_path) if ext_path.exists() else pd.DataFrame(columns=["inchikey"])
    is_ext = mat["inchikey"].isin(set(ext.get("inchikey", []))).values

    # external compounds are removed from every train/calib partition
    for s in SPLITS:
        col = f"split_{s}"
        sp.loc[is_ext, col] = "external"
    return {"mat": mat, "splits": sp, "X": X, "features": feat,
            "genes": genes, "external": ext, "is_external": is_ext}


def _partition(sp: pd.DataFrame, strategy: str) -> dict[str, np.ndarray]:
    col = sp[f"split_{strategy}"].values
    return {p: np.flatnonzero(col == p) for p in ("train", "calib", "test", "external")}


# --------------------------------------------------------------------------
def run_single_task(data: dict, learner: str, strategy: str,
                    with_conformal: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mat, X, sp, genes = data["mat"], data["X"], data["splits"], data["genes"]
    part = _partition(sp, strategy)
    sim_col = f"sim_to_train_{strategy}"
    perf, conf_rows, preds = [], [], []

    for gi, g in enumerate(genes):
        y = mat[g].values.astype(float)
        obs = np.isfinite(y)
        tr = part["train"][obs[part["train"]]]
        ca = part["calib"][obs[part["calib"]]]
        te = part["test"][obs[part["test"]]]
        if len(tr) < 50 or len(te) < 10:
            continue

        model = make_single_task(learner, seed=SEED)
        model.fit(X[tr], y[tr])
        p_tr, p_ca, p_te = (model.predict(X[i]) for i in (tr, ca, te))

        for part_name, idx, yp in (("train", tr, p_tr), ("test", te, p_te)):
            m = regression_metrics(y[idx], yp)
            perf.append({"split": strategy, "learner": learner, "target": g,
                         "partition": part_name, **m})

        rec = pd.DataFrame({"inchikey": mat["inchikey"].values[te], "target": g,
                            "split": strategy, "learner": learner,
                            "y_true": y[te], "y_pred": p_te,
                            "sim_to_train": sp[sim_col].values[te]})

        if with_conformal and len(ca) >= 30:
            cp = ConformalRegressor(alpha=ALPHA_AD, seed=SEED)
            cp.fit_difficulty(X[tr], y[tr], _oof_predict)
            cp.calibrate(y[ca], p_ca, X[ca])
            lo, hi = cp.interval(p_te, X[te])
            rec["lo"], rec["hi"] = lo, hi
            rec["width"] = hi - lo

            # The applicability domain is a property of the model and is fixed at
            # ALPHA_AD; coverage is then reported at every nominal level.
            s_thr, w_thr = ad_thresholds(sp[sim_col].values[tr], cp.width(X[tr]))
            in_ad = applicability_domain(rec["sim_to_train"].values, rec["width"].values,
                                         s_thr, w_thr)
            rec["in_ad"] = in_ad
            for a in ALPHAS:
                lo_a, hi_a = cp.interval(p_te, X[te], alpha=a)
                conf_rows.append({
                    "split": strategy, "learner": learner, "target": g,
                    "alpha": a, "nominal_coverage": 1 - a, "q": cp.q_for(a),
                    **coverage_report(y[te], lo_a, hi_a),
                    "sim_threshold": s_thr, "width_threshold": w_thr,
                    "frac_in_ad": float(in_ad.mean()),
                    "rmse_in_ad": regression_metrics(y[te][in_ad], p_te[in_ad])["rmse"],
                    "rmse_out_ad": regression_metrics(y[te][~in_ad], p_te[~in_ad])["rmse"],
                    "coverage_in_ad": coverage_report(
                        y[te][in_ad], lo_a[in_ad], hi_a[in_ad])["coverage"],
                    "coverage_out_ad": coverage_report(
                        y[te][~in_ad], lo_a[~in_ad], hi_a[~in_ad])["coverage"],
                })
        preds.append(rec)

    return (pd.DataFrame(perf), pd.DataFrame(conf_rows),
            pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


# --------------------------------------------------------------------------
def run_multi_task(data: dict, strategy: str, trunk: tuple[int, ...] = (1024, 256),
                   tag: str = "multitask", with_conformal: bool = True,
                   val_frac: float = 0.1) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mat, X, sp, genes = data["mat"], data["X"], data["splits"], data["genes"]
    part = _partition(sp, strategy)
    sim_col = f"sim_to_train_{strategy}"
    Y = mat[genes].values.astype(float)

    rng = np.random.default_rng(SEED)
    tr_all = part["train"]
    val_mask = rng.random(len(tr_all)) < val_frac  # early-stopping carve-out
    tr, val = tr_all[~val_mask], tr_all[val_mask]

    model = MultiTaskRegressor(MTConfig(trunk_layers=trunk, seed=SEED))
    model.fit(X[tr], Y[tr], X[val], Y[val])
    P_tr, P_ca, P_te = (model.predict(X[i]) for i in (tr, part["calib"], part["test"]))

    perf, conf_rows, preds = [], [], []
    for gi, g in enumerate(genes):
        y = mat[g].values.astype(float)
        obs = np.isfinite(y)
        te = part["test"][obs[part["test"]]]
        ca = part["calib"][obs[part["calib"]]]
        if len(te) < 10:
            continue
        te_pos = np.searchsorted(part["test"], te)
        ca_pos = np.searchsorted(part["calib"], ca)
        p_te, p_ca = P_te[te_pos, gi], P_ca[ca_pos, gi]

        tr_obs = tr[obs[tr]]
        perf.append({"split": strategy, "learner": tag, "target": g, "partition": "train",
                     **regression_metrics(y[tr_obs], P_tr[np.searchsorted(tr, tr_obs), gi])})
        perf.append({"split": strategy, "learner": tag, "target": g, "partition": "test",
                     **regression_metrics(y[te], p_te)})

        rec = pd.DataFrame({"inchikey": mat["inchikey"].values[te], "target": g,
                            "split": strategy, "learner": tag,
                            "y_true": y[te], "y_pred": p_te,
                            "sim_to_train": sp[sim_col].values[te]})

        if with_conformal and len(ca) >= 30:
            # difficulty model on the multi-task residuals of this head
            cp = ConformalRegressor(alpha=ALPHA_AD, seed=SEED)
            cp.fit_difficulty(X[tr_obs], y[tr_obs], _oof_predict)
            cp.calibrate(y[ca], p_ca, X[ca])
            lo, hi = cp.interval(p_te, X[te])
            rec["lo"], rec["hi"], rec["width"] = lo, hi, hi - lo
            s_thr, w_thr = ad_thresholds(sp[sim_col].values[tr_obs], cp.width(X[tr_obs]))
            in_ad = applicability_domain(rec["sim_to_train"].values, rec["width"].values,
                                         s_thr, w_thr)
            rec["in_ad"] = in_ad
            for a in ALPHAS:
                lo_a, hi_a = cp.interval(p_te, X[te], alpha=a)
                conf_rows.append({
                    "split": strategy, "learner": tag, "target": g,
                    "alpha": a, "nominal_coverage": 1 - a, "q": cp.q_for(a),
                    **coverage_report(y[te], lo_a, hi_a),
                    "sim_threshold": s_thr, "width_threshold": w_thr,
                    "frac_in_ad": float(in_ad.mean()),
                    "rmse_in_ad": regression_metrics(y[te][in_ad], p_te[in_ad])["rmse"],
                    "rmse_out_ad": regression_metrics(y[te][~in_ad], p_te[~in_ad])["rmse"],
                    "coverage_in_ad": coverage_report(
                        y[te][in_ad], lo_a[in_ad], hi_a[in_ad])["coverage"],
                    "coverage_out_ad": coverage_report(
                        y[te][~in_ad], lo_a[~in_ad], hi_a[~in_ad])["coverage"],
                })
        preds.append(rec)

    return (pd.DataFrame(perf), pd.DataFrame(conf_rows),
            pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


# --------------------------------------------------------------------------
def y_randomization(data: dict, strategy: str = "scaffold", learner: str = "lightgbm",
                    n_repeats: int = 5) -> pd.DataFrame:
    """Label-permutation control: R2 must collapse towards zero."""
    mat, X, sp, genes = data["mat"], data["X"], data["splits"], data["genes"]
    part = _partition(sp, strategy)
    rows = []
    for g in genes:
        y = mat[g].values.astype(float)
        obs = np.isfinite(y)
        tr = part["train"][obs[part["train"]]]
        te = part["test"][obs[part["test"]]]
        if len(tr) < 50 or len(te) < 10:
            continue
        for rep in range(n_repeats):
            rng = np.random.default_rng(SEED + rep)
            y_perm = y[tr][rng.permutation(len(tr))]
            model = make_single_task(learner, seed=SEED).fit(X[tr], y_perm)
            rows.append({"split": strategy, "learner": learner, "target": g,
                         "repeat": rep, **regression_metrics(y[te], model.predict(X[te]))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_all()
    print(f"compounds={len(data['mat'])}  features={data['X'].shape[1]}  "
          f"targets={data['genes']}  external={int(data['is_external'].sum())}", flush=True)

    perf, conf, preds = [], [], []
    for strategy in SPLITS:
        for learner in SINGLE_TASK:
            p, c, r = run_single_task(data, learner, strategy,
                                      with_conformal=(learner == "lightgbm"))
            perf.append(p); conf.append(c); preds.append(r)
            done = p[p.partition == "test"]
            print(f"[{strategy:9s}] {learner:9s} test R2 " +
                  " ".join(f"{t}={v:.3f}" for t, v in zip(done.target, done.r2)), flush=True)

        for tag, trunk in (("multitask", (1024, 256)), ("mt_no_trunk", ())):
            p, c, r = run_multi_task(data, strategy, trunk=trunk, tag=tag,
                                     with_conformal=(tag == "multitask"))
            perf.append(p); conf.append(c); preds.append(r)
            done = p[p.partition == "test"]
            print(f"[{strategy:9s}] {tag:11s} test R2 " +
                  " ".join(f"{t}={v:.3f}" for t, v in zip(done.target, done.r2)), flush=True)

    pd.concat(perf, ignore_index=True).to_csv(OUT / "performance.csv", index=False)
    pd.concat(conf, ignore_index=True).to_csv(OUT / "conformal.csv", index=False)
    allpred = pd.concat(preds, ignore_index=True)
    allpred.to_parquet(PROC / "predictions.parquet", index=False)

    yr = y_randomization(data)
    yr.to_csv(OUT / "y_randomization.csv", index=False)
    print("y-randomization mean R2 =", round(float(yr["r2"].mean()), 4), flush=True)


if __name__ == "__main__":
    main()
