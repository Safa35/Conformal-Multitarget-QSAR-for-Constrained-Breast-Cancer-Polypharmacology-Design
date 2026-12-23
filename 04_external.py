"""Retrospective external validation on clinical dual PI3K/mTOR inhibitors.

These compounds are excluded from every training and calibration set, so this
is a genuine held-out test of two separate questions:

    accuracy  -- how far are the predictions from the measured values, and do
                 the conformal intervals cover them?
    triage    -- does the applicability-domain flag identify in advance WHICH
                 of these predictions can be trusted?

Rule-based medicinal-chemistry filters are switched off here: they constrain
the generator's search space, not the evaluation of real drugs, several of
which legitimately fall outside such windows.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")

from mol_design import DESIGN_TARGETS, DesignProblem, fit_surrogate  # noqa: E402

PROC = Path("data/processed")
OUT = Path("results/tables")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sur = fit_surrogate(split="scaffold")

    mat = pd.read_parquet(PROC / "activity_matrix.parquet")
    sp = pd.read_parquet(PROC / "splits.parquet")
    ext = pd.read_csv(PROC / "external_dual_inhibitors.csv")

    known = mat.merge(ext[["inchikey", "query", "pref_name", "max_phase"]], on="inchikey")
    problem = DesignProblem(sur, ad_constrained=True, enforce_filters=False)
    ev = problem.table(known["std_smiles"].tolist())
    ev = ev.merge(known[["std_smiles", "query", "max_phase", "PIK3CA", "MTOR"]],
                  left_on="smiles", right_on="std_smiles", how="left")
    ev = ev.rename(columns={"PIK3CA": "true_PIK3CA", "MTOR": "true_MTOR"})

    for t in DESIGN_TARGETS:
        ev[f"error_{t}"] = ev[f"pred_{t}"] - ev[f"true_{t}"]
        ev[f"covered_{t}"] = ((ev[f"true_{t}"] >= ev[f"pred_{t}"] - ev[f"width_{t}"] / 2)
                              & (ev[f"true_{t}"] <= ev[f"pred_{t}"] + ev[f"width_{t}"] / 2))
    ev["in_domain"] = ev["violation"] <= 0
    ev["pred_dual_min"] = ev[[f"pred_{t}" for t in DESIGN_TARGETS]].min(axis=1)

    # ranking against the held-out test compounds of the same split
    test_idx = np.flatnonzero(sp["split_scaffold"].values == "test")
    X_test = np.load(PROC / "X_features.npy")[test_idx]
    p_test = sur.predict(X_test)
    dual_test = np.minimum(p_test["PIK3CA"], p_test["MTOR"])
    ev["percentile_vs_test"] = [float((dual_test < v).mean() * 100)
                                for v in ev["pred_dual_min"]]

    ev = ev.sort_values("pred_dual_min", ascending=False)
    ev.drop(columns=["std_smiles"]).to_csv(OUT / "external_validation.csv", index=False)

    # error and coverage split by the domain flag
    long = []
    for _, r in ev.iterrows():
        for t in DESIGN_TARGETS:
            if np.isfinite(r[f"true_{t}"]):
                long.append({"query": r["query"], "target": t, "in_domain": r["in_domain"],
                             "abs_error": abs(r[f"error_{t}"]),
                             "signed_error": r[f"error_{t}"],
                             "covered": bool(r[f"covered_{t}"]),
                             "sim_to_train": r["sim_to_train"]})
    long = pd.DataFrame(long)
    summary = long.groupby("in_domain").agg(
        n=("abs_error", "size"), mean_abs_error=("abs_error", "mean"),
        median_abs_error=("abs_error", "median"),
        mean_signed_error=("signed_error", "mean"),
        coverage=("covered", "mean"),
        mean_sim_to_train=("sim_to_train", "mean")).reset_index()
    summary.to_csv(OUT / "external_ad_triage.csv", index=False)
    long.to_csv(OUT / "external_validation_long.csv", index=False)

    cols = ["query", "true_PIK3CA", "pred_PIK3CA", "true_MTOR", "pred_MTOR",
            "sim_to_train", "in_domain", "percentile_vs_test"]
    print(ev[cols].round(3).to_string(index=False), flush=True)
    print("\n--- error by domain membership ---", flush=True)
    print(summary.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
