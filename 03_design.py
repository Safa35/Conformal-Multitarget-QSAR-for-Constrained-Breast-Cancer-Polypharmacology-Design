"""Phase 3 driver: AD-constrained vs unconstrained multi-objective design.

Both runs share the surrogate, the seed population, the fragment library, the
random seed and the evaluation budget. They differ only in whether the
applicability domain acts as a feasibility constraint, which is what makes the
comparison a controlled experiment rather than two separate searches.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

sys.path.insert(0, "src")

from mol_design import (DESIGN_TARGETS, DesignProblem, ad_threshold_table,  # noqa: E402
                        build_fragment_library, fit_surrogate, in_domain, run_design)
from nsga2 import hypervolume_mc  # noqa: E402
from splits import _fp_matrix, max_tanimoto_to_set, tanimoto_block  # noqa: E402

PROC = Path("data/processed")
OUT = Path("results/tables")
from config import DESIGN_GENERATIONS, DESIGN_POP, DESIGN_REF_POINT, SEED  # noqa: E402

N_GEN = int(sys.argv[1]) if len(sys.argv) > 1 else DESIGN_GENERATIONS
POP = int(sys.argv[2]) if len(sys.argv) > 2 else DESIGN_POP
REF = np.array(DESIGN_REF_POINT)


def internal_diversity(smiles: list[str]) -> float:
    """1 - mean pairwise Tanimoto similarity within a set."""
    if len(smiles) < 2:
        return np.nan
    fp = _fp_matrix(smiles)
    S = tanimoto_block(fp, fp)
    iu = np.triu_indices(len(smiles), k=1)
    return float(1.0 - S[iu].mean())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("fitting conformalized surrogate (scaffold split)", flush=True)
    sur = fit_surrogate(split="scaffold")
    ad_threshold_table(sur).to_csv(OUT / "ad_thresholds.csv", index=False)

    mat = pd.read_parquet(PROC / "activity_matrix.parquet")
    sp = pd.read_parquet(PROC / "splits.parquet")
    ext = pd.read_csv(PROC / "external_dual_inhibitors.csv")
    is_ext = mat["inchikey"].isin(set(ext["inchikey"])).values

    # dual-measured training compounds define seeds and the fragment library
    dual = mat[np.isfinite(mat["PIK3CA"]) & np.isfinite(mat["MTOR"])
               & (sp["split_scaffold"].values == "train") & ~is_ext].copy()
    dual["dual_min"] = dual[["PIK3CA", "MTOR"]].min(axis=1)
    dual = dual.sort_values("dual_min", ascending=False)
    seeds = dual["std_smiles"].head(POP).tolist()
    lib_source = dual["std_smiles"].head(600).tolist()
    library = build_fragment_library(lib_source)
    print(f"dual-measured train compounds={len(dual)}  seeds={len(seeds)}  "
          f"BRICS fragments={len(library)}", flush=True)

    runs = {}
    for tag, constrained in (("constrained", True), ("unconstrained", False)):
        runs[tag] = run_design(sur, seeds, library, ad_constrained=constrained,
                               n_generations=N_GEN, pop_size=POP, seed=SEED, tag=tag)

    # ---------------- comparison of the two runs ----------------
    rows, designs = [], []
    for tag, res in runs.items():
        tbl = res["pareto"].copy()
        tbl["run"] = tag
        front = tbl[tbl["rank"] == 0]
        F_feasible = res["F"][res["G"] <= 0]
        # one definition of domain membership, shared with the constraint
        in_ad = in_domain(tbl, sur)
        tbl["in_ad"] = in_ad
        designs.append(tbl)
        rows.append({
            "run": tag,
            "n_generations": N_GEN, "pop_size": POP,
            "unique_molecules_evaluated": res["problem"].n_evaluated,
            "hypervolume_feasible": hypervolume_mc(F_feasible, REF, seed=SEED),
            "hypervolume_all": hypervolume_mc(res["F"], REF, seed=SEED),
            "front_size": int(len(front)),
            "frac_in_ad": float(in_ad.mean()),
            "internal_diversity": internal_diversity(tbl["smiles"].tolist()),
            "novelty_max_sim_to_train": float(tbl["sim_to_train"].mean()),
            **{f"mean_pred_{t}": float(tbl[f"pred_{t}"].mean()) for t in DESIGN_TARGETS},
            **{f"mean_lower_{t}": float(tbl[f"lower_{t}"].mean()) for t in DESIGN_TARGETS},
            **{f"max_pred_{t}": float(tbl[f"pred_{t}"].max()) for t in DESIGN_TARGETS},
            **{f"max_lower_{t}": float(tbl[f"lower_{t}"].max()) for t in DESIGN_TARGETS},
            **{f"mean_width_{t}": float(tbl[f"width_{t}"].mean()) for t in DESIGN_TARGETS},
            "mean_qed": float(tbl["qed"].mean()), "mean_sa": float(tbl["sa"].mean()),
            "n_unique_scaffolds": int(tbl["scaffold"].nunique()),
        })
    pd.DataFrame(rows).to_csv(OUT / "design_run_comparison.csv", index=False)
    all_designs = pd.concat(designs, ignore_index=True)
    all_designs.to_csv(OUT / "designed_molecules.csv", index=False)

    conv = pd.concat([
        pd.DataFrame({"run": tag, "generation": res["history"].generation,
                      "hypervolume": res["history"].hypervolume,
                      "n_feasible": res["history"].n_feasible})
        for tag, res in runs.items()], ignore_index=True)
    conv.to_csv(OUT / "design_convergence.csv", index=False)

    # ---------------- retrospective external validation ----------------
    problem = DesignProblem(sur, ad_constrained=True)
    ext_in_matrix = mat[is_ext].merge(ext[["inchikey", "query", "pref_name"]], on="inchikey")
    ev = problem.table(ext_in_matrix["std_smiles"].tolist())
    ev = ev.merge(ext_in_matrix[["std_smiles", "query", "PIK3CA", "MTOR"]],
                  left_on="smiles", right_on="std_smiles", how="left")
    ev = ev.rename(columns={"PIK3CA": "true_PIK3CA", "MTOR": "true_MTOR"})
    for t in DESIGN_TARGETS:
        ev[f"error_{t}"] = ev[f"pred_{t}"] - ev[f"true_{t}"]
        ev[f"covered_{t}"] = ((ev[f"true_{t}"] >= ev[f"pred_{t}"] - ev[f"width_{t}"] / 2) &
                              (ev[f"true_{t}"] <= ev[f"pred_{t}"] + ev[f"width_{t}"] / 2))

    # where do the known dual inhibitors rank among held-out test compounds?
    test_idx = np.flatnonzero(sp["split_scaffold"].values == "test")
    X_test = np.load(PROC / "X_features.npy")[test_idx]
    p_test = sur.predict(X_test)
    dual_test = np.minimum(p_test["PIK3CA"], p_test["MTOR"])
    ev["pred_dual_min"] = ev[[f"pred_{t}" for t in DESIGN_TARGETS]].min(axis=1)
    ev["percentile_vs_test"] = [
        float((dual_test < v).mean() * 100) for v in ev["pred_dual_min"]]
    ev["percentile_vs_designs"] = [
        float((all_designs.query("run == 'constrained'")[
            [f"pred_{t}" for t in DESIGN_TARGETS]].min(axis=1) < v).mean() * 100)
        for v in ev["pred_dual_min"]]
    ev.drop(columns=["std_smiles"]).to_csv(OUT / "external_validation.csv", index=False)

    print("\n--- run comparison ---", flush=True)
    print(pd.DataFrame(rows)[["run", "hypervolume_feasible", "frac_in_ad",
                              "mean_pred_PIK3CA", "mean_lower_PIK3CA",
                              "mean_pred_MTOR", "mean_lower_MTOR",
                              "mean_width_PIK3CA", "internal_diversity",
                              "n_unique_scaffolds"]].round(3).to_string(index=False))
    print("\n--- external dual inhibitors ---", flush=True)
    cols = ["query", "true_PIK3CA", "pred_PIK3CA", "true_MTOR", "pred_MTOR",
            "sim_to_train", "percentile_vs_test", "violation"]
    print(ev[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
