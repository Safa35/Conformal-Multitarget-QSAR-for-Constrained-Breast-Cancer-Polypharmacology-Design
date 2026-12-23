"""Seed replicates for the central design claim.

NSGA-II is stochastic. The headline result -- that the hypervolume advantage of
unconstrained search disappears once uncertified designs are discounted -- rests
on comparing two runs, and a single run per condition cannot separate the effect
of the constraint from run-to-run variance. This script repeats both conditions
across independent seeds and reports the distribution, so the claim is made on
means with a spread rather than on one draw.

Everything except the seed and the constraint is shared: the same surrogate, the
same seed population, the same fragment library, the same budget, the same
hypervolume reference point.

Output: results/tables/design_seed_replicates.csv (one row per seed x condition)
        results/tables/design_seed_summary.csv   (mean/sd per condition + paired test)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, "src")

from config import DESIGN_GENERATIONS, DESIGN_POP, DESIGN_REF_POINT, DESIGN_TARGETS  # noqa: E402
from mol_design import (build_fragment_library, fit_surrogate, in_domain,  # noqa: E402
                        run_design)
from nsga2 import hypervolume_mc  # noqa: E402
from splits import _fp_matrix, tanimoto_block  # noqa: E402

PROC = Path("data/processed")
OUT = Path("results/tables")
SEEDS = (42, 43, 44, 45, 46)
REF = np.array(DESIGN_REF_POINT)


def internal_diversity(smiles: list[str]) -> float:
    if len(smiles) < 2:
        return float("nan")
    S = tanimoto_block(_fp_matrix(smiles), _fp_matrix(smiles))
    iu = np.triu_indices(len(smiles), k=1)
    return float(1.0 - S[iu].mean())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sur = fit_surrogate(split="scaffold")

    mat = pd.read_parquet(PROC / "activity_matrix.parquet")
    sp = pd.read_parquet(PROC / "splits.parquet")
    train = sp["split_scaffold"].values == "train"
    dual = mat[train & np.isfinite(mat["PIK3CA"]) & np.isfinite(mat["MTOR"])].copy()
    dual["dm"] = dual[list(DESIGN_TARGETS)].min(axis=1)
    dual = dual.sort_values("dm", ascending=False)
    seed_pool = dual["std_smiles"].head(DESIGN_POP).tolist()
    library = build_fragment_library(dual["std_smiles"].head(600).tolist())
    print(f"seed population={len(seed_pool)} fragment library={len(library)}", flush=True)

    rows = []
    for seed in SEEDS:
        for tag, constrained in (("constrained", True), ("unconstrained", False)):
            res = run_design(sur, seed_pool, library, ad_constrained=constrained,
                             n_generations=DESIGN_GENERATIONS, pop_size=DESIGN_POP,
                             seed=seed, tag=f"{tag}_s{seed}")
            tbl = res["pareto"]
            ad = in_domain(tbl, sur).values if hasattr(in_domain(tbl, sur), "values") \
                else in_domain(tbl, sur)
            F = np.column_stack([-tbl[f"pred_{DESIGN_TARGETS[0]}"], -tbl[f"pred_{DESIGN_TARGETS[1]}"],
                                 -tbl["qed"], tbl["sa"]])
            dual_pred = tbl[[f"pred_{t}" for t in DESIGN_TARGETS]].min(axis=1)
            dual_low = tbl[[f"lower_{t}" for t in DESIGN_TARGETS]].min(axis=1)
            rows.append({
                "seed": seed, "run": tag, "n_designs": len(tbl),
                "hv_all_designs": hypervolume_mc(F, REF, seed=42),
                "hv_in_domain_only": hypervolume_mc(F[ad], REF, seed=42) if ad.sum() else 0.0,
                "frac_in_domain": float(ad.mean()),
                "mean_dual_pred": float(dual_pred.mean()),
                "mean_dual_lower": float(dual_low.mean()),
                "mean_sim_to_train": float(tbl["sim_to_train"].mean()),
                "mean_qed": float(tbl["qed"].mean()), "mean_sa": float(tbl["sa"].mean()),
                "n_scaffolds": int(tbl["scaffold"].nunique()),
                "internal_diversity": internal_diversity(tbl["smiles"].tolist()),
            })
            print(f"  seed={seed} {tag:13s} hv_all={rows[-1]['hv_all_designs']:.2f} "
                  f"hv_in_domain={rows[-1]['hv_in_domain_only']:.2f} "
                  f"frac_in_domain={rows[-1]['frac_in_domain']:.2f}", flush=True)

    rep = pd.DataFrame(rows)
    rep.to_csv(OUT / "design_seed_replicates.csv", index=False)

    num = rep.select_dtypes(include=[np.number]).columns.drop("seed")
    summary = rep.groupby("run")[list(num)].agg(["mean", "std"]).round(4)
    summary.to_csv(OUT / "design_seed_summary.csv")

    print("\n--- mean (sd) over seeds ---", flush=True)
    for metric in ("hv_all_designs", "hv_in_domain_only", "frac_in_domain",
                   "mean_dual_pred", "mean_dual_lower", "mean_sim_to_train"):
        line = "  ".join(
            f"{r}: {rep.loc[rep.run == r, metric].mean():.3f} "
            f"({rep.loc[rep.run == r, metric].std():.3f})"
            for r in ("constrained", "unconstrained"))
        print(f"{metric:22s} {line}", flush=True)

    print("\n--- paired tests across seeds (n=%d) ---" % len(SEEDS), flush=True)
    for metric in ("hv_all_designs", "hv_in_domain_only", "frac_in_domain", "mean_dual_pred"):
        c = rep.loc[rep.run == "constrained", metric].values
        u = rep.loc[rep.run == "unconstrained", metric].values
        st, p = wilcoxon(c, u)
        print(f"  {metric:22s} constrained-minus-unconstrained mean "
              f"{np.mean(c - u):+.3f}  Wilcoxon p={p:.4f}", flush=True)


if __name__ == "__main__":
    main()
