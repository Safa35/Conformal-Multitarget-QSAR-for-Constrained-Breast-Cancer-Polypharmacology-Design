"""Structure-based corroboration of the surrogate models and the designs.

Four ligand sets are docked into the PI3Kalpha and mTOR ATP sites:

  known_potent    held-out test compounds with measured pIC50 >= 8
  known_weak      held-out test compounds with measured pIC50 <= 5.5
  clinical_dual   the eight clinical dual PI3K/mTOR inhibitors
  design_*        the molecules produced by the constrained and the
                  unconstrained optimizer runs

The sets answer different questions, in this order:

1. Does docking discriminate at all on these two targets? Without separation
   between known potent and known weak compounds, a docking score for a
   designed molecule carries no information. This is checked first and
   reported whatever the answer.
2. Where do the clinical dual inhibitors fall? They anchor the scale.
3. Do the designs reach that range, and does the applicability-domain
   constraint matter physically? The constrained and unconstrained runs are
   scored identically, so if the constraint only bought agreement with the
   surrogate's own bias, the two runs should dock alike.

Docking score depends strongly on molecular size, so ligand efficiency
(-score / heavy atoms) is reported alongside the raw score and every
cross-set comparison is made on both.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, "src")

import docking  # noqa: E402
from config import DESIGN_TARGETS  # noqa: E402

PROC = Path("data/processed")
OUT = Path("results/tables")
N_KNOWN = 30          # potent and weak compounds sampled per target
N_DESIGNS = 40        # top designs per run, by predicted dual activity
POTENT_CUT, WEAK_CUT = 8.0, 5.5
SEED = 42


def ligand_sets() -> pd.DataFrame:
    """Assemble every molecule to dock, with its provenance and known labels."""
    mat = pd.read_parquet(PROC / "activity_matrix.parquet")
    sp = pd.read_parquet(PROC / "splits.parquet")
    ext = pd.read_csv(PROC / "external_dual_inhibitors.csv")
    des = pd.read_csv(OUT / "designed_molecules.csv")
    rng = np.random.default_rng(SEED)
    rows = []

    is_test = sp["split_scaffold"].values == "test"
    for t in DESIGN_TARGETS:
        y = mat[t].values
        for label, mask in (("known_potent", is_test & (y >= POTENT_CUT)),
                            ("known_weak", is_test & (y <= WEAK_CUT))):
            idx = np.flatnonzero(mask & np.isfinite(y))
            take = rng.choice(idx, size=min(N_KNOWN, len(idx)), replace=False)
            for i in take:
                rows.append({"set": label, "target": t, "name": mat["inchikey"].iloc[i],
                             "smiles": mat["std_smiles"].iloc[i], "measured_pIC50": y[i]})

    for _, r in ext.iterrows():
        for t in DESIGN_TARGETS:
            rows.append({"set": "clinical_dual", "target": t, "name": r["query"],
                         "smiles": r["std_smiles"],
                         "measured_pIC50": float(mat.loc[mat["inchikey"] == r["inchikey"], t].iloc[0])
                         if (mat["inchikey"] == r["inchikey"]).any() else np.nan})

    for run, g in des.groupby("run"):
        # The decision-relevant subset: the molecules a practitioner would take
        # forward from each run, i.e. the highest predicted dual activity. This
        # is the harshest test for the constrained run, because the
        # unconstrained run's top picks are precisely its most over-optimistic
        # (least certified) molecules.
        g = g.assign(_dual=g[[f"pred_{t}" for t in DESIGN_TARGETS]].min(axis=1))
        g = g.nlargest(N_DESIGNS, "_dual")
        for i, r in g.reset_index(drop=True).iterrows():
            for t in DESIGN_TARGETS:
                rows.append({"set": f"design_{run}", "target": t,
                             "name": f"{run}_{i:03d}", "smiles": r["smiles"],
                             "measured_pIC50": np.nan,
                             "pred_pIC50": r[f"pred_{t}"], "in_ad": bool(r["in_ad"]),
                             "sim_to_train": r["sim_to_train"]})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lig = ligand_sets()
    print("ligands to dock:", lig.groupby(["set", "target"]).size().to_dict(), flush=True)

    control, results = {}, []
    pi103 = [x["descriptor"] for x in json.load(open("data/structures/X6K.json"))
             ["pdbx_chem_comp_descriptor"]
             if x["type"] == "SMILES_CANONICAL" and x["program"] == "OpenEye OEToolkits"][0]

    for target in DESIGN_TARGETS:
        rec = docking.prepare_receptor(target)
        v = docking.make_vina(rec, cpu=8)

        # redocking control, recorded with the results rather than assumed
        out = docking.dock_smiles(v, pi103, want_pose=True)
        rmsd = docking.symmetric_rmsd_to_reference(
            docking.pose_heavy_coords(out["pose_pdbqt"]), rec.ref_xyz)
        control[target] = {"pdb": docking.RECEPTORS[target]["pdb"],
                           "exhaustiveness": docking.EXHAUSTIVENESS,
                           "n_poses": docking.N_POSES, "vina_seed": docking.VINA_SEED,
                           "chain": docking.RECEPTORS[target]["chain"],
                           "reference_ligand": "X6K (PI-103)",
                           "box_center": list(rec.center), "box_side_A": rec.size[0],
                           "redock_score": out["score"], "redock_rmsd_A": rmsd}
        print(f"[{target}] redock PI-103: score={out['score']:.2f} rmsd={rmsd:.2f} A", flush=True)

        sub = lig[lig["target"] == target]
        t0 = time.time()
        for k, (_, r) in enumerate(sub.iterrows(), 1):
            d = docking.dock_smiles(v, r["smiles"])
            rec_out = r.to_dict()
            rec_out.update({"score": d["score"], "status": d["status"],
                            "n_heavy": d.get("n_heavy", np.nan)})
            results.append(rec_out)
            if k % 25 == 0 or k == len(sub):
                # partial save: a 2-hour run should not be all-or-nothing
                pd.DataFrame(results).to_csv(OUT / "docking_scores_partial.csv", index=False)
                print(f"  {target} {k}/{len(sub)}  ({(time.time() - t0) / k:.1f}s/ligand, "
                      f"eta {(len(sub) - k) * (time.time() - t0) / k / 60:.0f} min)", flush=True)

    res = pd.DataFrame(results)
    res["ligand_efficiency"] = -res["score"] / res["n_heavy"]
    res.to_csv(OUT / "docking_scores.csv", index=False)
    json.dump(control, open(OUT / "docking_setup.json", "w"), indent=1)
    ok = res["status"].eq("ok")
    print(f"\ndocked {int(ok.sum())}/{len(res)} successfully", flush=True)

    # ---- analysis ---------------------------------------------------------
    stats = []
    for target in DESIGN_TARGETS:
        d = res[ok & (res["target"] == target)]
        pot = d.loc[d["set"] == "known_potent", "score"].dropna()
        weak = d.loc[d["set"] == "known_weak", "score"].dropna()
        u, p = mannwhitneyu(pot, weak, alternative="less")   # potent = more negative
        auc = 1.0 - u / (len(pot) * len(weak))               # AUC for score ranking actives first
        known = d[d["set"].isin(["known_potent", "known_weak"])]
        rho, prho = spearmanr(known["score"], known["measured_pIC50"])
        for metric in ("score", "ligand_efficiency"):
            uu, pp = mannwhitneyu(d.loc[d["set"] == "known_potent", metric].dropna(),
                                 d.loc[d["set"] == "known_weak", metric].dropna(),
                                 alternative="less" if metric == "score" else "greater")
            n1 = d["set"].eq("known_potent").sum()
            n2 = d["set"].eq("known_weak").sum()
            a = (1.0 - uu / (n1 * n2)) if metric == "score" else (uu / (n1 * n2))
            stats.append({"target": target, "metric": metric, "auc_potent_vs_weak": a,
                          "mannwhitney_p": pp, "n_potent": int(n1), "n_weak": int(n2)})
        stats[-2].update({"spearman_score_vs_measured": rho, "spearman_p": prho})
        print(f"[{target}] AUC(potent vs weak) = {auc:.3f}  p = {p:.2e}  "
              f"Spearman(score, measured pIC50) = {rho:+.3f}", flush=True)

    pd.DataFrame(stats).to_csv(OUT / "docking_validity.csv", index=False)

    # set-level summary, per target
    summ = (res[ok].groupby(["target", "set"])
            .agg(n=("score", "size"), mean_score=("score", "mean"),
                 sd_score=("score", "std"), median_score=("score", "median"),
                 mean_LE=("ligand_efficiency", "mean"),
                 mean_heavy=("n_heavy", "mean"))
            .round(3).reset_index())
    summ.to_csv(OUT / "docking_by_set.csv", index=False)
    print("\n--- score by ligand set ---", flush=True)
    print(summ.to_string(index=False), flush=True)

    # designs: does the surrogate agree with the force field, and does AD matter?
    drows = []
    for target in DESIGN_TARGETS:
        d = res[ok & (res["target"] == target) & res["set"].str.startswith("design_")]
        for metric in ("score", "ligand_efficiency"):
            c = d.loc[d["set"] == "design_constrained", metric].dropna()
            u_ = d.loc[d["set"] == "design_unconstrained", metric].dropna()
            alt = "less" if metric == "score" else "greater"
            st, pv = mannwhitneyu(c, u_, alternative=alt)
            drows.append({"target": target, "metric": metric,
                          "constrained_mean": c.mean(), "unconstrained_mean": u_.mean(),
                          "difference": c.mean() - u_.mean(),
                          "mannwhitney_p": pv, "n_constrained": len(c), "n_unconstrained": len(u_)})
        rho, pv = spearmanr(d["pred_pIC50"], -d["score"])
        drows[-2].update({"spearman_pred_vs_negscore": rho, "spearman_p": pv})
    pd.DataFrame(drows).to_csv(OUT / "docking_design_comparison.csv", index=False)
    print("\n--- designs: constrained vs unconstrained ---", flush=True)
    print(pd.DataFrame(drows).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
