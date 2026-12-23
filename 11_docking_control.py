"""Off-target-class control for the docking scores.

The main docking run shows that Vina separates known potent from known weak
compounds on mTOR but not on PI3Kalpha. That leaves two very different
readings of the PI3Kalpha null result:

  (a) the scoring function has no resolution at all in this pocket, or
  (b) it resolves site-relevant chemotypes from unrelated ones, but cannot
      rank potency *within* kinase-inhibitor-like chemistry.

To tell them apart, potent compounds measured against ESR1 -- a nuclear
receptor, structurally unrelated to the PI3K/mTOR ATP site, and with no
measured activity on either design target -- are docked into both pockets.
If they score clearly worse than the PI3Kalpha actives, reading (b) holds and
the score still carries coarse site-relevance information; if they score the
same, reading (a) holds.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, "src")

import docking  # noqa: E402
from config import DESIGN_TARGETS  # noqa: E402

PROC = Path("data/processed")
OUT = Path("results/tables")
N_CONTROL = 30
SEED = 42


def main() -> None:
    mat = pd.read_parquet(PROC / "activity_matrix.parquet")
    sp = pd.read_parquet(PROC / "splits.parquet")
    rng = np.random.default_rng(SEED)

    # ESR1-potent compounds with no measurement on either design target
    off = (np.isfinite(mat["ESR1"].values) & (mat["ESR1"].values >= 8.0)
           & ~np.isfinite(mat["PIK3CA"].values) & ~np.isfinite(mat["MTOR"].values)
           & (sp["split_scaffold"].values == "test"))
    idx = np.flatnonzero(off)
    take = rng.choice(idx, size=min(N_CONTROL, len(idx)), replace=False)
    print(f"ESR1-potent, unmeasured on both design targets, in test split: "
          f"{len(idx)} available, docking {len(take)}", flush=True)

    rows = []
    for target in DESIGN_TARGETS:
        rec = docking.prepare_receptor(target)
        v = docking.make_vina(rec, cpu=8)
        t0 = time.time()
        for k, i in enumerate(take, 1):
            d = docking.dock_smiles(v, mat["std_smiles"].iloc[i])
            rows.append({"set": "off_target_class", "target": target,
                         "name": mat["inchikey"].iloc[i],
                         "smiles": mat["std_smiles"].iloc[i],
                         "esr1_pIC50": mat["ESR1"].iloc[i],
                         "score": d["score"], "status": d["status"],
                         "n_heavy": d.get("n_heavy", np.nan)})
            if k % 15 == 0:
                print(f"  {target} {k}/{len(take)} ({(time.time() - t0) / k:.1f}s/ligand)",
                      flush=True)

    ctrl = pd.DataFrame(rows)
    ctrl["ligand_efficiency"] = -ctrl["score"] / ctrl["n_heavy"]
    ctrl.to_csv(OUT / "docking_off_target_control.csv", index=False)

    main_scores = pd.read_csv(OUT / "docking_scores.csv")
    main_scores = main_scores[main_scores["status"] == "ok"]
    stats = []
    for target in DESIGN_TARGETS:
        act = main_scores.loc[(main_scores["target"] == target)
                              & (main_scores["set"] == "known_potent"), "score"].dropna()
        offs = ctrl.loc[(ctrl["target"] == target) & ctrl["score"].notna(), "score"]
        u, p = mannwhitneyu(act, offs, alternative="less")
        auc = 1.0 - u / (len(act) * len(offs))
        stats.append({"target": target, "n_on_target_potent": len(act),
                      "n_off_target_class": len(offs),
                      "mean_score_on_target": act.mean(),
                      "mean_score_off_target": offs.mean(),
                      "auc_on_vs_off_target": auc, "mannwhitney_p": p})
        print(f"[{target}] on-target potent {act.mean():.2f} vs off-target class "
              f"{offs.mean():.2f} kcal/mol  AUC={auc:.3f}  p={p:.3g}", flush=True)
    pd.DataFrame(stats).to_csv(OUT / "docking_off_target_validity.csv", index=False)


if __name__ == "__main__":
    main()
