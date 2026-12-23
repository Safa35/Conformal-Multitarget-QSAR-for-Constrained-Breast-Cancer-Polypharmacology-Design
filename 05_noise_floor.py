"""Inter-laboratory reproducibility of the curated IC50 data.

A QSAR model cannot be more accurate than the data it is fitted to. This
script estimates assay reproducibility directly from ChEMBL: for every
compound-target pair measured more than once, it reports the spread of the
independent measurements, which gives the conformal interval widths a physical
interpretation.

Two cautions about reading the numbers, both reported rather than glossed:

* The half-spread measures scatter BETWEEN individual measurements. The models
  regress on the MEDIAN of a pair's replicates, whose sampling error is smaller
  by roughly a factor of sqrt(n). The RMS half-spread is therefore an estimate
  of single-measurement reproducibility and an upper bound on the label noise
  the model actually faces -- not a strict lower bound on attainable RMSE.
* The statistic is computed over ALL replicated pairs, including the ones the
  training filter discards. Restricted to retained pairs it is far smaller, but
  that restriction is a selection effect of the filter itself, so both figures
  are reported and neither is used alone.

It also documents which reference compounds the replicate-consistency filter
removes; whether the most-studied compounds really carry the widest spread is
computed here (see the per-replicate-count table), not assumed.

Implementation note: the unfiltered aggregation is obtained by calling the
same curation cascade with an infinite replicate-range tolerance, so no
duplicate logic exists in this file.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")

from curate import MAX_REPLICATE_RANGE, curate  # noqa: E402

RAW = Path("data/raw/raw_activities_IC50.parquet")
PROC = Path("data/processed")
OUT = Path("results/tables")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(RAW)
    pairs, _ = curate(raw, max_replicate_range=np.inf)
    pairs.to_parquet(PROC / "pairs_unfiltered.parquet", index=False)

    rep = pairs[pairs["n_measurements"] > 1].copy()
    # right=False -> [2,3) is "2", [3,5) is "3-4", [5,10) is "5-9", [10, inf) is ">=10"
    bins = [2, 3, 5, 10, 10**6]
    labels = ["2", "3-4", "5-9", ">=10"]
    rep["n_bin"] = pd.cut(rep["n_measurements"], bins=bins, labels=labels, right=False)

    by_bin = rep.groupby("n_bin", observed=True).agg(
        n_pairs=("replicate_range", "size"),
        median_range=("replicate_range", "median"),
        mean_range=("replicate_range", "mean"),
        p90_range=("replicate_range", lambda s: float(np.quantile(s, 0.90))),
        frac_above_1log=("replicate_range", lambda s: float((s > 1.0).mean())),
    ).reset_index()

    by_target = rep.groupby("gene").agg(
        n_replicated_pairs=("replicate_range", "size"),
        median_range=("replicate_range", "median"),
        frac_above_1log=("replicate_range", lambda s: float((s > 1.0).mean())),
    ).reset_index()

    # Implied noise floor. Half the spread between independent measurements of
    # the same compound-target pair is the scale of the error a model faces on
    # that pair no matter how good it is. Two estimates are reported: the RMS
    # half-range (comparable to an RMSE) and the median half-range (robust to
    # the heavily-remeasured reference compounds that dominate the tail).
    def _floor(sub: pd.DataFrame, label: str) -> dict:
        half = sub["replicate_range"] / 2.0
        return {
            "subset": label,
            "n_replicated_pairs": int(len(sub)),
            "median_replicate_range_log": float(sub["replicate_range"].median()),
            "mean_replicate_range_log": float(sub["replicate_range"].mean()),
            "frac_pairs_above_1log": float((sub["replicate_range"] > 1.0).mean()),
            "rms_half_range_log": float(np.sqrt(np.mean(half ** 2))),
            "median_half_range_log": float(half.median()),
        }

    retained = rep[rep["replicate_range"] <= MAX_REPLICATE_RANGE]
    floor = pd.DataFrame([
        _floor(rep, "all replicated pairs"),
        _floor(retained, f"retained (range <= {MAX_REPLICATE_RANGE} log)"),
    ])
    floor["filter_threshold_log"] = MAX_REPLICATE_RANGE
    floor["pairs_removed_by_filter"] = int(
        (rep["replicate_range"] > MAX_REPLICATE_RANGE).sum())

    by_bin.to_csv(OUT / "noise_floor_by_replicate_count.csv", index=False)
    by_target.to_csv(OUT / "noise_floor_by_target.csv", index=False)
    floor.to_csv(OUT / "noise_floor_summary.csv", index=False)

    # which reference compounds does the filter remove?
    ext = pd.read_csv(PROC / "external_dual_inhibitors.csv")
    ref = pairs[pairs["inchikey"].isin(set(ext["inchikey"]))].merge(
        ext[["inchikey", "query"]], on="inchikey")
    ref = ref[["query", "gene", "n_measurements", "pIC50", "pIC50_min", "pIC50_max",
               "replicate_range", "n_documents"]].sort_values(
                   ["query", "gene"]).reset_index(drop=True)
    ref["removed_by_filter"] = ref["replicate_range"] > MAX_REPLICATE_RANGE
    ref.to_csv(OUT / "reference_compound_replicates.csv", index=False)

    print(by_bin.round(3).to_string(index=False), flush=True)
    print("\n--- per target ---", flush=True)
    print(by_target.round(3).to_string(index=False), flush=True)
    print("\n--- summary ---", flush=True)
    print(floor.round(3).to_string(index=False), flush=True)
    print("\n--- reference compounds with >1 measurement ---", flush=True)
    print(ref[ref["n_measurements"] > 1].round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
