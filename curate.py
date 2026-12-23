"""Curation of raw ChEMBL IC50 records into a multi-target pIC50 matrix.

The filter cascade is deliberately explicit and ordered: every stage records
how many activity records and how many distinct compounds survive it, which is
what the data-attrition figure of the paper reports.

Design decisions that differ from the common `drop_duplicates(smiles)` recipe:

* Replicate measurements are AGGREGATED (median pIC50 per compound-target),
  not arbitrarily reduced to whichever row appears first. Compounds whose
  replicate spread exceeds ``max_replicate_range`` log units are discarded as
  irreproducible rather than silently averaged.
* Assay heterogeneity is controlled: only assays with ChEMBL
  ``confidence_score >= 8`` (direct single-protein assignment) are kept, and
  binding/functional assay type is retained as metadata so the mixture of, for
  example, autophosphorylation and proliferation IC50 values is visible.
* Structures are standardized (largest organic fragment, neutralized,
  stereochemistry-preserving canonical SMILES) and deduplicated on InChIKey,
  so salt/parent pairs collapse to one compound.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

from config import IC50_RANGE_NM, MAX_REPLICATE_RANGE, MIN_ASSAY_CONFIDENCE, MW_RANGE

# Curation thresholds: single source is src/config.py (documented in Methods).
MIN_CONFIDENCE = MIN_ASSAY_CONFIDENCE   # ChEMBL assay target-assignment confidence
NM_LOW, NM_HIGH = IC50_RANGE_NM         # plausible IC50 window in nM
MW_LOW, MW_HIGH = 150.0, 900.0
ALLOWED_ELEMENTS = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I"}


@dataclass
class AttritionLog:
    """Ordered record of how many rows/compounds survive each filter."""
    rows: list[dict] = field(default_factory=list)

    def add(self, stage: str, df: pd.DataFrame, note: str = "") -> None:
        self.rows.append({
            "stage": stage,
            "n_records": len(df),
            "n_compounds": df["molecule_chembl_id"].nunique() if len(df) else 0,
            "note": note,
        })

    def frame(self) -> pd.DataFrame:
        out = pd.DataFrame(self.rows)
        out["records_removed"] = -out["n_records"].diff().fillna(0).astype(int)
        return out


# --------------------------------------------------------------------------
# structure standardization
# --------------------------------------------------------------------------
_LFC = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()


def standardize_smiles(smiles: str) -> tuple[str | None, str | None]:
    """Return (canonical SMILES, InChIKey) of the standardized parent, or (None, None)."""
    if not isinstance(smiles, str) or not smiles:
        return None, None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    try:
        mol = rdMolStandardize.Cleanup(mol)
        mol = _LFC.choose(mol)
        mol = _UNCHARGER.uncharge(mol)
        Chem.SanitizeMol(mol)
    except Exception:
        return None, None
    if mol.GetNumHeavyAtoms() == 0:
        return None, None
    return Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol)


def _passes_structure_filters(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    if not MW_LOW <= Descriptors.MolWt(mol) <= MW_HIGH:
        return False
    if not any(a.GetSymbol() == "C" for a in mol.GetAtoms()):  # inorganic
        return False
    return all(a.GetSymbol() in ALLOWED_ELEMENTS for a in mol.GetAtoms())


# --------------------------------------------------------------------------
# curation cascade
# --------------------------------------------------------------------------
def curate(
    raw: pd.DataFrame,
    min_confidence: int = MIN_CONFIDENCE,
    max_replicate_range: float = MAX_REPLICATE_RANGE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Curate raw activities; returns (long activity table, attrition log)."""
    log = AttritionLog()
    df = raw.copy()
    log.add("raw ChEMBL IC50 records", df)

    df = df[df["standard_value"].notna() & df["canonical_smiles"].notna()]
    log.add("has value and structure", df)

    df = df[df["standard_units"] == "nM"]
    log.add("standard_units == nM", df)

    df = df[df["standard_relation"] == "="]
    log.add("exact relation (=)", df, "censored '>' / '<' records removed")

    df = df[df["data_validity_comment"].isna()]
    log.add("no data_validity_comment", df, "drops outside-typical-range, potential author error")

    df = df[df["activity_comment"].isna() |
            ~df["activity_comment"].astype(str).str.lower().isin(
                ["inconclusive", "not active", "inactive", "not determined", "unspecified"])]
    log.add("no inconclusive comment", df)

    df["confidence_score"] = pd.to_numeric(df["confidence_score"], errors="coerce")
    df = df[df["confidence_score"] >= min_confidence]
    log.add(f"assay confidence >= {min_confidence}", df, "direct single-protein assignment")

    df = df[df["assay_variant_mutation"].isna()]
    log.add("wild-type assays only", df, "mutant-variant assays removed")

    df["standard_value"] = pd.to_numeric(df["standard_value"], errors="coerce")
    df = df[df["standard_value"].between(NM_LOW, NM_HIGH, inclusive="both")]
    log.add("IC50 within plausible range", df, f"{NM_LOW} - {NM_HIGH:g} nM")

    # pIC50 = -log10(IC50 in M).  Computed from standard_value, then verified
    # against ChEMBL's own pchembl_value where present.
    df["pIC50"] = -np.log10(df["standard_value"] * 1e-9)
    ref = pd.to_numeric(df["pchembl_value"], errors="coerce")
    mism = (ref.notna() & (ref - df["pIC50"]).abs().gt(0.05)).sum()
    log.add("pIC50 computed", df, f"{mism} rows disagree with ChEMBL pchembl_value by >0.05")

    # structure standardization
    uniq = df[["canonical_smiles"]].drop_duplicates()
    std = uniq["canonical_smiles"].map(standardize_smiles)
    uniq["std_smiles"] = [s for s, _ in std]
    uniq["inchikey"] = [k for _, k in std]
    df = df.merge(uniq, on="canonical_smiles", how="left")
    df = df[df["std_smiles"].notna()]
    log.add("standardized structures", df, "largest fragment, neutralized, InChIKey")

    ok = {s for s in df["std_smiles"].unique() if _passes_structure_filters(s)}
    df = df[df["std_smiles"].isin(ok)]
    log.add("drug-like element/MW filter", df, f"MW {MW_LOW:g}-{MW_HIGH:g}, organic, allowed elements")

    # replicate aggregation per (compound, target)
    grp = df.groupby(["inchikey", "gene"])
    agg = grp.agg(
        pIC50=("pIC50", "median"),
        pIC50_min=("pIC50", "min"),
        pIC50_max=("pIC50", "max"),
        n_measurements=("pIC50", "size"),
        std_smiles=("std_smiles", "first"),
        molecule_chembl_id=("molecule_chembl_id", "first"),
        assay_types=("assay_type", lambda s: "|".join(sorted(set(s.dropna())))),
        first_year=("document_year", "min"),
        last_year=("document_year", "max"),
        n_documents=("document_chembl_id", "nunique"),
    ).reset_index()
    agg["replicate_range"] = agg["pIC50_max"] - agg["pIC50_min"]
    log.add("aggregated to compound-target pairs", agg, "median pIC50 per pair")

    agg = agg[agg["replicate_range"] <= max_replicate_range]
    log.add(f"replicate range <= {max_replicate_range} log", agg, "irreproducible pairs removed")

    return agg.reset_index(drop=True), log.frame()


def to_matrix(activities: pd.DataFrame, genes: list[str]) -> pd.DataFrame:
    """Compound x target sparse pIC50 matrix (NaN = not measured)."""
    mat = activities.pivot_table(index="inchikey", columns="gene", values="pIC50")
    mat = mat.reindex(columns=genes)
    smi = activities.drop_duplicates("inchikey").set_index("inchikey")["std_smiles"]
    yr = activities.groupby("inchikey")["first_year"].min()
    mat.insert(0, "std_smiles", smi.reindex(mat.index))
    mat.insert(1, "first_year", yr.reindex(mat.index))
    mat["n_targets_measured"] = mat[genes].notna().sum(axis=1)
    return mat.reset_index()


def overlap_matrix(mat: pd.DataFrame, genes: list[str]) -> pd.DataFrame:
    """Pairwise count of compounds measured against both targets."""
    present = mat[genes].notna().astype(int)
    return pd.DataFrame(present.T.values @ present.values, index=genes, columns=genes)


def run(raw_path: str | Path = "data/raw/raw_activities_IC50.parquet",
        outdir: str | Path = "data/processed") -> dict[str, pd.DataFrame]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(raw_path)
    genes = sorted(raw["gene"].unique())

    acts, attrition = curate(raw)
    mat = to_matrix(acts, genes)
    ovl = overlap_matrix(mat, genes)

    acts.to_parquet(outdir / "activities_curated.parquet", index=False)
    mat.to_parquet(outdir / "activity_matrix.parquet", index=False)
    attrition.to_csv(outdir / "attrition_log.csv", index=False)
    ovl.to_csv(outdir / "target_overlap.csv")
    return {"activities": acts, "matrix": mat, "attrition": attrition, "overlap": ovl}


if __name__ == "__main__":
    out = run()
    print(out["attrition"].to_string(index=False))
    print()
    print(out["overlap"].to_string())
