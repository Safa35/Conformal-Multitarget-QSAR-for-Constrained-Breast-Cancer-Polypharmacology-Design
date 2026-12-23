"""ChEMBL bioactivity retrieval for the six breast-cancer targets.

Targets are resolved from stable UniProt accessions (not hard-coded ChEMBL ids)
so the pipeline stays valid across ChEMBL releases. Raw activity records are
stored verbatim; every filtering decision happens downstream in ``curate.py``
so that the data-attrition table of the paper can be reproduced exactly.

Endpoints used (ChEMBL REST, https://www.ebi.ac.uk/chembl/api/data):
    /target      -- accession -> target_chembl_id
    /activity    -- bioactivity records for a target
    /assay       -- assay confidence_score (target-assignment confidence)
    /document    -- publication year (for temporal splitting)
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://www.ebi.ac.uk/chembl/api/data"

# UniProt accessions of the six breast-cancer targets (stable identifiers).
TARGETS: dict[str, str] = {
    "CDK4": "P11802",    # cyclin-dependent kinase 4
    "ERBB2": "P04626",   # receptor tyrosine-protein kinase erbB-2 (HER2)
    "ESR1": "P03372",    # estrogen receptor alpha
    "MTOR": "P42345",    # serine/threonine-protein kinase mTOR
    "PARP1": "P09874",   # poly(ADP-ribose) polymerase 1
    "PIK3CA": "P42336",  # PI3-kinase p110-alpha subunit
}

ACTIVITY_FIELDS = [
    "molecule_chembl_id", "canonical_smiles", "target_chembl_id",
    "standard_type", "standard_relation", "standard_value", "standard_units",
    "pchembl_value", "activity_comment", "data_validity_comment",
    "potential_duplicate", "assay_chembl_id", "assay_type",
    "assay_description", "assay_variant_mutation", "bao_format",
    "document_chembl_id", "src_id", "activity_id",
]

_SESSION = requests.Session()
_SESSION.headers.update({"Accept": "application/json"})


def _get(endpoint: str, params: dict, tries: int = 4) -> dict:
    """GET one page with linear back-off; raises on persistent failure."""
    url = f"{BASE}/{endpoint}.json"
    for attempt in range(tries):
        try:
            r = _SESSION.get(url, params=params, timeout=120)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(3 * (attempt + 1))
                continue
            r.raise_for_status()
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{endpoint} failed after {tries} attempts: {params}")


def _paginate(endpoint: str, params: dict, key: str, page: int = 1000) -> list[dict]:
    """Collect every record of a filtered ChEMBL collection."""
    out: list[dict] = []
    params = dict(params, limit=page, offset=0)
    while True:
        payload = _get(endpoint, params)
        chunk = payload.get(key, [])
        out.extend(chunk)
        meta = payload.get("page_meta", {})
        if not meta.get("next") or not chunk:
            return out
        params["offset"] += page


def resolve_targets() -> pd.DataFrame:
    """Map each UniProt accession to its human SINGLE PROTEIN ChEMBL target."""
    rows = []
    for gene, acc in TARGETS.items():
        hits = _paginate(
            "target",
            {"target_components__accession": acc,
             "target_type": "SINGLE PROTEIN",
             "organism": "Homo sapiens"},
            "targets",
        )
        if not hits:
            raise RuntimeError(f"no ChEMBL target for {gene} ({acc})")
        # An accession maps to exactly one SINGLE PROTEIN entry in practice;
        # keep them all so the ambiguity, if any, is visible in the log.
        for h in hits:
            rows.append({
                "gene": gene, "uniprot": acc,
                "target_chembl_id": h["target_chembl_id"],
                "pref_name": h.get("pref_name"),
                "n_hits_for_accession": len(hits),
            })
    return pd.DataFrame(rows)


def fetch_activities(target_chembl_id: str, standard_type: str = "IC50") -> pd.DataFrame:
    """All activity records of one standard_type for one target (no filtering)."""
    recs = _paginate(
        "activity",
        {"target_chembl_id": target_chembl_id, "standard_type": standard_type},
        "activities",
    )
    if not recs:
        return pd.DataFrame(columns=ACTIVITY_FIELDS)
    df = pd.DataFrame(recs)
    for col in ACTIVITY_FIELDS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[ACTIVITY_FIELDS]


def fetch_assay_confidence(assay_ids: list[str], batch: int = 40) -> pd.DataFrame:
    """confidence_score per assay (9 = direct single-protein target assignment)."""
    rows = []
    uniq = sorted({a for a in assay_ids if isinstance(a, str)})
    for i in range(0, len(uniq), batch):
        sub = uniq[i:i + batch]
        recs = _paginate("assay", {"assay_chembl_id__in": ",".join(sub)}, "assays")
        for r in recs:
            rows.append({"assay_chembl_id": r["assay_chembl_id"],
                         "confidence_score": r.get("confidence_score"),
                         "assay_organism": r.get("assay_organism"),
                         "bao_label": r.get("bao_label")})
    return pd.DataFrame(rows)


def fetch_document_years(doc_ids: list[str], batch: int = 40) -> pd.DataFrame:
    """Publication year per document -- the basis of the temporal split."""
    rows = []
    uniq = sorted({d for d in doc_ids if isinstance(d, str)})
    for i in range(0, len(uniq), batch):
        sub = uniq[i:i + batch]
        recs = _paginate("document", {"document_chembl_id__in": ",".join(sub)}, "documents")
        for r in recs:
            rows.append({"document_chembl_id": r["document_chembl_id"],
                         "document_year": r.get("year"),
                         "journal": r.get("journal")})
    return pd.DataFrame(rows)


def fetch_all(outdir: str | Path = "data/raw", standard_type: str = "IC50") -> pd.DataFrame:
    """Retrieve raw activities + assay/document metadata for all six targets."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    tmap = resolve_targets()
    tmap.to_csv(outdir / "target_map.csv", index=False)

    frames = []
    for _, row in tmap.iterrows():
        df = fetch_activities(row["target_chembl_id"], standard_type)
        df["gene"] = row["gene"]
        df["uniprot"] = row["uniprot"]
        frames.append(df)
        print(f"{row['gene']:7s} {row['target_chembl_id']:12s} raw_activities={len(df)}", flush=True)

    raw = pd.concat(frames, ignore_index=True)
    conf = fetch_assay_confidence(raw["assay_chembl_id"].tolist())
    year = fetch_document_years(raw["document_chembl_id"].tolist())
    raw = raw.merge(conf, on="assay_chembl_id", how="left")
    raw = raw.merge(year, on="document_chembl_id", how="left")

    raw.to_parquet(outdir / f"raw_activities_{standard_type}.parquet", index=False)
    print(f"total raw records = {len(raw)}; assays = {len(conf)}; documents = {len(year)}", flush=True)
    return raw


if __name__ == "__main__":
    fetch_all()
