"""Clinically studied dual PI3K/mTOR inhibitors as an external validation set.

These compounds define the design goal of the optimization stage (simultaneous
PIK3CA and MTOR inhibition), so they are removed from every training set and
used only to ask a retrospective question: does the framework rank known dual
inhibitors highly without ever having been trained on them?

Structures are NOT written into this file. Each name is resolved through the
ChEMBL molecule search endpoint at run time and the returned identifier,
preferred name and structure are cached, so the reference set is traceable to
a database record rather than to an author's recollection.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests
from rdkit import Chem, RDLogger

from curate import standardize_smiles

RDLogger.DisableLog("rdApp.*")
BASE = "https://www.ebi.ac.uk/chembl/api/data"

# Clinical-stage dual PI3K/mTOR inhibitors (INN or development code).
DUAL_INHIBITORS = [
    "dactolisib", "gedatolisib", "apitolisib", "omipalisib", "voxtalisib",
    "samotolisib", "bimiralisib", "paxalisib", "PF-04691502",
]


def _normalize(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def _search_molecule(name: str) -> dict | None:
    """Resolve one compound name via ChEMBL search, verified against synonyms.

    A hit is accepted only if the query string matches the preferred name or
    one of the registered synonyms. Fuzzy search alone is not enough: querying
    a development code such as 'PKI-587' otherwise returns the unrelated
    'PKI-166', which would silently corrupt the reference set.
    """
    try:
        r = requests.get(f"{BASE}/molecule/search.json",
                         params={"q": name, "limit": 10},
                         headers={"Accept": "application/json"}, timeout=120)
        if r.status_code != 200:
            return None
        hits = r.json().get("molecules", [])
    except requests.RequestException:
        return None

    key = _normalize(name)
    for h in hits:
        smi = (h.get("molecule_structures") or {}).get("canonical_smiles")
        if not smi:
            continue
        names = {_normalize(h.get("pref_name") or "")}
        names |= {_normalize(s.get("molecule_synonym", ""))
                  for s in (h.get("molecule_synonyms") or [])}
        names |= {_normalize(s.get("synonyms", ""))
                  for s in (h.get("molecule_synonyms") or [])}
        if any(key == n or (key in n and len(key) >= 6) for n in names if n):
            return {"query": name,
                    "molecule_chembl_id": h.get("molecule_chembl_id"),
                    "pref_name": h.get("pref_name"),
                    "max_phase": h.get("max_phase"),
                    "matched_on": "pref_name/synonym",
                    "canonical_smiles": smi}
    return None


def resolve(names: list[str] = DUAL_INHIBITORS) -> pd.DataFrame:
    rows = [rec for name in names if (rec := _search_molecule(name)) is not None]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    std = df["canonical_smiles"].map(standardize_smiles)
    df["std_smiles"] = [s for s, _ in std]
    df["inchikey"] = [k for _, k in std]
    return df.dropna(subset=["inchikey"]).drop_duplicates("inchikey").reset_index(drop=True)


def run(outdir: str | Path = "data/processed") -> pd.DataFrame:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = resolve()
    df.to_csv(outdir / "external_dual_inhibitors.csv", index=False)
    return df


if __name__ == "__main__":
    df = run()
    print(df[["query", "molecule_chembl_id", "pref_name", "max_phase"]].to_string(index=False))
