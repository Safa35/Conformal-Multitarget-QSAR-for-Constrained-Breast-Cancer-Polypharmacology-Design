"""Molecular featurization: ECFP4, MACCS, RDKit 2D descriptors.

Three descriptor blocks are produced so that the bi-objective feature-selection
experiment can operate both within and across representation families:

    ecfp   -- 2048-bit Morgan fingerprint, radius 2 (ECFP4), count-free
    maccs  -- 167-bit MACCS structural keys
    rdkit  -- ~200 interpretable 2D physicochemical / topological descriptors

Descriptor columns that are constant or non-finite across the whole compound
set are dropped once, at build time, and the surviving column order is stored
with the matrix so that inference-time featurization stays aligned.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

from config import ECFP_BITS, ECFP_RADIUS
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=ECFP_RADIUS, fpSize=ECFP_BITS)
_DESC_LIST = [(n, f) for n, f in Descriptors.descList if n != "Ipc"]  # Ipc overflows


def mols_from_smiles(smiles: list[str]) -> list[Chem.Mol | None]:
    return [Chem.MolFromSmiles(s) for s in smiles]


def ecfp_matrix(mols: list[Chem.Mol]) -> np.ndarray:
    """Binary ECFP4 bit matrix."""
    out = np.zeros((len(mols), ECFP_BITS), dtype=np.uint8)
    for i, m in enumerate(mols):
        if m is None:
            continue
        arr = np.zeros((ECFP_BITS,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(_MORGAN.GetFingerprint(m), arr)
        out[i] = arr
    return out


def ecfp_bitvects(mols: list[Chem.Mol]):
    """RDKit ExplicitBitVect list -- needed for Tanimoto similarity work."""
    return [None if m is None else _MORGAN.GetFingerprint(m) for m in mols]


def maccs_matrix(mols: list[Chem.Mol]) -> np.ndarray:
    out = np.zeros((len(mols), 167), dtype=np.uint8)
    for i, m in enumerate(mols):
        if m is None:
            continue
        arr = np.zeros((167,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), arr)
        out[i] = arr
    return out


def rdkit_descriptor_matrix(mols: list[Chem.Mol]) -> tuple[np.ndarray, list[str]]:
    names = [n for n, _ in _DESC_LIST]
    out = np.full((len(mols), len(names)), np.nan, dtype=np.float64)
    for i, m in enumerate(mols):
        if m is None:
            continue
        for j, (_, fn) in enumerate(_DESC_LIST):
            try:
                out[i, j] = fn(m)
            except Exception:
                out[i, j] = np.nan
    return out, names


def build(smiles: list[str]) -> tuple[np.ndarray, list[str], dict[str, slice]]:
    """Concatenate the three blocks -> (X, feature_names, block slices)."""
    mols = mols_from_smiles(smiles)
    if any(m is None for m in mols):
        bad = [i for i, m in enumerate(mols) if m is None]
        raise ValueError(f"{len(bad)} SMILES failed to parse, e.g. index {bad[:3]}")

    ecfp = ecfp_matrix(mols).astype(np.float32)
    maccs = maccs_matrix(mols).astype(np.float32)
    desc, desc_names = rdkit_descriptor_matrix(mols)

    # drop non-finite / constant physicochemical descriptors
    finite = np.isfinite(desc).all(axis=0)
    varying = np.nanstd(desc, axis=0) > 0
    keep = finite & varying
    desc = desc[:, keep].astype(np.float32)
    desc_names = [n for n, k in zip(desc_names, keep) if k]

    X = np.hstack([ecfp, maccs, desc])
    names = ([f"ECFP4_{i}" for i in range(ecfp.shape[1])] +
             [f"MACCS_{i}" for i in range(maccs.shape[1])] +
             [f"RDKit_{n}" for n in desc_names])
    blocks = {
        "ecfp": slice(0, ecfp.shape[1]),
        "maccs": slice(ecfp.shape[1], ecfp.shape[1] + maccs.shape[1]),
        "rdkit": slice(ecfp.shape[1] + maccs.shape[1], X.shape[1]),
    }
    return X, names, blocks


class Featurizer:
    """Reproduces the training-time feature construction for new molecules.

    The RDKit descriptor block is filtered at build time (constant and
    non-finite columns dropped), so generated molecules must be featurized
    against the SAME surviving descriptor list. This class stores that list
    and is the only supported way to featurize designed compounds.
    """

    def __init__(self, desc_names: list[str]):
        self.desc_names = list(desc_names)
        lookup = dict(_DESC_LIST)
        missing = [n for n in self.desc_names if n not in lookup]
        if missing:
            raise ValueError(f"unknown RDKit descriptors: {missing[:5]}")
        self._fns = [(n, lookup[n]) for n in self.desc_names]

    @classmethod
    def from_feature_table(cls, path: str | Path) -> "Featurizer":
        feat = pd.read_csv(path)
        names = [n.replace("RDKit_", "", 1)
                 for n in feat.loc[feat["block"] == "rdkit", "feature"]]
        return cls(names)

    @property
    def n_features(self) -> int:
        return ECFP_BITS + 167 + len(self.desc_names)

    def transform(self, smiles: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Featurize; returns (X, valid_mask). Invalid rows are zero-filled."""
        mols = mols_from_smiles(smiles)
        valid = np.array([m is not None for m in mols])
        safe = [m if m is not None else Chem.MolFromSmiles("C") for m in mols]
        ecfp = ecfp_matrix(safe).astype(np.float32)
        maccs = maccs_matrix(safe).astype(np.float32)
        desc = np.zeros((len(safe), len(self._fns)), dtype=np.float32)
        for i, m in enumerate(safe):
            for j, (_, fn) in enumerate(self._fns):
                try:
                    v = fn(m)
                    desc[i, j] = v if np.isfinite(v) else 0.0
                except Exception:
                    desc[i, j] = 0.0
        X = np.hstack([ecfp, maccs, desc])
        X[~valid] = 0.0
        return X, valid


def run(matrix_path: str | Path = "data/processed/activity_matrix.parquet",
        outdir: str | Path = "data/processed") -> dict:
    outdir = Path(outdir)
    mat = pd.read_parquet(matrix_path)
    X, names, blocks = build(mat["std_smiles"].tolist())
    np.save(outdir / "X_features.npy", X)
    pd.DataFrame({"feature": names,
                  "block": [("ecfp" if n.startswith("ECFP") else
                             "maccs" if n.startswith("MACCS") else "rdkit") for n in names]}
                 ).to_csv(outdir / "feature_names.csv", index=False)
    print(f"X = {X.shape}  blocks: " +
          ", ".join(f"{k}={v.stop - v.start}" for k, v in blocks.items()))
    return {"X": X, "names": names, "blocks": blocks}


if __name__ == "__main__":
    run()
