"""AutoDock Vina docking against the PI3Kalpha and mTOR ATP sites.

Purpose in this study: the surrogate models and the optimizer both speak the
same language (2D descriptors), so a molecule that scores well may simply be
exploiting a correlation in that representation. Docking is an *independent*
evidence layer -- it asks whether the molecules the optimizer proposes can
physically occupy the ATP pocket the clinical dual inhibitors occupy.

Receptor choice is deliberate and, importantly, symmetric across the two
targets: PDB 4L23 (p110alpha) and 4JT6 (mTOR-deltaN/mLST8) both contain the
SAME co-crystallized ligand, PI-103 (chemical component X6K), which is itself
an ATP-competitive dual PI3K/mTOR inhibitor. Both docking boxes are therefore
anchored on one pharmacophore rather than on two unrelated reference ligands,
and the recovered pockets are the canonical ATP sites (PI3Kalpha Lys802 /
Val851 / Asp933; mTOR Lys2187 / Val2240 / Asp2357).

Docking scores are interaction-energy estimates, not affinities. They are used
here only for ranking and for separation between known potent and known weak
compounds, never converted to a predicted pIC50.
"""
from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

STRUCT = Path("data/structures")
PREP = Path("data/structures/prepared")

# receptor, chain carrying the ATP site, and the co-crystallized reference ligand
RECEPTORS: dict[str, dict] = {
    "PIK3CA": {"pdb": "4L23", "chain": "A", "ref_ligand": "X6K", "ref_resi": "1101"},
    "MTOR": {"pdb": "4JT6", "chain": "A", "ref_ligand": "X6K", "ref_resi": "2601"},
}
BOX_PADDING = 10.0     # Angstrom added to the reference-ligand extent
BOX_MIN = 22.0
EXHAUSTIVENESS = 8      # AutoDock Vina default
N_POSES = 9
VINA_SEED = 42


# --------------------------------------------------------------------------
# receptor and reference-ligand preparation
# --------------------------------------------------------------------------
def extract_chain(pdb: str, chain: str, out: Path) -> int:
    """Write protein atoms of one chain (no waters, ions, ligands, altloc B+)."""
    n = 0
    with open(out, "w") as fh:
        for line in open(STRUCT / f"{pdb}.pdb"):
            if line.startswith("ATOM") and line[21] == chain and line[16] in (" ", "A"):
                fh.write(line)
                n += 1
        fh.write("END\n")
    return n


def extract_ligand(pdb: str, resname: str, chain: str, resi: str, out: Path) -> np.ndarray:
    """Write the reference ligand as PDB and return its heavy-atom coordinates."""
    xyz = []
    with open(out, "w") as fh:
        for line in open(STRUCT / f"{pdb}.pdb"):
            if (line.startswith("HETATM") and line[17:20].strip() == resname
                    and line[21] == chain and line[22:26].strip() == resi
                    and line[76:78].strip() != "H"):
                fh.write(line)
                xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        fh.write("END\n")
    return np.asarray(xyz)


def pdb_to_pdbqt_receptor(pdb_in: Path, pdbqt_out: Path) -> None:
    """Rigid receptor PDBQT via Open Babel, protonated for pH 7.4."""
    subprocess.run(["obabel", str(pdb_in), "-O", str(pdbqt_out), "-xr", "-p", "7.4"],
                   check=True, capture_output=True)


@dataclass
class Receptor:
    target: str
    pdbqt: Path
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    ref_xyz: np.ndarray
    n_atoms: int


def prepare_receptor(target: str) -> Receptor:
    """Prepare one receptor and derive its docking box from the reference ligand."""
    spec = RECEPTORS[target]
    PREP.mkdir(parents=True, exist_ok=True)
    prot_pdb = PREP / f"{target}_protein.pdb"
    lig_pdb = PREP / f"{target}_reference.pdb"
    pdbqt = PREP / f"{target}_receptor.pdbqt"

    n_atoms = extract_chain(spec["pdb"], spec["chain"], prot_pdb)
    ref = extract_ligand(spec["pdb"], spec["ref_ligand"], spec["chain"],
                         spec["ref_resi"], lig_pdb)
    if len(ref) == 0:
        raise RuntimeError(f"reference ligand not found for {target}")
    pdb_to_pdbqt_receptor(prot_pdb, pdbqt)

    center = tuple(np.round(ref.mean(axis=0), 3))
    extent = float((ref.max(axis=0) - ref.min(axis=0)).max())
    side = max(BOX_MIN, extent + BOX_PADDING)
    return Receptor(target=target, pdbqt=pdbqt, center=center,
                    size=(side, side, side), ref_xyz=ref, n_atoms=n_atoms)


# --------------------------------------------------------------------------
# ligand preparation
# --------------------------------------------------------------------------
def embed_3d(smiles: str, seed: int = VINA_SEED) -> Chem.Mol | None:
    """Protonate, embed with ETKDG and relax with MMFF94 (deterministic seed)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            return None
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=800)
    except Exception:
        pass
    return mol


def ligand_pdbqt(mol: Chem.Mol) -> str | None:
    """PDBQT string for a 3D, hydrogen-bearing RDKit molecule, via Open Babel.

    Open Babel rather than Meeko: in this environment the conda build of Meeko
    imports an RDKit extension module (``rdDetermineBonds``) compiled against a
    different RDKit release than the one the rest of the pipeline uses, and the
    resulting symbol clash cannot be resolved without re-pinning RDKit -- which
    would invalidate every descriptor already computed. Open Babel performs the
    same job here (Gasteiger charges, AutoDock atom typing, torsion tree) and is
    the conventional ligand-preparation route for Vina.

    The geometry handed over is the RDKit ETKDG/MMFF conformer; ``-h`` only adds
    any missing hydrogens and no further coordinate optimization is requested,
    so the conformer that is docked is the one this module generated.
    """
    with tempfile.TemporaryDirectory() as tmp:
        sdf, pdbqt = Path(tmp) / "lig.sdf", Path(tmp) / "lig.pdbqt"
        writer = Chem.SDWriter(str(sdf))
        writer.write(mol)
        writer.close()
        try:
            subprocess.run(["obabel", str(sdf), "-O", str(pdbqt), "-h"],
                           check=True, capture_output=True, timeout=120)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return None
        if not pdbqt.exists() or pdbqt.stat().st_size == 0:
            return None
        txt = pdbqt.read_text()
    return txt if "ATOM" in txt or "HETATM" in txt else None


# --------------------------------------------------------------------------
# docking
# --------------------------------------------------------------------------
def make_vina(rec: Receptor, cpu: int = 2):
    from vina import Vina
    v = Vina(sf_name="vina", cpu=cpu, seed=VINA_SEED, verbosity=0)
    v.set_receptor(str(rec.pdbqt))
    v.compute_vina_maps(center=list(rec.center), box_size=list(rec.size))
    return v


def dock_smiles(v, smiles: str, exhaustiveness: int = EXHAUSTIVENESS,
                want_pose: bool = False) -> dict:
    """Dock one SMILES; returns best affinity (kcal/mol) and optionally the pose."""
    mol = embed_3d(smiles)
    if mol is None:
        return {"score": np.nan, "status": "embed_failed"}
    txt = ligand_pdbqt(mol)
    if txt is None:
        return {"score": np.nan, "status": "prep_failed"}
    try:
        v.set_ligand_from_string(txt)
        v.dock(exhaustiveness=exhaustiveness, n_poses=N_POSES)
        energies = v.energies(n_poses=N_POSES)
    except Exception as exc:
        return {"score": np.nan, "status": f"dock_failed:{type(exc).__name__}"}
    out = {"score": float(np.min(energies[:, 0])), "status": "ok",
           "n_heavy": mol.GetNumHeavyAtoms()}
    if want_pose:
        with tempfile.NamedTemporaryFile(suffix=".pdbqt", delete=False) as fh:
            v.write_poses(fh.name, n_poses=1, overwrite=True)
            out["pose_pdbqt"] = Path(fh.name).read_text()
    return out


def pose_heavy_coords(pose_pdbqt: str) -> np.ndarray:
    """Heavy-atom coordinates of the top pose in a Vina PDBQT block."""
    xyz = []
    for line in pose_pdbqt.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            atype = line[77:79].strip()
            if atype not in ("H", "HD", "HS"):
                xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.asarray(xyz)


def symmetric_rmsd_to_reference(pose_xyz: np.ndarray, ref_xyz: np.ndarray) -> float:
    """Nearest-neighbour heavy-atom RMSD between a pose and the crystal ligand.

    Element identity is not used, so this is a permissive geometric measure of
    whether the pose occupies the crystallographic position -- adequate for a
    redocking control and reported as such, not as a pose-prediction benchmark.
    """
    if len(pose_xyz) == 0 or len(ref_xyz) == 0:
        return float("nan")
    d = np.sqrt(((pose_xyz[:, None, :] - ref_xyz[None, :, :]) ** 2).sum(-1))
    return float(np.sqrt((d.min(axis=1) ** 2).mean()))
