"""Central configuration. Every tunable that affects a reported number lives
here so that the value used in the paper is a single, citable constant.
"""
from __future__ import annotations

from pathlib import Path

SEED = 42

# ---- paths ----------------------------------------------------------------
RAW = Path("data/raw")
PROC = Path("data/processed")
TABLES = Path("results/tables")
FIGURES = Path("results/figures")

# ---- targets --------------------------------------------------------------
# UniProt accessions; ChEMBL target ids are resolved from these at run time.
TARGETS = {
    "CDK4": "P11802",
    "ERBB2": "P04626",
    "ESR1": "P03372",
    "MTOR": "P42345",
    "PARP1": "P09874",
    "PIK3CA": "P42336",
}
DESIGN_TARGETS = ("PIK3CA", "MTOR")   # the only pair with a large co-measured set

# ---- curation -------------------------------------------------------------
STANDARD_TYPE = "IC50"
MIN_ASSAY_CONFIDENCE = 8       # ChEMBL target-assignment confidence
IC50_RANGE_NM = (1e-2, 1e8)    # plausible potency window
MAX_REPLICATE_RANGE = 1.0      # log units between replicate measurements
MW_RANGE = (150.0, 900.0)

# ---- representation -------------------------------------------------------
ECFP_BITS = 2048
ECFP_RADIUS = 2                # ECFP4

# ---- splitting ------------------------------------------------------------
SPLIT_FRACTIONS = (0.70, 0.10, 0.20)   # train / conformal-calibration / test
CLUSTER_SIM_CUTOFF = 0.6               # sphere-exclusion Tanimoto cutoff
SPLITS = ("random", "scaffold", "cluster", "temporal")

# ---- conformal prediction -------------------------------------------------
ALPHA = 0.2                    # level at which the applicability domain is defined
CONFORMAL_ALPHAS = (0.2, 0.1)  # nominal levels reported (80% and 90% intervals)
SIGMA_FLOOR = 0.1              # additive floor on the difficulty estimate
AD_SIM_QUANTILE = 0.05         # training percentile defining the similarity floor
AD_WIDTH_QUANTILE = 0.95       # training percentile defining the width ceiling

# ---- multi-task network ---------------------------------------------------
MT_TRUNK = (1024, 256)
MT_HEAD_HIDDEN = 64
MT_DROPOUT = 0.3
MT_LR = 1e-3
MT_EPOCHS = 300
MT_PATIENCE = 30
MT_BATCH = 128

# ---- optimization ---------------------------------------------------------
DESIGN_POP = 100
DESIGN_GENERATIONS = 25
DESIGN_REF_POINT = (-4.0, -4.0, 0.0, 10.0)   # hypervolume reference (minimization)
FS_POOL = 400                  # descriptor candidate pool after importance screen
FS_POP = 40
FS_GENERATIONS = 20

# ---- design-space filters -------------------------------------------------
DESIGN_MW = (250.0, 600.0)
DESIGN_LOGP_MAX = 6.0
DESIGN_HEAVY_MIN = 18
MAX_FRAGMENTS = 5              # fragments handed to BRICSBuild per assembly
