"""Guard: every reported-number constant must resolve to src/config.py.

The README claims src/config.py is the single source of the constants that
affect reported numbers. That claim is only true if the modules actually import
from it, so this script asserts the identity rather than trusting the prose.
Run it after any edit to a threshold.
"""
from __future__ import annotations

import sys

sys.path.insert(0, "src")

import config  # noqa: E402
import conformal  # noqa: E402
import curate  # noqa: E402
import experiments  # noqa: E402
import feature_selection  # noqa: E402
import features  # noqa: E402
import mol_design  # noqa: E402
import models  # noqa: E402
import splits  # noqa: E402

CHECKS = [
    ("curate.MIN_CONFIDENCE", curate.MIN_CONFIDENCE, config.MIN_ASSAY_CONFIDENCE),
    ("curate.MAX_REPLICATE_RANGE", curate.MAX_REPLICATE_RANGE, config.MAX_REPLICATE_RANGE),
    ("curate.(NM_LOW, NM_HIGH)", (curate.NM_LOW, curate.NM_HIGH), config.IC50_RANGE_NM),
    ("features.ECFP_BITS", features.ECFP_BITS, config.ECFP_BITS),
    ("features.ECFP_RADIUS", features.ECFP_RADIUS, config.ECFP_RADIUS),
    ("splits.FRACS", splits.FRACS, config.SPLIT_FRACTIONS),
    ("conformal.BETA", conformal.BETA, config.SIGMA_FLOOR),
    ("models.SEED", models.SEED, config.SEED),
    ("experiments.ALPHAS", experiments.ALPHAS, config.CONFORMAL_ALPHAS),
    ("experiments.ALPHA_AD", experiments.ALPHA_AD, config.ALPHA),
    ("experiments.SPLITS", experiments.SPLITS, config.SPLITS),
    ("feature_selection.SEED", feature_selection.SEED, config.SEED),
    ("mol_design.SEED", mol_design.SEED, config.SEED),
    ("mol_design.DESIGN_TARGETS", mol_design.DESIGN_TARGETS, config.DESIGN_TARGETS),
    ("mol_design.MAX_FRAGMENTS", mol_design.MAX_FRAGMENTS, config.MAX_FRAGMENTS),
    ("mol_design.(MW_MIN, MW_MAX)", (mol_design.MW_MIN, mol_design.MW_MAX), config.DESIGN_MW),
]


def main() -> None:
    bad = [(name, got, want) for name, got, want in CHECKS if got != want]
    for name, got, want in CHECKS:
        print(f"{'ok  ' if (name, got, want) not in bad else 'FAIL'} {name} = {got}")
    if bad:
        raise SystemExit(f"{len(bad)} constant(s) do not resolve to config: "
                         + ", ".join(n for n, _, _ in bad))
    print(f"\nall {len(CHECKS)} constants resolve to src/config.py")


if __name__ == "__main__":
    main()
