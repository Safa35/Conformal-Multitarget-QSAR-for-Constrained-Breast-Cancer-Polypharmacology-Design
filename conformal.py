"""Normalized (Mondrian) split-conformal regression for per-compound intervals.

Point predictions carry no statement about where a QSAR model may be trusted.
Split-conformal regression turns any fitted regressor into an interval
predictor with distribution-free marginal coverage: given a calibration set
never used for fitting, the interval

    [ y_hat(x) - q_alpha * sigma(x),  y_hat(x) + q_alpha * sigma(x) ]

covers the truth with probability at least 1 - alpha for exchangeable data.
``sigma(x)`` is a learned difficulty estimate (a second model fitted to the
log absolute out-of-fold residuals), which makes intervals narrow for
compounds resembling the training series and wide for outliers -- exactly the
behaviour needed to constrain a molecular optimizer.

Calibration is Mondrian, i.e. carried out separately per target, so a target
with noisier assays gets its own (wider) quantile instead of borrowing the
average across targets.

Caveat that belongs in the Methods: coverage is guaranteed under
exchangeability, which scaffold/cluster/temporal splits deliberately break.
Empirical coverage under those splits is therefore reported as a measured
quantity, not assumed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold

from config import ALPHA, AD_SIM_QUANTILE, AD_WIDTH_QUANTILE, SEED, SIGMA_FLOOR

BETA = SIGMA_FLOOR  # additive floor on sigma(x), keeps intervals from collapsing


@dataclass
class ConformalRegressor:
    """Wraps a fitted point predictor with a normalized conformal calibration."""
    alpha: float = ALPHA             # nominal miscoverage (config.ALPHA)
    beta: float = BETA
    seed: int = SEED
    q_: float = field(default=np.nan, init=False)
    scores_: object = field(default=None, init=False)
    sigma_model_: object = field(default=None, init=False)

    # ---- difficulty model -------------------------------------------------
    def fit_difficulty(self, X: np.ndarray, y: np.ndarray, predict_fn, n_folds: int = 5):
        """Fit sigma(x) on out-of-fold absolute residuals of the training set."""
        oof = np.full(len(y), np.nan)
        kf = KFold(n_folds, shuffle=True, random_state=self.seed)
        for tr, va in kf.split(X):
            oof[va] = predict_fn(X[tr], y[tr], X[va])
        resid = np.abs(y - oof)
        self.sigma_model_ = LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            min_child_samples=20, colsample_bytree=0.4,
            random_state=self.seed, n_jobs=4, verbose=-1)
        self.sigma_model_.fit(X, np.log(resid + 1e-3))
        return self

    def sigma(self, X: np.ndarray) -> np.ndarray:
        if self.sigma_model_ is None:
            return np.ones(len(X))
        return np.exp(self.sigma_model_.predict(X)) + self.beta

    # ---- calibration ------------------------------------------------------
    def calibrate(self, y_calib: np.ndarray, pred_calib: np.ndarray, X_calib: np.ndarray):
        """Store normalized nonconformity scores and the quantile at ``alpha``.

        The scores are retained so that any other nominal level can be read off
        the same calibration set without refitting anything -- the difficulty
        model and the calibration residuals are shared, only the quantile
        differs. This is what makes reporting several coverage levels free.
        """
        s = np.abs(y_calib - pred_calib) / self.sigma(X_calib)
        self.scores_ = s[np.isfinite(s)]
        self.q_ = self.q_for(self.alpha)
        return self

    def q_for(self, alpha: float) -> float:
        """Finite-sample corrected quantile of the calibration scores."""
        s = self.scores_
        n = 0 if s is None else len(s)
        if n == 0:
            return float("nan")
        level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        return float(np.quantile(s, level, method="higher"))

    # ---- prediction -------------------------------------------------------
    def interval(self, pred: np.ndarray, X: np.ndarray,
                 alpha: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        half = (self.q_ if alpha is None else self.q_for(alpha)) * self.sigma(X)
        return pred - half, pred + half

    def width(self, X: np.ndarray, alpha: float | None = None) -> np.ndarray:
        return 2.0 * (self.q_ if alpha is None else self.q_for(alpha)) * self.sigma(X)


def coverage_report(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict[str, float]:
    m = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if m.sum() == 0:
        return {"n": 0, "coverage": np.nan, "median_width": np.nan, "mean_width": np.nan}
    y, lo, hi = y[m], lo[m], hi[m]
    return {
        "n": int(m.sum()),
        "coverage": float(np.mean((y >= lo) & (y <= hi))),
        "median_width": float(np.median(hi - lo)),
        "mean_width": float(np.mean(hi - lo)),
    }


def applicability_domain(sim_to_train: np.ndarray, width: np.ndarray,
                         sim_threshold: float, width_threshold: float) -> np.ndarray:
    """Boolean AD membership: similar enough to training data AND certified narrow.

    The two criteria are complementary: Tanimoto similarity is a purely
    structural statement about coverage of chemical space, while the conformal
    width is a statement about the model's own reliability there.
    """
    return (sim_to_train >= sim_threshold) & (width <= width_threshold)


def ad_thresholds(sim_train: np.ndarray, width_train: np.ndarray,
                  sim_q: float = AD_SIM_QUANTILE, width_q: float = AD_WIDTH_QUANTILE) -> tuple[float, float]:
    """Derive AD thresholds from the training distribution (5th / 95th pct)."""
    return float(np.quantile(sim_train, sim_q)), float(np.quantile(width_train, width_q))
