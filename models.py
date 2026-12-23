"""Single-task gradient boosting baselines and a masked multi-task network.

Single-task models (LightGBM, XGBoost, random-forest) are fitted independently
per target and constitute the reference point for the original study's design.

The multi-task model exploits the fact that the six targets share a compound
space: a shared trunk is trained on the sparse compound x target matrix with a
masked loss, so each compound contributes gradient signal only through the
targets it was actually measured on. This is where cross-target transfer can
help data-poor targets such as CDK4 -- and the shared-trunk ablation
(``trunk_layers=()``) isolates how much of the gain is really transfer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from config import SEED


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE / MAE / R2 / Pearson r plus Spearman-free rank-agnostic count."""
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[m], y_pred[m]
    if len(y_true) < 3:
        return {"n": int(len(y_true)), "rmse": np.nan, "mae": np.nan,
                "r2": np.nan, "pearson_r": np.nan}
    return {
        "n": int(len(y_true)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson_r": float(np.corrcoef(y_true, y_pred)[0, 1]),
    }


# --------------------------------------------------------------------------
# single-task learners
# --------------------------------------------------------------------------
def make_single_task(name: str, seed: int = SEED, n_jobs: int = 4):
    if name == "lightgbm":
        return LGBMRegressor(n_estimators=800, learning_rate=0.03, num_leaves=63,
                             min_child_samples=10, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.4, reg_lambda=1.0,
                             random_state=seed, n_jobs=n_jobs, verbose=-1)
    if name == "xgboost":
        return XGBRegressor(n_estimators=800, learning_rate=0.03, max_depth=7,
                            min_child_weight=3, subsample=0.8, colsample_bytree=0.4,
                            reg_lambda=1.0, random_state=seed, n_jobs=n_jobs,
                            tree_method="hist", verbosity=0)
    if name == "rf":
        return RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                     max_features="sqrt", random_state=seed,
                                     n_jobs=n_jobs)
    raise ValueError(f"unknown single-task model: {name}")


# --------------------------------------------------------------------------
# multi-task network
# --------------------------------------------------------------------------
class MultiTaskNet(nn.Module):
    """Shared trunk + one linear head per target.

    ``trunk_layers=()`` degenerates to independent per-target linear heads on
    the raw input, which serves as the no-sharing ablation.
    """

    def __init__(self, n_features: int, n_tasks: int,
                 trunk_layers: tuple[int, ...] = (1024, 256),
                 head_hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        d = n_features
        for h in trunk_layers:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.trunk = nn.Sequential(*layers) if layers else nn.Identity()
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(d, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 1))
            for _ in range(n_tasks)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.trunk(x)
        return torch.cat([h(z) for h in self.heads], dim=1)


@dataclass
class MTConfig:
    trunk_layers: tuple[int, ...] = (1024, 256)
    head_hidden: int = 64
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 300
    batch_size: int = 128
    patience: int = 30
    seed: int = SEED


def masked_huber(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                 delta: float = 1.0) -> torch.Tensor:
    """Huber loss averaged over observed entries only.

    Per-task normalization keeps a data-rich target (PIK3CA) from dominating
    the gradient of a data-poor one (CDK4).
    """
    err = pred - torch.nan_to_num(y)
    absr = err.abs()
    quad = 0.5 * err.pow(2)
    lin = delta * (absr - 0.5 * delta)
    loss = torch.where(absr <= delta, quad, lin) * mask
    per_task = loss.sum(dim=0) / mask.sum(dim=0).clamp(min=1.0)
    observed = mask.sum(dim=0) > 0
    return per_task[observed].mean()


class MultiTaskRegressor:
    """sklearn-flavoured wrapper: fit(X, Y with NaN) / predict(X) -> (n, n_tasks)."""

    def __init__(self, config: MTConfig | None = None):
        self.cfg = config or MTConfig()
        self.model: MultiTaskNet | None = None
        self.x_mean_ = self.x_std_ = None
        self.y_mean_ = self.y_std_ = None
        self.history_: list[tuple[int, float, float]] = []

    def _standardize_fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        self.x_mean_ = X.mean(axis=0)
        self.x_std_ = X.std(axis=0)
        self.x_std_[self.x_std_ < 1e-8] = 1.0
        self.y_mean_ = np.nanmean(Y, axis=0)
        self.y_std_ = np.nanstd(Y, axis=0)
        self.y_std_[~np.isfinite(self.y_std_) | (self.y_std_ < 1e-8)] = 1.0

    def fit(self, X: np.ndarray, Y: np.ndarray,
            X_val: np.ndarray | None = None, Y_val: np.ndarray | None = None):
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        torch.set_num_threads(4)

        self._standardize_fit(X, Y)
        Xs = ((X - self.x_mean_) / self.x_std_).astype(np.float32)
        Ys = ((Y - self.y_mean_) / self.y_std_).astype(np.float32)
        M = np.isfinite(Ys).astype(np.float32)

        xt = torch.from_numpy(Xs)
        yt = torch.from_numpy(np.nan_to_num(Ys))
        mt = torch.from_numpy(M)

        if X_val is not None:
            Xv = torch.from_numpy(((X_val - self.x_mean_) / self.x_std_).astype(np.float32))
            Yv_s = ((Y_val - self.y_mean_) / self.y_std_).astype(np.float32)
            Mv = torch.from_numpy(np.isfinite(Yv_s).astype(np.float32))
            Yv = torch.from_numpy(np.nan_to_num(Yv_s))

        self.model = MultiTaskNet(X.shape[1], Y.shape[1], self.cfg.trunk_layers,
                                  self.cfg.head_hidden, self.cfg.dropout)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr,
                                weight_decay=self.cfg.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)

        n = len(xt)
        best, best_state, bad = np.inf, None, 0
        for epoch in range(self.cfg.epochs):
            self.model.train()
            perm = torch.randperm(n)
            tot = 0.0
            for i in range(0, n, self.cfg.batch_size):
                idx = perm[i:i + self.cfg.batch_size]
                if len(idx) < 2:
                    continue
                opt.zero_grad()
                loss = masked_huber(self.model(xt[idx]), yt[idx], mt[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                tot += float(loss) * len(idx)
            train_loss = tot / n

            if X_val is not None:
                self.model.eval()
                with torch.no_grad():
                    val_loss = float(masked_huber(self.model(Xv), Yv, Mv))
                sched.step(val_loss)
                self.history_.append((epoch, train_loss, val_loss))
                if val_loss < best - 1e-4:
                    best, bad = val_loss, 0
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.cfg.patience:
                        break
            else:
                self.history_.append((epoch, train_loss, np.nan))

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None, "call fit() first"
        self.model.eval()
        Xs = torch.from_numpy(((X - self.x_mean_) / self.x_std_).astype(np.float32))
        with torch.no_grad():
            out = self.model(Xs).numpy()
        return out * self.y_std_ + self.y_mean_
