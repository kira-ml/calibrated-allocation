"""Forecast, uncertainty, and decision-focused training modules."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig, PortfolioConfig
from .portfolio import equal_weight, forward_layer, portfolio_layer


class ForecastNet(nn.Module):
    """Shared cross-sectional MLP mapping asset features to next-month relative return."""

    def __init__(
        self,
        feature_dim: int,
        hidden: int = 64,
        hidden2: int = 32,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, F) -> (B, N)
        mu = self.net(x).squeeze(-1)
        return mu - mu.mean(dim=1, keepdim=True)


class ScaleNet(nn.Module):
    """State-dependent ambiguity-radius head (softplus-positive)."""

    def __init__(self, input_dim: int, init_radius: float = 3.0, hidden: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        bias = math.log(math.expm1(max(init_radius, 1e-3)))
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, bias)
        self.init_radius = init_radius

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(z))
        return F.softplus(self.fc2(h)).squeeze(-1) + 1e-4


@dataclass
class TrainResult:
    model: ForecastNet
    mse_history: list[float]
    dfl_history: list[float]
    scale_net: ScaleNet | None = None


def _fit_mse_epochs(
    x: torch.Tensor, y: torch.Tensor, cfg: ModelConfig, epochs: int
) -> tuple[ForecastNet, list[float]]:
    torch.manual_seed(cfg.seed)
    model = ForecastNet(cfg.feature_dim, cfg.hidden, cfg.hidden2, cfg.dropout)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.mse_lr, weight_decay=cfg.weight_decay
    )
    hist: list[float] = []
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(x)
        loss = F.mse_loss(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        hist.append(float(loss.detach()))
    return model, hist


@torch.no_grad()
def _mse_eval(model: ForecastNet, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    return float(F.mse_loss(model(x), y))


def train_mse(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: ModelConfig,
) -> tuple[ForecastNet, list[float], dict]:
    """Train the MSE forecaster with training-tail early stopping, then refit.

    The last `mse_val_months` months of the training window are used only to select
    the epoch count. The selected epoch count is then used to refit on all training
    months. Calibration and test data are never touched.
    """
    import copy as _copy

    x_all = torch.tensor(X_train, dtype=torch.float32)
    y_all = torch.tensor(y_train, dtype=torch.float32)
    T = len(X_train)
    val_months = cfg.mse_val_months
    info = {
        "used_early_stopping": False,
        "best_epoch": cfg.mse_epochs,
        "best_val_mse": None,
    }
    if 0 < val_months < T - 24:
        x_fit, y_fit = x_all[: T - val_months], y_all[: T - val_months]
        x_val, y_val = x_all[T - val_months :], y_all[T - val_months :]
        torch.manual_seed(cfg.seed)
        model = ForecastNet(cfg.feature_dim, cfg.hidden, cfg.hidden2, cfg.dropout)
        opt = torch.optim.AdamW(
            model.parameters(), lr=cfg.mse_lr, weight_decay=cfg.weight_decay
        )
        best_val = float("inf")
        best_epoch = 1
        stale = 0
        for epoch in range(1, cfg.mse_epochs + 1):
            model.train()
            opt.zero_grad()
            loss = F.mse_loss(model(x_fit), y_fit)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            val_loss = _mse_eval(model, x_val, y_val)
            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= cfg.mse_patience:
                    break
        info = {
            "used_early_stopping": True,
            "best_epoch": int(best_epoch),
            "best_val_mse": float(best_val),
            "fit_months": int(T - val_months),
            "val_months": int(val_months),
        }
        model, hist = _fit_mse_epochs(x_all, y_all, cfg, best_epoch)
    else:
        model, hist = _fit_mse_epochs(x_all, y_all, cfg, cfg.mse_epochs)
    model.eval()
    return model, hist, info


def _state_aug(
    state_z: torch.Tensor,
    mu: torch.Tensor,
    disp_mean: float,
    disp_std: float,
) -> torch.Tensor:
    disp = mu.std(dim=1, keepdim=True).clamp_min(1e-6)
    disp_z = (torch.log(disp) - disp_mean) / max(disp_std, 1e-6)
    disp_z = torch.clamp(disp_z, -3.0, 3.0)
    return torch.cat([state_z, disp_z], dim=1)


def train_dfl(
    base_model: ForecastNet,
    X_train: np.ndarray,
    state_z_train: np.ndarray,
    disp_mean: float,
    disp_std: float,
    target_train: np.ndarray,
    ret_next_train: np.ndarray,
    cov_train: np.ndarray,
    L_train: np.ndarray,
    A_train: np.ndarray,
    pcfg: PortfolioConfig,
    mcfg: ModelConfig,
    adaptive: bool,
    verbose: bool = False,
) -> tuple[ForecastNet, ScaleNet | None, list[float]]:
    """Fine-tune the forecaster through the differentiable convex layer.

    The training objective is realized net utility minus the risk penalty in the
    same units as the optimization layer. For the adaptive model, a pinball loss
    on the projected Mahalanobis residual trains the scale head; split conformal
    calibration is applied afterward on held-out calibration months.
    """
    torch.manual_seed(mcfg.seed + (17 if adaptive else 3))
    model = copy.deepcopy(base_model)
    model.train()
    scale_net = None
    params = list(model.parameters())
    if adaptive:
        input_dim = state_z_train.shape[-1] + 1
        init_r = math.sqrt(max(2, mcfg.ambiguity_factors)) * 1.5
        scale_net = ScaleNet(input_dim=input_dim, init_radius=init_r)
        params += list(scale_net.parameters())
    opt = torch.optim.AdamW(params, lr=mcfg.dfl_lr, weight_decay=mcfg.dfl_weight_decay)
    layer = portfolio_layer(pcfg, X_train.shape[1])
    T, N = target_train.shape
    tau = 1.0 - mcfg.coverage_alpha

    x_t = torch.tensor(X_train, dtype=torch.float32)
    z_t = torch.tensor(state_z_train, dtype=torch.float32)
    y_t = torch.tensor(target_train, dtype=torch.float32)
    r_t = torch.tensor(ret_next_train, dtype=torch.float32)
    cov_t = torch.tensor(cov_train, dtype=torch.float32)
    L_t = torch.tensor(L_train, dtype=torch.float32)
    A_t = torch.tensor(A_train, dtype=torch.float32)
    n_params = N
    hist: list[float] = []

    for epoch in range(mcfg.dfl_epochs):
        opt.zero_grad()
        w_prev = torch.tensor(equal_weight(N), dtype=torch.float32).unsqueeze(0)
        total = torch.zeros(())
        for t in range(T):
            mu = model(x_t[t : t + 1])
            if adaptive:
                z_aug = _state_aug(z_t[t : t + 1], mu, disp_mean, disp_std)
                radius = scale_net(z_aug)
            else:
                radius = torch.zeros((1,), dtype=torch.float32)
            w = forward_layer(layer, mu, L_t[t : t + 1], w_prev, radius)
            turn = torch.abs(w - w_prev).sum(dim=1)
            risk = (
                0.5 * pcfg.gamma * torch.einsum("bi,bij,bj->b", w, cov_t[t : t + 1], w)
            )
            utility = (w * r_t[t : t + 1]).sum(dim=1) - pcfg.cost_pct * turn - risk
            loss_t = -utility.mean()
            if adaptive:
                delta = y_t[t : t + 1] - mu
                err = torch.linalg.norm(
                    torch.einsum("bij,bj->bi", A_t[t : t + 1], delta), dim=1
                )
                e = err - radius
                pinball = torch.maximum(tau * e, (tau - 1.0) * e).mean()
                loss_t = loss_t + mcfg.pinball_weight * pinball
            total = total + loss_t
            w_prev = w.detach()
        loss = total / T
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        hist.append(float(loss.detach()))
        if verbose and (
            epoch == 0 or (epoch + 1) % 5 == 0 or epoch == mcfg.dfl_epochs - 1
        ):
            print(
                f"  [{'DFL-adaptive' if adaptive else 'DFL-det'}] epoch {epoch + 1:3d} loss {hist[-1]:.5f}",
                flush=True,
            )
    model.eval()
    if scale_net is not None:
        scale_net.eval()
    return model, scale_net, hist


@torch.no_grad()
def predict_mu(model: ForecastNet, X: np.ndarray) -> np.ndarray:
    model.eval()
    x = torch.tensor(X, dtype=torch.float32)
    return model(x).cpu().numpy().astype(float)


@torch.no_grad()
def predict_radius(
    scale_net: ScaleNet,
    state_z: np.ndarray,
    mu_hat: np.ndarray,
    disp_mean: float,
    disp_std: float,
) -> np.ndarray:
    scale_net.eval()
    z = torch.tensor(state_z, dtype=torch.float32)
    mu = torch.tensor(mu_hat, dtype=torch.float32)
    z_aug = _state_aug(z, mu, disp_mean, disp_std)
    return scale_net(z_aug).cpu().numpy().astype(float)
