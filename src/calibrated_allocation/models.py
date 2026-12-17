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
from .portfolio import equal_weight, forward_layer, forward_qp_layer, portfolio_layer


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
    disp = mu.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
    disp_z = (torch.log(disp) - disp_mean) / max(disp_std, 1e-6)
    disp_z = torch.clamp(disp_z, -3.0, 3.0)
    return torch.cat([state_z, disp_z], dim=1)


def _dfl_sequence_loss(
    model: ForecastNet,
    scale_net: ScaleNet | None,
    xs: torch.Tensor,
    zs: torch.Tensor,
    ys: torch.Tensor,
    rs: torch.Tensor,
    covs: torch.Tensor,
    Rs: torch.Tensor,
    Bs: torch.Tensor | None,
    As: torch.Tensor,
    pcfg: PortfolioConfig,
    mcfg: ModelConfig,
    adaptive: bool,
    disp_mean: float,
    disp_std: float,
    layer,
    chunk_months: int,
    backward: bool,
) -> float:
    """Chronological decision loss with chunked gradient accumulation.

    Each chunk builds its graph, backpropagates (if requested) and frees it; gradients
    accumulate until the caller steps the optimizer. w_prev is detached between months
    (one-step truncated BPTT), matching deployment where the previous weight is fixed.
    """
    T, N = ys.shape
    tau = 1.0 - mcfg.coverage_alpha
    w_prev = torch.tensor(equal_weight(N), dtype=torch.float32).unsqueeze(0)
    total_loss = 0.0
    for start in range(0, T, chunk_months):
        end = min(T, start + chunk_months)
        chunk_total = torch.zeros(())
        for t in range(start, end):
            mu = model(xs[t : t + 1])
            mu_det = mu.detach()
            if adaptive:
                # Pinball and radius input are detached: the scale head learns
                # calibration while the forecast net is driven by decision loss.
                z_aug = _state_aug(zs[t : t + 1], mu_det, disp_mean, disp_std)
                radius = scale_net(z_aug)
            else:
                radius = torch.zeros((1,), dtype=torch.float32)
            if adaptive:
                w = forward_layer(
                    layer, mu, Rs[t : t + 1], Bs[t : t + 1], w_prev, radius
                )
            else:
                w = forward_qp_layer(layer, mu, Rs[t : t + 1], w_prev)
            turn = torch.abs(w - w_prev).sum(dim=1)
            risk = (
                0.5 * pcfg.gamma * torch.einsum("bi,bij,bj->b", w, covs[t : t + 1], w)
            )
            utility = (w * rs[t : t + 1]).sum(dim=1) - pcfg.cost_pct * turn - risk
            loss_t = -utility.mean()
            if adaptive:
                delta = ys[t : t + 1] - mu_det
                err = torch.linalg.norm(
                    torch.einsum("bij,bj->bi", As[t : t + 1], delta), dim=1
                )
                e = err - radius
                pinball = torch.maximum(tau * e, (tau - 1.0) * e).mean()
                loss_t = loss_t + mcfg.pinball_weight * pinball
            chunk_total = chunk_total + loss_t
            # Hold target weights through the month; next pre-trade weights drift.
            w_det = w.detach()
            growth = 1.0 + rs[t : t + 1] / 100.0
            denom = (w_det * growth).sum(dim=1, keepdim=True).clamp_min(1e-8)
            w_prev = w_det * growth / denom
        chunk_loss = chunk_total / T
        if backward:
            chunk_loss.backward()
        total_loss += float(chunk_loss.detach())
    return total_loss


def train_dfl(
    base_model: ForecastNet,
    X_train: np.ndarray,
    state_z_train: np.ndarray,
    disp_mean: float,
    disp_std: float,
    target_train: np.ndarray,
    ret_next_train: np.ndarray,
    cov_train: np.ndarray,
    R_train: np.ndarray,
    B_train: np.ndarray | None,
    A_train: np.ndarray,
    pcfg: PortfolioConfig,
    mcfg: ModelConfig,
    adaptive: bool,
    verbose: bool = False,
    scale_init_state: dict | None = None,
) -> tuple[ForecastNet, ScaleNet | None, list[float], dict]:
    """Fine-tune through the differentiable layer with training-tail early stopping.

    Same pre-registered validation tail as MSE: the last `mse_val_months` months of
    training select the epoch count; the selected count is then used to refit on all
    training months. Calibration and test data are never touched.
    """
    label = "DFL-adaptive" if adaptive else "DFL-det"
    layer = portfolio_layer(
        pcfg,
        X_train.shape[1],
        robust=adaptive,
        k=mcfg.ambiguity_factors if adaptive else None,
    )
    N = target_train.shape[1]
    T = len(X_train)
    val_months = mcfg.mse_val_months
    use_es = 0 < val_months < T - 24
    fit_end = T - val_months if use_es else T

    def make_tensors(lo, hi):
        return (
            torch.tensor(X_train[lo:hi], dtype=torch.float32),
            torch.tensor(state_z_train[lo:hi], dtype=torch.float32),
            torch.tensor(target_train[lo:hi], dtype=torch.float32),
            torch.tensor(ret_next_train[lo:hi], dtype=torch.float32),
            torch.tensor(cov_train[lo:hi], dtype=torch.float32),
            torch.tensor(R_train[lo:hi], dtype=torch.float32),
            torch.tensor(B_train[lo:hi], dtype=torch.float32) if adaptive else None,
            torch.tensor(A_train[lo:hi], dtype=torch.float32),
        )

    fit_t = make_tensors(0, fit_end)
    val_t = make_tensors(fit_end, T) if use_es else None

    def build():
        torch.manual_seed(mcfg.seed + (17 if adaptive else 3))
        model = copy.deepcopy(base_model)
        scale_net = None
        params = list(model.parameters())
        if adaptive:
            scale_net = ScaleNet(
                input_dim=state_z_train.shape[-1] + 1,
                init_radius=math.sqrt(max(2, mcfg.ambiguity_factors)) * 1.5,
            )
            if scale_init_state is not None:
                scale_net.load_state_dict(scale_init_state)
            params += list(scale_net.parameters())
        opt = torch.optim.AdamW(
            params, lr=mcfg.dfl_lr, weight_decay=mcfg.dfl_weight_decay
        )
        return model, scale_net, opt, params

    def run_epoch(model, scale_net, opt, params, tensors, backward):
        xs, zs, ys, rs, covs, Rs, Bs, As = tensors
        model.train()
        if scale_net is not None:
            scale_net.train()
        if backward:
            opt.zero_grad()
        loss = _dfl_sequence_loss(
            model,
            scale_net,
            xs,
            zs,
            ys,
            rs,
            covs,
            Rs,
            Bs,
            As,
            pcfg,
            mcfg,
            adaptive,
            disp_mean,
            disp_std,
            layer,
            mcfg.dfl_chunk_months,
            backward=backward,
        )
        if backward:
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
        return loss

    def eval_epoch(model, scale_net):
        model.eval()
        if scale_net is not None:
            scale_net.eval()
        with torch.no_grad():
            return run_epoch(model, scale_net, None, None, val_t, backward=False)

    info = {
        "used_early_stopping": False,
        "best_epoch": mcfg.dfl_epochs,
        "best_val_loss": None,
        "fit_months": int(fit_end),
        "val_months": int(val_months if use_es else 0),
        "refit_epochs": int(mcfg.dfl_epochs),
    }
    hist: list[float] = []
    best_epoch = mcfg.dfl_epochs
    if use_es:
        model, scale_net, opt, params = build()
        best_val = float("inf")
        best_state = None
        best_scale_state = None
        stale = 0
        for epoch in range(1, mcfg.dfl_epochs + 1):
            tr_loss = run_epoch(model, scale_net, opt, params, fit_t, backward=True)
            val_loss = eval_epoch(model, scale_net)
            hist.append(tr_loss)
            improved = val_loss < best_val - 1e-6
            if improved:
                best_val = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                best_scale_state = (
                    copy.deepcopy(scale_net.state_dict())
                    if scale_net is not None
                    else None
                )
                stale = 0
            else:
                stale += 1
            if verbose:
                print(
                    f"  [{label}] epoch {epoch:3d} train {tr_loss:.5f} val {val_loss:.5f} best {best_epoch}",
                    flush=True,
                )
            if stale >= mcfg.dfl_patience:
                break
        info = {
            "used_early_stopping": True,
            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val),
            "fit_months": int(fit_end),
            "val_months": int(val_months),
            "refit_epochs": int(best_epoch),
        }
        # Refit on all training months with the selected epoch count.
        model, scale_net, opt, params = build()
        hist = []
        for epoch in range(1, best_epoch + 1):
            tr_loss = run_epoch(
                model, scale_net, opt, params, make_tensors(0, T), backward=True
            )
            hist.append(tr_loss)
            if verbose:
                print(
                    f"  [{label}] refit epoch {epoch:3d} train {tr_loss:.5f}",
                    flush=True,
                )
    else:
        model, scale_net, opt, params = build()
        for epoch in range(1, mcfg.dfl_epochs + 1):
            tr_loss = run_epoch(
                model, scale_net, opt, params, make_tensors(0, T), backward=True
            )
            hist.append(tr_loss)
            if verbose:
                print(f"  [{label}] epoch {epoch:3d} train {tr_loss:.5f}", flush=True)
    model.eval()
    if scale_net is not None:
        scale_net.eval()
    return model, scale_net, hist, info


def train_scale_quantile(
    state_z: np.ndarray,
    mu_hat: np.ndarray,
    target: np.ndarray,
    A: np.ndarray,
    disp_mean: float,
    disp_std: float,
    alpha: float = 0.10,
    *,
    n_factors: int = 5,
    epochs: int = 400,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[ScaleNet, list[float]]:
    """Pre-train the radius head by pinball regression on training residuals.

    The target is the projected Mahalanobis residual norm of the base forecaster.
    This is a training-only initialization for the DFL-adaptive radius head; split
    conformal calibration is still applied afterward on held-out calibration months.
    """
    torch.manual_seed(seed)
    scale_net = ScaleNet(
        input_dim=state_z.shape[-1] + 1,
        init_radius=math.sqrt(max(2, n_factors)) * 1.5,
    )
    opt = torch.optim.AdamW(scale_net.parameters(), lr=lr, weight_decay=weight_decay)
    z = torch.tensor(state_z, dtype=torch.float32)
    mu = torch.tensor(mu_hat, dtype=torch.float32)
    delta = torch.tensor(target, dtype=torch.float32) - mu
    A_t = torch.tensor(A, dtype=torch.float32)
    err = torch.linalg.norm(torch.einsum("tij,tj->ti", A_t, delta), dim=1).detach()
    tau = 1.0 - alpha
    hist: list[float] = []
    scale_net.train()
    for epoch in range(epochs):
        opt.zero_grad()
        radius = scale_net(_state_aug(z, mu, disp_mean, disp_std))
        e = err - radius
        loss = torch.maximum(tau * e, (tau - 1.0) * e).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(scale_net.parameters(), 2.0)
        opt.step()
        hist.append(float(loss.detach()))
        if verbose and (epoch == 0 or (epoch + 1) % 100 == 0 or epoch == epochs - 1):
            print(f"  [scale-quantile] epoch {epoch + 1:4d} pinball {hist[-1]:.5f}", flush=True)
    scale_net.eval()
    return scale_net, hist


def fit_ridge_forecaster(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_all: np.ndarray,
    alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0),
    val_months: int = 24,
) -> tuple[np.ndarray, dict]:
    """Ridge cross-sectional forecaster with alpha selected on a training tail.

    Returns cross-sectionally demeaned predictions for every month in X_all and a
    small provenance dictionary. No calibration or test data enters selection.
    """
    from sklearn.linear_model import Ridge

    T, N, F = X_train.shape
    val = min(int(val_months), max(0, T // 4))
    fit = T - val
    x_fit = X_train[:fit].reshape(-1, F)
    y_fit = y_train[:fit].ravel()
    candidates: dict[str, float] = {}
    best_alpha = float(alphas[0])
    best_mse = float("inf")
    if val > 0:
        x_val = X_train[fit:].reshape(-1, F)
        y_val = y_train[fit:].ravel()
        for alpha in alphas:
            model = Ridge(alpha=float(alpha)).fit(x_fit, y_fit)
            mse = float(np.mean((model.predict(x_val) - y_val) ** 2))
            candidates[f"{float(alpha):g}"] = mse
            if mse < best_mse:
                best_mse = mse
                best_alpha = float(alpha)
    model = Ridge(alpha=best_alpha).fit(X_train.reshape(-1, F), y_train.ravel())
    pred = model.predict(X_all.reshape(-1, F)).reshape(len(X_all), N)
    pred = pred - pred.mean(axis=1, keepdims=True)
    info = {
        "alpha": best_alpha,
        "val_months": int(val),
        "val_mse": float(best_mse) if np.isfinite(best_mse) else None,
        "candidate_val_mse": candidates,
    }
    return pred.astype(float), info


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
