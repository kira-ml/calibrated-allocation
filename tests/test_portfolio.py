import numpy as np

from calibrated_allocation.config import PortfolioConfig
from calibrated_allocation.covariance import matrix_sqrt, projected_ambiguity_shape
from calibrated_allocation.portfolio import (
    drift_weights,
    equal_weight,
    portfolio_layer,
    solve_min_variance,
    solve_mvo,
    solve_tracking,
    turnover_l1,
)


def _problem(n=12, seed=1):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    cov = A @ A.T / n + 0.5 * np.eye(n)
    cov = cov * 10.0
    mu = rng.normal(0.0, 0.8, size=n)
    mu -= mu.mean()
    w_prev = equal_weight(n)
    return mu, cov, w_prev, rng


def test_mvo_constraints_and_turnover_cap():
    mu, cov, w_prev, _ = _problem()
    cfg = PortfolioConfig()
    w = solve_mvo(mu, cov, w_prev, cfg)
    assert abs(w.sum() - 1.0) < 1e-7
    assert w.min() >= -1e-7
    assert w.max() <= cfg.max_weight + 1e-7
    assert turnover_l1(w, w_prev) <= cfg.turnover_cap + 1e-6


def test_mvo_rejects_invalid_robust_arguments():
    mu, cov, w_prev, _ = _problem()
    cfg = PortfolioConfig()
    for kwargs in (
        {"robust_radius": 1.0},
        {"robust_radius": -1.0, "L": np.eye(len(mu))},
    ):
        try:
            solve_mvo(mu, cov, w_prev, cfg, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def test_min_variance_and_tracking_constraints():
    _, cov, w_prev, _ = _problem()
    cfg = PortfolioConfig()
    w = solve_min_variance(cov, w_prev, cfg)
    assert abs(w.sum() - 1.0) < 1e-7
    assert w.max() <= cfg.max_weight + 1e-7
    target = equal_weight(len(w_prev))
    wt = solve_tracking(target, w_prev, cfg)
    assert np.allclose(wt, target, atol=1e-5)


def test_robust_mvo_beats_plugin_on_its_own_robust_objective():
    mu, cov, w_prev, _ = _problem(n=16, seed=4)
    cfg = PortfolioConfig(gamma=0.05, cost_rate=0.0, max_weight=0.5, turnover_cap=2.0)
    L, _ = projected_ambiguity_shape(cov, 4)
    radius = 10.0
    w_pi = solve_mvo(mu, cov, w_prev, cfg, include_cost=False, turnover_cap=2.0)
    w_rob = solve_mvo(
        mu,
        cov,
        w_prev,
        cfg,
        robust_radius=radius,
        L=L,
        include_cost=False,
        turnover_cap=2.0,
    )

    def obj(w):
        return (
            mu @ w - 0.5 * cfg.gamma * (w @ cov @ w) - radius * np.linalg.norm(L.T @ w)
        )

    assert obj(w_rob) >= obj(w_pi) - 1e-5
    assert abs(w_rob.sum() - 1.0) < 1e-7
    assert w_rob.max() <= cfg.max_weight + 1e-7


def test_differentiable_layer_matches_cvxpy_and_has_gradients():
    import torch

    mu, cov, w_prev, _ = _problem()
    cfg = PortfolioConfig(gamma=0.2)
    R = matrix_sqrt(cov)
    L, _ = projected_ambiguity_shape(cov, 4)
    layer = portfolio_layer(cfg, len(mu))
    mu_t = torch.tensor(mu, dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    R_t = torch.tensor(R, dtype=torch.float32).unsqueeze(0)
    L_t = torch.tensor(L, dtype=torch.float32).unsqueeze(0)
    wp_t = torch.tensor(w_prev, dtype=torch.float32).unsqueeze(0)
    r_t = torch.tensor([3.0], dtype=torch.float32, requires_grad=True)
    w_layer = layer(mu_t, R_t, L_t, wp_t, r_t)[0][0]
    w_cvx = solve_mvo(mu, cov, w_prev, cfg, robust_radius=3.0, L=L)
    assert np.allclose(w_layer.detach().numpy(), w_cvx, atol=2e-3)
    # Deterministic (radius 0) must also match, with full risk and factor-shape SOC.
    w_det_layer = layer(
        mu_t,
        R_t,
        L_t,
        wp_t,
        torch.tensor([0.0], dtype=torch.float32),
    )[0][0]
    w_det_cvx = solve_mvo(mu, cov, w_prev, cfg)
    assert np.allclose(w_det_layer.detach().numpy(), w_det_cvx, atol=2e-3)
    loss = (w_layer * torch.linspace(0.5, 1.5, len(mu))).sum()
    loss.backward()
    assert mu_t.grad is not None and torch.isfinite(mu_t.grad).all()
    assert mu_t.grad.abs().sum() > 0
    assert r_t.grad is not None and torch.isfinite(r_t.grad).all()


def test_layer_gradient_matches_finite_difference_at_interior_optimum():
    import torch

    cfg = PortfolioConfig(gamma=0.5, cost_rate=0.0, max_weight=0.6, turnover_cap=2.0)
    n = 5
    mu = np.array([1.00, 0.95, 0.90, 0.85, 0.80])
    cov = np.diag([1.0, 1.1, 0.9, 1.2, 1.0])
    R = matrix_sqrt(cov)
    L = matrix_sqrt(cov)
    w_prev = equal_weight(n)
    layer = portfolio_layer(cfg, n)
    v = np.array([0.3, -0.2, 0.5, 0.1, -0.4])

    def f(mu_np):
        w = solve_mvo(mu_np, cov, w_prev, cfg, include_cost=False, turnover_cap=2.0)
        return float(w @ v)

    mu_t = torch.tensor(mu, dtype=torch.float32).requires_grad_(True)
    w = layer(
        mu_t.unsqueeze(0),
        torch.tensor(R, dtype=torch.float32).unsqueeze(0),
        torch.tensor(L, dtype=torch.float32).unsqueeze(0),
        torch.tensor(w_prev, dtype=torch.float32).unsqueeze(0),
        torch.tensor([0.0], dtype=torch.float32),
    )[0][0]
    (w @ torch.tensor(v, dtype=torch.float32)).backward()
    grad_auto = mu_t.grad.detach().numpy()
    eps = 1e-3
    grad_fd = np.array(
        [
            (f(mu + eps * np.eye(n)[i]) - f(mu - eps * np.eye(n)[i])) / (2 * eps)
            for i in range(n)
        ]
    )
    assert np.allclose(grad_auto, grad_fd, atol=2e-2, rtol=2e-2)


def test_layer_zero_radius_is_feasible():
    import torch

    mu, cov, w_prev, _ = _problem()
    cfg = PortfolioConfig()
    R = matrix_sqrt(cov)
    L, _ = projected_ambiguity_shape(cov, 4)
    layer = portfolio_layer(cfg, len(mu))
    out = layer(
        torch.tensor(mu, dtype=torch.float32).unsqueeze(0),
        torch.tensor(R, dtype=torch.float32).unsqueeze(0),
        torch.tensor(L, dtype=torch.float32).unsqueeze(0),
        torch.tensor(w_prev, dtype=torch.float32).unsqueeze(0),
        torch.tensor([0.0], dtype=torch.float32),
    )[0]
    assert torch.isfinite(out).all()
    assert abs(float(out.sum()) - 1.0) < 1e-4


def test_drift_weights():
    w = np.array([0.5, 0.5])
    r = np.array([10.0, -10.0])
    drifted = drift_weights(w, r)
    assert np.allclose(drifted, np.array([0.55, 0.45]))
    assert abs(drifted.sum() - 1.0) < 1e-12
