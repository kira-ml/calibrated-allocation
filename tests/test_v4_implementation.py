import numpy as np
import pandas as pd
import pytest

from calibrated_allocation import config as C
from calibrated_allocation.config import PortfolioConfig
from calibrated_allocation.data import load_adv_usd, load_dataset
from calibrated_allocation.implementation import (
    impact_coefficients,
    load_sector_map,
    min_sector_compliance_turnover,
    phase_in_sector_bounds,
    quadratic_impact_cost_series,
    sector_exposure_diagnostics,
    sector_matrix,
    solve_constrained_overlay,
)
from calibrated_allocation.portfolio import drift_weights
from calibrated_allocation.validation import (
    strict_json_load,
    validate_result_artifacts,
    verify_manifest,
)
from calibrated_allocation.v4 import V4Config, _validate_v4_config


def _four_sectors():
    """40 assets in 4 sectors of 10; each sector has gross 10 * 0.10 = 1.0 capacity."""
    G = np.zeros((40, 4))
    for k in range(4):
        G[k * 10 : (k + 1) * 10, k] = 1.0
    return G


def test_adv_table_is_aligned_and_positive():
    data = load_dataset()
    adv = load_adv_usd(data)
    assert adv.shape == (len(data["dates"]), len(data["universe"]))
    assert np.isfinite(adv).all() and (adv > 0).all()
    assert np.median(adv) > 1e6


def test_sector_matrix_is_one_hot_and_complete():
    data = load_dataset()
    G, names = sector_matrix(data["universe"])
    assert G.shape == (len(data["universe"]), len(names))
    assert np.allclose(G.sum(axis=1), 1.0)
    assert np.all(G.sum(axis=0) > 0)
    assert np.all((G == 0.0) | (G == 1.0))
    mapping = load_sector_map()
    assert mapping == {t: C.SECTOR_BY_TICKER[t] for t in data["universe"]}
    assert load_sector_map(C.ROOT / "data" / "sector_map.csv") == mapping
    G2, names2 = sector_matrix(data["universe"], mapping)
    assert np.allclose(G, G2) and names == names2
    with pytest.raises(KeyError):
        sector_matrix(["NOT_A_TICKER"])


def test_impact_formula_units_and_zero_aum():
    sigma = np.array([10.0, 20.0])
    adv = np.array([1e6, 2e6])
    coef = impact_coefficients(sigma, adv, aum_usd=1e8, eta=0.1)
    expected = 0.5 * 0.1 * sigma * (1e8 / adv)
    assert np.allclose(coef, expected)
    w = np.array([[0.5, 0.5], [0.6, 0.4]])
    wp = np.array([[0.4, 0.6], [0.6, 0.4]])
    costs = quadratic_impact_cost_series(
        w, wp, np.tile(sigma, (2, 1)), np.tile(adv, (2, 1)), 1e8
    )
    assert np.allclose(costs, [0.01 * coef[0] + 0.01 * coef[1], 0.0])
    zero = quadratic_impact_cost_series(
        w, wp, np.tile(sigma, (2, 1)), np.tile(adv, (2, 1)), 0.0
    )
    assert np.allclose(zero, 0.0)
    assert np.allclose(
        quadratic_impact_cost_series(
            w, wp, np.tile(sigma, (2, 1)), np.tile(adv, (2, 1)), 1e8, eta=0.0
        ),
        0.0,
    )
    with pytest.raises(ValueError):
        impact_coefficients(sigma, np.array([1e6, 0.0]), 1e8)
    with pytest.raises(ValueError):
        impact_coefficients(sigma, adv, -1.0)


def test_phase_in_bounds_preserve_turnover_feasibility():
    G = _four_sectors()
    w_prev = np.zeros(40)
    w_prev[:10] = 0.078  # sector A = 0.78
    w_prev[10:20] = 0.022  # sector B = 0.22
    bounds, required_l1 = phase_in_sector_bounds(w_prev, G, 0.25, 0.14)
    assert np.allclose(bounds, [0.64, 0.25, 0.25, 0.25])
    assert abs(required_l1 - 0.28) < 1e-12
    assert required_l1 <= PortfolioConfig().turnover_cap + 1e-12

    # Small breach: full compliance in one step.
    w_small = np.array([0.30, 0.24, 0.23, 0.23])
    bounds4, req4 = phase_in_sector_bounds(w_small, np.eye(4), 0.25, 0.14)
    assert np.allclose(bounds4, 0.25)
    assert abs(req4 - 0.10) < 1e-12

    # Two simultaneous breaches share the reduction budget proportionally.
    w_two = np.array([0.40, 0.40, 0.10, 0.10])
    bounds2, req2 = phase_in_sector_bounds(w_two, np.eye(4), 0.25, 0.14)
    assert np.allclose(bounds2, [0.33, 0.33, 0.25, 0.25])
    assert abs(req2 - 0.28) < 1e-12

    # A cap whose sector budgets cannot sum to one must fail fast.
    with pytest.raises(ValueError):
        phase_in_sector_bounds(np.array([0.8, 0.2]), np.eye(2), 0.25, 0.14)


def test_min_sector_compliance_turnover_lower_bound_and_diagnostics():
    G = _four_sectors()
    w = np.zeros(40)
    w[:10] = 0.048  # A = 0.48
    w[10:20] = 0.024  # B = 0.24
    w[20:30] = 0.014  # C = 0.14
    w[30:] = 0.014  # D = 0.14
    need = min_sector_compliance_turnover(w[None, :], G, 0.25)
    assert np.allclose(need, [2.0 * (0.48 - 0.25)])
    diag = sector_exposure_diagnostics(w[None, :], G)
    assert abs(diag["max_sector"] - 0.48) < 1e-12
    assert abs(sum(diag["sector_exposure_mean"]) - 1.0) < 1e-12


def test_constrained_overlay_respects_sector_turnover_and_box():
    G = _four_sectors()
    w_prev = np.zeros(40)
    w_prev[:10] = 0.078  # A = 0.78
    w_prev[10:20] = 0.022  # B = 0.22
    bounds, required_l1 = phase_in_sector_bounds(w_prev, G, 0.25, 0.14)
    assert abs(required_l1 - 0.28) < 1e-12
    target = np.zeros(40)
    target[:10] = 0.10  # wants 100% in sector A
    coef = impact_coefficients(np.full(40, 5.0), np.full(40, 1e9), aum_usd=1e9, eta=0.1)
    w = solve_constrained_overlay(
        target,
        w_prev,
        PortfolioConfig(),
        G,
        bounds,
        coef,
        tracking_scale=100.0,
    )
    assert w.shape == (40,)
    assert abs(float(w.sum()) - 1.0) <= 2e-4
    assert float(w.min()) >= -2e-4
    assert float(w.max()) <= 0.10 + 2e-4
    assert float(np.abs(w - w_prev).sum()) <= 0.30 + 2e-4
    assert np.all((w @ G) <= bounds + 5e-4)


def test_real_nine_sector_gt14pp_breach_is_feasible_and_phased():
    data = load_dataset()
    mapping = load_sector_map()
    G, names = sector_matrix(data["universe"], mapping)
    tech = names.index("Technology")
    idx = np.where(G[:, tech] == 1.0)[0]
    other = np.where(G[:, tech] == 0.0)[0]
    w_prev = np.zeros(len(data["universe"]))
    # Technology has 11 names; 0.06 each = 0.66 sector exposure, others 0.34 spread.
    w_prev[idx] = 0.06
    w_prev[other] = (1.0 - w_prev[idx].sum()) / len(other)
    assert np.all(w_prev >= 0.0) and np.all(w_prev <= 0.10 + 1e-12)
    exposure = float((w_prev @ G)[tech])
    assert exposure > 0.25 + 0.14
    bounds, required_l1 = phase_in_sector_bounds(w_prev, G, 0.25, 0.14)
    assert abs(required_l1 - 0.28) < 1e-12
    assert np.isclose(bounds[tech], exposure - 0.14, atol=1e-12)
    assert bounds[tech] > 0.25
    coef = impact_coefficients(
        np.full(len(w_prev), 5.0), np.full(len(w_prev), 1e9), aum_usd=1e9, eta=0.1
    )
    w = solve_constrained_overlay(
        w_prev, w_prev, PortfolioConfig(), G, bounds, coef, tracking_scale=100.0
    )
    assert abs(float(w.sum()) - 1.0) <= 2e-4
    assert float(np.abs(w - w_prev).sum()) <= 0.30 + 5e-4
    assert np.all((w @ G) <= bounds + 5e-4)


def test_v4_config_validation_rejects_infeasible_designs():
    G, _ = sector_matrix(load_dataset()["universe"])
    _validate_v4_config(V4Config(), PortfolioConfig(), G)
    with pytest.raises(ValueError):
        _validate_v4_config(V4Config(sector_reduction_cap=0.20), PortfolioConfig(), G)
    bad_G = np.zeros((10, 2))
    bad_G[:5, 0] = 1.0
    bad_G[5:, 1] = 1.0
    with pytest.raises(ValueError):
        _validate_v4_config(V4Config(), PortfolioConfig(), bad_G)
    with pytest.raises(ValueError):
        V4Config(sector_cap=1.2)
    with pytest.raises(ValueError):
        V4Config(n_boot=10)
    with pytest.raises(ValueError):
        V4Config(eta_grid=(0.1, -1.0))


def test_v4_artifacts_if_present_are_consistent():
    out = C.ROOT / "artifacts" / "v4"
    results_path = out / "results.json"
    if not results_path.exists():
        pytest.skip("v4 artifacts not generated yet")
    res = strict_json_load(results_path)
    assert res["meta"]["profile"] == "v4-implementation-overlay"
    assert res["meta"]["n_test_months"] == 94
    assert res["summary"]["overlay_turnover_cap_violations"] == 0
    assert res["summary"]["max_overlay_pretrade_sector"] > float(
        res["config"]["sector_cap"]
    )
    assert verify_manifest(out)["ok"] is True
    assert validate_result_artifacts(out)["profile"] == "v4-implementation-overlay"
    assert (out / "impact_sensitivity.csv").exists()

    data = load_dataset()
    adv = load_adv_usd(data)
    dates = data["dates"]
    bt_idx = np.where((dates >= C.WARMUP_START) & (dates <= C.TEST_END))[0]
    ret_bt = np.asarray(data["ret_next"][bt_idx], dtype=float)
    sigma_bt = np.sqrt(np.maximum(np.einsum("tii->ti", data["cov_lw"][bt_idx]), 1e-12))
    adv_bt = np.asarray(adv[bt_idx], dtype=float)
    cap = float(res["config"]["sector_cap"])
    eta = float(res["config"]["eta"])
    aum = float(res["config"]["aum_ref_bn"]) * 1e9
    G, _ = sector_matrix(data["universe"], load_sector_map())
    z = np.load(out / "overlay_weights.npz", allow_pickle=True)
    z3 = np.load(C.ROOT / "artifacts" / "v3" / "weights.npz", allow_pickle=True)
    test_positions = np.asarray(z["test_positions"], dtype=int)
    test_global = bt_idx[test_positions]
    rf = np.asarray(data["rf_next"][test_global], dtype=float)
    perf = pd.read_csv(out / "performance_by_seed.csv")
    n = len(data["universe"])
    max_net_diff = 0.0
    for seed in res["meta"]["seeds"]:
        for strategy in res["meta"]["strategies"]:
            w = np.asarray(z[f"w__{seed}__{strategy}"], dtype=float)
            wp = np.asarray(z[f"prev__{seed}__{strategy}"], dtype=float)
            assert np.allclose(w.sum(axis=1), 1.0, atol=2e-4)
            assert w.min() >= -2e-4
            assert w.max() <= 0.10 + 2e-4
            assert np.abs(w - wp).sum(axis=1).max() <= 0.30 + 5e-4
            assert (w[test_positions] @ G).max() <= cap + 5e-4
            assert np.allclose(wp[0], np.ones(n) / n, atol=1e-10)
            for j in range(1, len(bt_idx)):
                expected_prev = drift_weights(w[j - 1], ret_bt[j - 1])
                assert np.allclose(wp[j], expected_prev, atol=1e-10)

            turn = np.abs(w - wp).sum(axis=1)
            gross = np.sum(w * ret_bt, axis=1)
            impact = np.sum(
                0.5 * eta * sigma_bt * (aum / adv_bt) * (w - wp) ** 2, axis=1
            )
            net = gross - 0.10 * turn - impact
            ex = net[test_positions] - rf
            sharpe = float(ex.mean() * 12.0 / (ex.std(ddof=1) * np.sqrt(12.0)))
            row = perf[
                (perf["seed"] == seed)
                & (perf["strategy"] == strategy)
                & (perf["variant"] == "overlay")
            ]
            assert len(row) == 1
            max_net_diff = max(max_net_diff, abs(sharpe - float(row["sharpe"].iloc[0])))

            bw = np.asarray(z3[f"w__{seed}__{strategy}"], dtype=float)
            bwp = np.asarray(z3[f"prev__{seed}__{strategy}"], dtype=float)
            bturn = np.abs(bw - bwp).sum(axis=1)
            bgross = np.sum(bw * ret_bt, axis=1)
            bnet = bgross - 0.10 * bturn
            bex = bnet[test_positions] - rf
            bsharpe = float(bex.mean() * 12.0 / (bex.std(ddof=1) * np.sqrt(12.0)))
            brow = perf[
                (perf["seed"] == seed)
                & (perf["strategy"] == strategy)
                & (perf["variant"] == "base_linear")
            ]
            assert len(brow) == 1
            max_net_diff = max(
                max_net_diff, abs(bsharpe - float(brow["sharpe"].iloc[0]))
            )
    assert max_net_diff < 1e-8
