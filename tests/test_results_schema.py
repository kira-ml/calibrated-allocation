import json

import numpy as np
import pytest

from calibrated_allocation import config as C


def _reject_constant(value):
    raise ValueError(f"non-finite JSON constant: {value}")


def test_results_json_is_strict_and_complete():
    path = C.ARTIFACTS / "results.json"
    if not path.exists():
        pytest.skip("results.json not generated yet")
    res = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    for key in (
        "meta",
        "training",
        "conformal",
        "performance",
        "optimism",
        "regret",
        "instability",
        "bootstrap",
    ):
        assert key in res
    assert res["meta"]["n_assets"] == 50
    assert res["meta"]["test_months"] == 94
    assert len(res["performance"]) >= 15
    assert "dfl_adaptive_factor" in res["conformal"]["coverage"]


def test_weights_npz_shapes_if_present():
    path = C.ARTIFACTS / "weights.npz"
    if not path.exists():
        pytest.skip("weights.npz not generated yet")
    z = np.load(path, allow_pickle=True)
    assert "w_dfl_adaptive_calibrated" in z.files
    assert "prev_dfl_adaptive_calibrated" in z.files
    w = z["w_dfl_adaptive_calibrated"]
    assert w.shape[1] == 50
    assert np.all(w >= -1e-6)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-4)
    assert np.all(w <= 0.10 + 1e-4)
    test_positions = z["test_positions"].astype(int)
    assert len(test_positions) == 94
