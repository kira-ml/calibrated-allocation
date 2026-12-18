"""Input, artifact, and invariant validation for the research pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .provenance import sha256_file


class DataValidationError(ValueError):
    """Raised when a required data or artifact invariant fails."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DataValidationError(message)


def validate_panel(data: dict[str, Any]) -> dict[str, Any]:
    """Validate a point-in-time panel before training or backtesting.

    Returns a small JSON-serializable summary of shapes and diagnostics.
    """
    required = [
        "dates",
        "X",
        "state",
        "state_z",
        "target",
        "ret_next",
        "rf_next",
        "cov_lw",
        "cov_nl",
        "cov_rmt",
        "monthly_hist",
        "universe",
    ]
    for key in required:
        _require(key in data, f"panel is missing required key: {key}")

    dates = np.asarray(data["dates"])
    X = np.asarray(data["X"], dtype=float)
    state_z = np.asarray(data["state_z"], dtype=float)
    target = np.asarray(data["target"], dtype=float)
    ret_next = np.asarray(data["ret_next"], dtype=float)
    rf_next = np.asarray(data["rf_next"], dtype=float)
    cov = np.asarray(data["cov_lw"], dtype=float)
    universe = list(data["universe"])

    T = len(dates)
    _require(T > 0, "panel has no dates")
    _require(T == len(np.unique(dates)), "panel dates must be unique")
    _require(
        bool(np.all(np.diff(pd.DatetimeIndex(dates).asi8) > 0)),
        "panel dates must be strictly increasing",
    )
    _require(
        X.ndim == 3 and X.shape[0] == T and X.shape[1] == len(universe),
        "X must have shape (T, N, F)",
    )
    _require(
        state_z.ndim == 2 and state_z.shape[0] == T, "state_z must have shape (T, S)"
    )
    _require(target.shape == (T, len(universe)), "target must have shape (T, N)")
    _require(ret_next.shape == (T, len(universe)), "ret_next must have shape (T, N)")
    _require(rf_next.shape == (T,), "rf_next must have shape (T,)")
    _require(
        cov.shape == (T, len(universe), len(universe)),
        "cov_lw must have shape (T, N, N)",
    )

    for name, arr in [
        ("X", X),
        ("state_z", state_z),
        ("target", target),
        ("ret_next", ret_next),
        ("rf_next", rf_next),
        ("cov_lw", cov),
    ]:
        _require(bool(np.isfinite(arr).all()), f"{name} contains non-finite values")

    _require(
        bool(np.allclose(target.mean(axis=1), 0.0, atol=1e-8)),
        "target must be cross-sectionally demeaned",
    )
    _require(
        bool(np.allclose(cov, np.transpose(cov, (0, 2, 1)), atol=1e-6)),
        "cov_lw must be symmetric",
    )
    min_eig = float(np.min(np.linalg.eigvalsh(cov)))
    _require(
        min_eig > 0.0, f"cov_lw must be positive definite (min eigenvalue {min_eig})"
    )
    _require(
        bool(np.isfinite(data["monthly_hist"]).all()),
        "monthly_hist contains non-finite values",
    )

    summary = {
        "n_months": int(T),
        "n_assets": int(len(universe)),
        "n_asset_features": int(X.shape[2]),
        "n_state_features": int(state_z.shape[1]),
        "first_date": str(np.asarray(dates, dtype="datetime64[D]")[0]),
        "last_date": str(np.asarray(dates, dtype="datetime64[D]")[-1]),
        "min_cov_eigenvalue": min_eig,
        "target_mean_abs": float(np.mean(np.abs(target.mean(axis=1)))),
        "rf_next_mean_pct": float(np.mean(rf_next)),
    }
    return summary


def validate_result_artifacts(output_dir: Path) -> dict[str, Any]:
    """Validate the required result files for a v1/v2/v3 or v4 artifact directory."""
    output_dir = Path(output_dir)
    checks: list[str] = []
    results_path = output_dir / "results.json"
    _require(results_path.exists(), f"missing {results_path}")
    results = json.loads(
        results_path.read_text(encoding="utf-8"), parse_constant=_reject_constant
    )
    checks.append("results.json strict JSON")
    _require(
        "meta" in results and isinstance(results["meta"], dict),
        "results.json has no meta section",
    )
    profile = str(results["meta"].get("profile", ""))
    if profile == "v4-implementation-overlay":
        for key in (
            "config",
            "summary",
            "performance_seed_averaged",
            "sector_exposure",
            "overlay_delta",
        ):
            _require(key in results, f"v4 results.json missing section: {key}")
        _require(
            results["meta"].get("v3_manifest_verified") is True,
            "v4 results must record a verified v3 manifest",
        )
        _require(
            int(results["summary"].get("overlay_turnover_cap_violations", -1)) == 0,
            "v4 results record overlay turnover cap violations",
        )
        checks.append("v4 results.json schema")
        for name in (
            "performance_seed_averaged.csv",
            "overlay_weights.npz",
            "sector_exposure.csv",
            "overlay_delta.csv",
            "capacity_summary.csv",
            "impact_sensitivity.csv",
        ):
            _require((output_dir / name).exists(), f"missing {output_dir / name}")
            checks.append(f"{name} exists")
        z = np.load(output_dir / "overlay_weights.npz", allow_pickle=True)
        _require(
            "test_positions" in z.files, "overlay_weights.npz missing test_positions"
        )
        checks.append("overlay_weights.npz readable")
        return {
            "output_dir": str(output_dir),
            "profile": profile,
            "checks": checks,
            "n_strategies": len(results["meta"].get("strategies", [])),
        }

    _require(
        "performance" in results and isinstance(results["performance"], dict),
        "results.json has no performance map",
    )
    checks.append("results.json schema")
    perf_path = output_dir / "performance.csv"
    _require(perf_path.exists(), f"missing {perf_path}")
    checks.append("performance.csv exists")
    weights_path = output_dir / "weights.npz"
    if weights_path.exists():
        z = np.load(weights_path, allow_pickle=True)
        _require("test_positions" in z.files, "weights.npz missing test_positions")
        checks.append("weights.npz readable")
    return {
        "output_dir": str(output_dir),
        "profile": profile,
        "checks": checks,
        "n_strategies": len(results["performance"]),
    }


def _reject_constant(value: str) -> None:
    raise DataValidationError(f"non-finite JSON constant: {value}")


def strict_json_load(path: Path) -> Any:
    return json.loads(
        Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant
    )


def assert_close(
    value: float, expected: float, tol: float = 1e-9, name: str = "value"
) -> None:
    if not math.isfinite(float(value)) or not math.isfinite(float(expected)):
        raise DataValidationError(f"{name} is not finite")
    if abs(float(value) - float(expected)) > tol:
        raise DataValidationError(f"{name} mismatch: {value} vs {expected}")


def verify_manifest(output_dir: Path) -> dict[str, Any]:
    """Recompute SHA-256 hashes of every manifest output and report mismatches."""
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        raise DataValidationError(f"missing {manifest_path}")
    manifest = strict_json_load(manifest_path)
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise DataValidationError("manifest has no outputs mapping")
    missing: list[str] = []
    mismatched: list[str] = []
    for rel, meta in outputs.items():
        path = output_dir / rel
        if not path.exists():
            missing.append(rel)
            continue
        digest = sha256_file(path)
        if digest != meta.get("sha256"):
            mismatched.append(rel)
    return {
        "ok": not missing and not mismatched,
        "n_outputs": len(outputs),
        "missing": missing,
        "mismatched": mismatched,
    }
