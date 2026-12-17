"""Reproducibility provenance: hashing, environment capture, and manifests."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def git_info(root: Path) -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        try:
            out = subprocess.run(
                args, cwd=root, capture_output=True, text=True, timeout=10
            )
            return out.stdout.strip() if out.returncode == 0 else ""
        except Exception:  # noqa: BLE001
            return ""

    status = _run(["git", "status", "--porcelain"])
    return {
        "commit": _run(["git", "rev-parse", "HEAD"]) or "unknown",
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]) or "unknown",
        "dirty": bool(status),
        "dirty_paths": status.splitlines()[:50],
    }


def environment_info() -> dict[str, Any]:
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "torch",
        "cvxpy",
        "cvxpylayers",
        "clarabel",
        "osqp",
        "yfinance",
        "nonlinshrink",
        "matplotlib",
        "pytest",
        "threadpoolctl",
    ]
    versions: dict[str, str] = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": versions,
    }


def file_manifest(
    output_dir: Path,
    input_paths: list[Path] | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(p for p in output_dir.rglob("*") if p.is_file()):
        if path.name == "manifest.json":
            continue
        files[str(path.relative_to(output_dir)).replace("\\", "/")] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    inputs: dict[str, dict[str, Any]] = {}
    for path in input_paths or []:
        path = Path(path)
        if path.exists() and path.is_file():
            key = str(path)
            if root is not None:
                try:
                    key = str(path.resolve().relative_to(Path(root).resolve())).replace(
                        "\\", "/"
                    )
                except Exception:  # noqa: BLE001
                    key = path.name
            inputs[key] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    return {"outputs": files, "inputs": inputs}


def write_manifest(
    output_dir: Path,
    *,
    root: Path,
    config: dict[str, Any],
    input_paths: list[Path] | None = None,
    started_at: float | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    manifest = {
        "schema": "calibrated-allocation-manifest-v1",
        "created_unix": now,
        "created_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)),
        "elapsed_seconds": (now - started_at) if started_at else None,
        "git": git_info(root),
        "environment": environment_info(),
        "config": config,
        "config_hash": sha256_json(config),
        **file_manifest(output_dir, input_paths, root=root),
    }
    if extra:
        manifest["extra"] = extra
    path = output_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return path
