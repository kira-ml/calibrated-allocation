"""One-command flagship orchestrator: optional data refresh, run, validate, tests."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

from calibrated_allocation import config as C  # noqa: E402
from calibrated_allocation.validation import validate_panel  # noqa: E402

DEFAULT_OUTPUT = {
    "v1": "artifacts",
    "v2": "artifacts/v2",
    "v3": "artifacts/v3",
    "v4": "artifacts/v4",
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the flagship calibrated-allocation workflow"
    )
    parser.add_argument("--profile", choices=["v1", "v2", "v3", "v4"], default="v4")
    parser.add_argument(
        "--output",
        default=None,
        help="Output directory (defaults: v2 artifacts/v2, v3 artifacts/v3, v4 artifacts/v4)",
    )
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument(
        "--quick", action="store_true", help="Fast smoke run; not for research claims"
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Re-download Yahoo data and rebuild panel/liquidity tables first",
    )
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    if args.refresh_data:
        from calibrated_allocation.data import build_dataset

        print(
            "Refreshing raw data from Yahoo Finance and rebuilding panel...", flush=True
        )
        build_dataset(force_download=True)

    from calibrated_allocation.data import load_dataset, load_adv_usd

    validate_panel(load_dataset())
    try:
        load_adv_usd(load_dataset())
    except (FileNotFoundError, ValueError) as exc:
        print(f"Liquidity table validation failed: {exc}", flush=True)
        return 1
    print("Panel and liquidity table validation passed.", flush=True)

    out = args.output or DEFAULT_OUTPUT[args.profile]
    cmd = [
        sys.executable,
        "-m",
        "calibrated_allocation",
        "run",
        "--profile",
        args.profile,
    ]
    if args.profile in ("v2", "v3", "v4"):
        cmd += ["--output", out, "--seeds", str(args.seeds)]
    if args.quick:
        cmd.append("--quick")
    rc = subprocess.run(cmd, cwd=C.ROOT).returncode
    if rc != 0:
        return rc

    out_path = C.ROOT / out if not os.path.isabs(out) else os.path.abspath(out)
    if args.profile in ("v2", "v3", "v4"):
        rc = subprocess.run(
            [
                sys.executable,
                "-m",
                "calibrated_allocation",
                "validate",
                "--artifacts",
                str(out_path),
            ],
            cwd=C.ROOT,
        ).returncode
        if rc != 0:
            return rc

    if not args.skip_tests:
        rc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"], cwd=C.ROOT
        ).returncode
        if rc != 0:
            return rc
    print("Workflow complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
