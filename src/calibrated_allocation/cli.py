"""Command-line interface for calibrated-allocation."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from . import __version__
from . import config as C
from .data import load_dataset
from .provenance import environment_info, git_info, sha256_json
from .validation import (
    DataValidationError,
    strict_json_load,
    validate_panel,
    validate_result_artifacts,
    verify_manifest,
)


def _cmd_info(_args: argparse.Namespace) -> int:
    payload = {
        "version": __version__,
        "root": str(C.ROOT),
        "git": git_info(C.ROOT),
        "default_config_hash": sha256_json(
            {
                "portfolio": dataclasses.asdict(C.ExperimentConfig().portfolio),
                "model": dataclasses.asdict(C.ExperimentConfig().model),
            }
        ),
        "environment": environment_info(),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    checks: dict = {}
    try:
        data = load_dataset()
        checks["panel"] = validate_panel(data)
        try:
            from .data import load_adv_usd

            adv = load_adv_usd(data)
            checks["liquidity"] = {"adv_table": "valid", "shape": list(adv.shape)}
        except (FileNotFoundError, ValueError) as exc:
            raise DataValidationError(str(exc)) from exc
        if args.artifacts:
            out = Path(args.artifacts)
            if not out.is_absolute():
                out = C.ROOT / out
            perf_path = next(
                (
                    out / n
                    for n in ("performance.csv", "performance_seed_averaged.csv")
                    if (out / n).exists()
                ),
                None,
            )
            if perf_path is None:
                raise DataValidationError(f"missing performance table in {out}")
            weight_candidates = [out / "weights.npz", out / "overlay_weights.npz"]
            weight_path = next((p for p in weight_candidates if p.exists()), None)
            if weight_path is None:
                raise DataValidationError(
                    f"missing weights file in {out}: expected one of "
                    f"{[p.name for p in weight_candidates]} "
                )
            paths = [out / "results.json", perf_path, weight_path]
            missing = [str(p) for p in paths if not p.exists()]
            if missing:
                raise DataValidationError(f"missing artifacts: {missing}")
            manifest = out / "manifest.json"
            manifest_check = None
            if manifest.exists():
                strict_json_load(manifest)
                manifest_check = verify_manifest(out)
                if not manifest_check["ok"]:
                    raise DataValidationError(
                        f"manifest hash verification failed: {manifest_check}"
                    )
            results_obj = strict_json_load(out / "results.json")
            if results_obj.get("meta", {}).get("profile") == "v4-implementation-overlay":
                checks["schema"] = validate_result_artifacts(out)
            checks["artifacts"] = {
                "dir": str(out),
                "present": [p.name for p in paths],
                "manifest_present": manifest.exists(),
                "manifest_check": manifest_check,
            }
    except DataValidationError as exc:
        print(json.dumps({"ok": False, "error": str(exc), "checks": checks}, indent=2))
        return 1
    print(json.dumps({"ok": True, "checks": checks}, indent=2, default=str))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if args.profile == "v1":
        if args.output and args.output != "artifacts":
            print(
                "v1 writes to the repository artifacts/ directory; --output is ignored for v1.",
                file=sys.stderr,
            )
        from .experiment import run_experiment

        results = run_experiment(verbose=not args.quiet)
        print(f"v1 complete: {results['meta']['test_months']} test months")
        return 0

    expcfg = C.ExperimentConfig()
    if args.quick:
        model = dataclasses.replace(
            expcfg.model, dfl_epochs=2, dfl_patience=1, mse_epochs=10, mse_patience=5
        )
        expcfg = dataclasses.replace(expcfg, model=model, n_bootstrap=1, n_perturb=1)
    seeds = tuple(20261217 + i for i in range(max(1, int(args.seeds))))
    if args.profile == "v2":
        from .v2 import V2Config, run_v2_experiment

        out = args.output or "artifacts/v2"
        results = run_v2_experiment(
            output_dir=out,
            v2cfg=V2Config(
                seeds=seeds, quick=bool(args.quick), n_boot=80 if args.quick else 2000
            ),
            expcfg=expcfg,
            verbose=not args.quiet,
        )
        print(
            f"v2 complete: {len(results['meta']['seeds'])} seeds, {results['meta']['n_test_months']} test months"
        )
        print(f"Report: {Path(out) / 'report.md'}")
        return 0

    if args.profile == "v3":
        from .v3 import V3Config, run_v3_experiment

        out = args.output or "artifacts/v3"
        results = run_v3_experiment(
            output_dir=out,
            v3cfg=V3Config(
                seeds=seeds, quick=bool(args.quick), n_boot=80 if args.quick else 2000
            ),
            expcfg=expcfg,
            verbose=not args.quiet,
        )
        print(
            f"v3 complete: {len(results['meta']['seeds'])} seeds, {results['meta']['n_test_months']} test months"
        )
        print(f"Report: {Path(out) / 'report.md'}")
        return 0

    from .v4 import V4Config, run_v4_experiment

    out = args.output or "artifacts/v4"
    results = run_v4_experiment(
        output_dir=out,
        v4cfg=V4Config(seeds=seeds, quick=bool(args.quick)),
        verbose=not args.quiet,
    )
    print(
        f"v4 complete: {len(results['meta']['seeds'])} seeds, {results['meta']['n_test_months']} test months"
    )
    print(f"Report: {Path(out) / 'report.md'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="calibrated-allocation",
        description="Calibrated Allocation research pipeline",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show version, git state, and environment")
    p_info.set_defaults(func=_cmd_info)

    p_val = sub.add_parser(
        "validate",
        help="Validate the cached panel and optionally an artifact directory",
    )
    p_val.add_argument(
        "--artifacts", default=None, help="Optional artifact directory to validate"
    )
    p_val.set_defaults(func=_cmd_validate)

    p_run = sub.add_parser("run", help="Run the pipeline")
    p_run.add_argument("--profile", choices=["v1", "v2", "v3", "v4"], default="v4")
    p_run.add_argument(
        "--output", default=None, help="Output directory (v4 default artifacts/v4)"
    )
    p_run.add_argument(
        "--seeds",
        type=int,
        default=3,
        help="number of seeds (v2/v3 model seeds or v4 subset of saved v3 seeds)",
    )
    p_run.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke configuration; not for research claims",
    )
    p_run.add_argument("--quiet", action="store_true")
    p_run.set_defaults(func=_cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
