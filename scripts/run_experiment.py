"""Run the pre-registered experiment and write artifacts."""

import os

# Must be set before NumPy / torch / CVXPY import so BLAS pools initialize single-threaded.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

from threadpoolctl import threadpool_limits  # noqa: E402
from calibrated_allocation.experiment import run_experiment  # noqa: E402

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        results = run_experiment(verbose=True)
    print("Experiment complete.")
    print("Test months:", results["meta"]["test_months"])
    for name, stats in results["performance"].items():
        print(
            f"{name:28s} Sharpe={stats['sharpe']:6.3f} "
            f"AnnRet={stats['ann_geometric_return_pct']:7.2f}% "
            f"MaxDD={stats['max_drawdown_pct']:7.2f}%"
        )
