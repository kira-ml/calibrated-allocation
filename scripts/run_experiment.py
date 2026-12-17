"""Run the pre-registered experiment and write artifacts."""

from calibrated_allocation.experiment import run_experiment

if __name__ == "__main__":
    results = run_experiment(verbose=True)
    print("Experiment complete.")
    print("Test months:", results["meta"]["test_months"])
    for name, stats in results["performance"].items():
        print(
            f"{name:28s} Sharpe={stats['sharpe']:6.3f} "
            f"AnnRet={stats['ann_geometric_return_pct']:7.2f}% "
            f"MaxDD={stats['max_drawdown_pct']:7.2f}%"
        )
