# Clean-Environment Reproducibility Check

**Date:** 2026-12-17
**Performed by:** project assistant (direct execution; not an independent external replication).
**Purpose:** verify that a researcher following the README from a fresh environment can
install the project, pass the tests, and regenerate the committed results end to end.

## 1. Clean virtual environment

A fresh virtual environment was created outside the repository:

```powershell
python -m venv $env:TEMP\ca_venv_readme
$py = "$env:TEMP\ca_venv_readme\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt
& $py -m pip install -e . --no-deps
& $py -m pytest -q
```

**Result:** exit 0; **25 passed** (only a `nonlinshrink` NumPy deprecation warning).
Pip resolved `torch 2.14.1+cpu`, `numpy 1.26.4`, `diffcp 1.1.8`, `cvxpylayers 0.1.9`,
`cvxpy 1.7.5`, `pandas 2.3.0`, `scipy 1.15.3`, and `scikit-learn 1.7.2`.

Audit commands run in the clean environment:

```powershell
& $py scripts/make_tables.py
& $py scripts/make_readme_assets.py
& $py scripts/robustness.py
```

**Result:** exit 0 for all three; `reports/generated_tables.md` and
`assets/headline_results.png` regenerated from the committed artifacts.

## 2. Clean-copy end-to-end experiment

To avoid overwriting (or depending on) the committed artifacts, `src/`, `data/`,
`scripts/`, `pyproject.toml`, and `requirements.txt` were copied to a temporary directory.
The experiment was run there with the fresh virtual environment and `PYTHONPATH` pointing
at the copy's `src/`:

```powershell
$dst = "$env:TEMP\ca_pipeline_check"
# copy src, data, scripts, pyproject.toml, requirements.txt to $dst
$env:PYTHONPATH = Join-Path $dst "src"
Set-Location $dst
& $py scripts/run_experiment.py *> artifacts\pipeline_check.log
```

**Result:** exit 0; the script printed `Experiment complete.` and all 15 strategy rows.
Runtime was about 6.5 minutes on the test CPU (single-threaded dense solves; slower
machines may take 15–30 minutes).

## 3. Comparison with committed artifacts

Both the regenerated and committed `artifacts/` were loaded and compared:

| Quantity | Maximum absolute difference |
|---|---:|
| Net Sharpe, all 15 strategies | **0.0** |
| Conformal coverage, all reported objects | **0.0** |
| All numeric arrays in `weights.npz` | **0.0** |
| Primary ΔSharpe (`dfl_adaptive_calibrated` vs `mvo_plugin`) | **0.0** (both −0.013612552564400637) |
| DFL early-stopping selected epochs | same (deterministic 3; adaptive 5) |

The clean-copy run is bit-for-bit identical to the committed artifacts on this CPU and
software stack, which is stronger than the expected rounding tolerance. Different BLAS,
solver, or OS versions may still change the last few digits of weights.

## 4. Scope and limits

- This check used the committed cached data. It did not re-download Yahoo Finance data
  (vendor revisions would change results).
- It was executed on Windows with Python 3.10.0 on the same machine that produced the
  original artifacts; macOS/Linux were not run here, though all commands are portable.
- It is a reproducibility check, not an independent scientific replication or a live
  trading validation.
