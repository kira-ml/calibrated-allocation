# Source Log and Method Provenance

Access date for all entries: 2026-12-17. Status is claim-level verification at the
method-description level (paper metadata and abstract/known result checked; full proofs not
re-derived).

| ID | Citation | Type / tier | Used for | Verification |
|---|---|---|---|---|
| S1 | Michaud, R. O. (1989). "The Markowitz Optimization Enigma: Is 'Optimized' Optimal?" *Financial Analysts Journal* 45(1), 31–42. DOI: 10.2469/faj.v45.n1.31 | Peer-reviewed, A | Optimizer's-curse premise; error maximization | Metadata and abstract verified via CFA Institute / Crossref / search. |
| S2 | Michaud, R. O. (1998). *Efficient Asset Management: A Practical Guide to Stock Portfolio Optimization and Asset Allocation*. Harvard Business School Press. (2nd ed. Oxford University Press, 2008.) | Book, B | Resampled efficient frontier baseline | Publisher page verified via Oxford University Press / search. |
| S3 | Ledoit, O., & Wolf, M. (2004). "A well-conditioned estimator for large-dimensional covariance matrices." *Journal of Multivariate Analysis* 88(2), 365–411. DOI: 10.1016/S0047-259X(03)00096-4 | Peer-reviewed, A | Linear shrinkage covariance baseline | Crossref metadata verified. |
| S4 | Ledoit, O., & Wolf, M. (2020). "Analytical nonlinear shrinkage of large-dimensional covariance matrices." *Annals of Statistics* 48(5), 3043–3065. DOI: 10.1214/19-AOS1921 | Peer-reviewed, A | Nonlinear shrinkage baseline; `nonlinshrink` package implements this formula | Project Euclid metadata/abstract verified. The Python wrapper is `nonlinshrink==0.7`, not written by the authors; implementation risk noted. |
| S5 | López de Prado, M. (2016). "Building Diversified Portfolios that Outperform Out of Sample." *Journal of Portfolio Management* 42(4), 59–69. SSRN 2713516. | Peer-reviewed/practitioner, B | HRP baseline | SSRN metadata and DOI record verified; exact journal pages from SSRN record. |
| S6 | Raffinot, T. (2018). "The Hierarchical Equal Risk Contribution Portfolio." SSRN 3237540. | Working paper, B/M | HERC baseline | SSRN metadata verified. Our HERC split is a simplified equal-cluster-risk recursive allocation, not a line-for-line replication of the paper's algorithm. |
| S7 | Black, F., & Litterman, R. (1992). "Global Portfolio Optimization." *Financial Analysts Journal* 48(5), 28–43. DOI: 10.2469/faj.v48.n5.28 | Peer-reviewed, A | Black–Litterman baseline | Crossref metadata verified. |
| S8 | Laloux, L., Cizeau, P., Bouchaud, J.-P., & Potters, M. (1999). "Noise Dressing of Financial Correlation Matrices." *Physical Review Letters* 83, 1467. DOI: 10.1103/PhysRevLett.83.1467 | Peer-reviewed, A | RMT/Marchenko–Pastur eigenvalue cleaning | Crossref metadata verified. Implementation is a standard MP-edge clipping, not the paper's full inverse-participation-ratio method. |
| S9 | Donti, P. L., Amos, B., & Kolter, J. Z. (2017). "Task-based End-to-end Model Learning in Stochastic Optimization." *NeurIPS 2017*. arXiv:1703.04529 | Conference, A | Task-based / decision-focused learning premise | arXiv and NeurIPS proceedings verified. |
| S10 | Amos, B., & Kolter, J. Z. (2017). "OptNet: Differentiable Optimization as a Layer in Neural Networks." *ICML 2017*. arXiv:1703.00443 | Conference, A | Implicit differentiation through QPs | arXiv metadata verified. |
| S11 | Agrawal, A., Amos, B., Barratt, S., Boyd, S., Diamond, S., & Kolter, J. Z. (2019). "Differentiable Convex Optimization Layers." *NeurIPS 2019*. arXiv:1910.12430 | Conference, A | CVXPYlayers / DPP / implicit KKT differentiation | arXiv metadata verified; CVXPYlayers docs checked with Context7. |
| S12 | Elmachtoub, A. N., & Grigas, P. (2022). "Smart 'Predict, then Optimize'." *Management Science* 68(1), 9–26. DOI: 10.1287/mnsc.2020.3922 | Peer-reviewed, A | SPO+ surrogate loss (conceptually considered; not used in the main run) | Crossref metadata verified. |
| S13 | Romano, Y., Patterson, E., & Candès, E. J. (2019). "Conformalized Quantile Regression." *NeurIPS 2019*. arXiv:1905.03222 | Conference, A | Adaptive-radius conformal calibration (CQR-style ratio) | arXiv and NeurIPS metadata verified. |
| S14 | Mohajerin Esfahani, P., & Kuhn, D. (2018). "Data-driven distributionally robust optimization using the Wasserstein metric." *Mathematical Programming* 167, 115–166. DOI: 10.1007/s10107-017-1172-1 | Peer-reviewed, A | DRO background / robustness motivation | Crossref metadata verified. |
| S15 | Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer. | Book, A/M | Split conformal prediction foundation | Standard reference; not separately fetched. |
| S16 | Context7 documentation: CVXPYlayers (`/cvxpy/cvxpylayers`) solver/DPP examples; CVXPY (`/cvxpy/cvxpy`) SOCP and Clarabel options. | Documentation, M | Correct API use for `CvxpyLayer`, SOCP, Clarabel | Retrieved 2026-12-17 via Context7. Note: installed `cvxpylayers==0.1.9` has a narrower constructor than current docs (`solver=` keyword is not supported in this wheel); code uses the installed API and tests verify it. |

## Search and counter-search log

- **Data:** Yahoo Finance via `yfinance` for 83 candidate large caps listed before 2002,
  plus SPY and `^IRX`, 2002-01-01 to 2026-12-01. Candidate filter: full adjusted-close
  coverage; top 50 by 2003–2004 median dollar volume.
- **Counter-evidence searched:** known DRO collapse to 1/N / extreme conservatism;
  survivorship-bias critique; cost and turnover sensitivity. We explicitly include a
  full-dimensional conformal robust baseline to test the collapse mechanism rather than
  hiding it.
- **Coverage limits:** no CRSP/WRDS audit; no point-in-time index membership; no live
  trading; no formal proof of the non-smooth active-set differentiability beyond the KKT
  implicit function assumptions; CVXPYlayers `diffcp` fallback solver is SCS in the
  installed version.
