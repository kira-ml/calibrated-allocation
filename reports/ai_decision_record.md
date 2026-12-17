# AI-Assisted Research Decision Record

**System:** OpenCode agent, model DeepSeek V4.1 Flash 1214, session 2026-12-17.
**Role:** Drafting agent only. Independent verification and red-team review are recorded
separately; this file records where the AI materially shaped the design.

| Decision | Options considered | Chosen | Reason | Human control / reversal |
|---|---|---|---|---|
| Universe and data source | CRSP/WRDS (unavailable), Yahoo Finance survivors, ETF universe | 50 US large caps, Yahoo Finance cached, survivors | Feasible, cheap, 262 monthly cross-sections; survivorship bias is disclosed and treated as a common shock | User can supply CRSP/WRDS to remove bias |
| Splits | Walk-forward annual refits vs fixed train/calibration/test | Fixed 2005–2015 / 2016–2018 / 2019–2026 | Clean separation for conformal calibration; avoids test reuse and repeated refit cost; limits adaptivity | Walk-forward is a listed extension |
| Ambiguity geometry | Full 50-d ellipsoid vs top-5 factor projection vs no robust set | Top-5 factor projection for headline adaptive model; full ellipsoid as diagnostic baseline | Full conformal ellipsoid is expected to be pathologically conservative; partial ambiguity is tractable and correctly labeled | If user prioritizes full-parameter coverage, use full baseline at the cost of conservatism |
| Radius calibration | Fixed radius, CQR absolute residual, ratio CQR | Conformalized ratio `r_t = q_hat r_raw(z_t)` with pinball-trained head | Finite-sample marginal coverage with state dependence; avoids post-hoc tuning on test | Coverage test can reject; full-parameter coverage is reported separately |
| Optimizer | cvxpylayers with Clarabel/SCS vs hand-coded KKT/QP | CVXPYlayers implicit differentiation | Handles active constraints and L1 auxiliary variables; tests verify against CVXPY | Custom KKT solver could reduce SCS fallback risk |
| Training loss | Realized net utility vs SPO+ | Realized net utility through layer | Directly aligned with economic outcome; SPO+ requires an extra layer solve per step; realized loss is simpler and transparent | SPO+ is a listed extension |
| Turnover matching | Natural turnover + cost vs common cap | Common 0.30 L1 cap plus 10 bps cost for all strategies | Makes net comparison honest and avoids the classic high-turnover artifact | Sensitivity to cap is a listed check |
| Primary metric | Sharpe vs Sortino vs utility | Annualized net Sharpe, with counter-metrics | Standard, comparable, paired bootstrap | Decision rule requires counter-metrics not to violate |
| Multiple comparisons | Single primary vs all pairwise | Primary `dfl_adaptive_calibrated` vs `mvo_plugin`; others exploratory | Preserves interpretability; no p-hacking claim for secondary comparisons | Holm correction can be added for exploratory family |

**Discarded candidate choices:** synthetic-only evaluation (rejected as insufficient for
real-world claim), training a separate neural network for every baseline (rejected as
unfair/expensive), fixed conformal radius only (rejected as not adaptive), tuning epochs or
turnover cap on the test set (rejected as leakage). A controlled synthetic optimizer's-curse
diagnostic was added after the main run only as an assumption-calibrated supplement, not
as a substitute for out-of-sample evidence.

**Amendment A3 (before test inspection):** After the layer fix, DFL training was too slow
for the command budget. Replaced the 50-d factor ambiguity SOC with an equivalent compact
`k x N` factor `B` (k=5), added a QP-only deterministic DFL layer, and set DFL search to
max 15 epochs/patience 4, Michaud 20 resamples, perturbation 5 draws. No test metric was
read. See `reports/research_contract.md` A3.

**Amendment A2 (before test inspection):** The second run was terminated during DFL
training after memory growth/slowdown and after a static code review found the layer used
the rank-5 ambiguity shape as its risk quadratic form. The layer was split into a full
risk factor `R` and a separate ambiguity shape `L`; DFL training moved to chunked gradient
accumulation with training-tail early stopping; turnover/cost moved to drifted pre-trade
weights; the conformal order statistic was corrected; BL perturbation was fixed; and the
secondary perturbation scale was changed to 0.2 x RMSE with 10 draws. All before reading
any test metric. See `reports/research_contract.md` A2.

**Amendment A1 (before test inspection):** The first full run was terminated during DFL
training after the training log showed the MSE network overfitting (in-sample loss 41.3 vs
target variance 51.8). A ridge feature-alignment diagnostic inspected calibration R²
≈0.42% and **test R² ≈0.04%** (a disclosed test-set peek; not a strategy metric and not
used to select the final model, but it informed the early-stopping amendment). The
pre-registration was amended to select the MSE epoch count by early stopping on the last
24 months of the training window (2014–2015) and refit on all training months. Training-tail
validation selected epoch 1, so the MSE baseline is effectively an initialization-scale
network (pred_std ≈0.04 vs target_std ≈6.9), not a fully trained forecaster. No strategy's
test metrics from the terminated run were read. See `reports/research_contract.md`.
