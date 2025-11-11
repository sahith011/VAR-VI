VI-VAR: Portfolio Stress Testing and Value at Risk (VaR) — Incorporating Current Market Conditions
===============================================================================================

Overview
--------
This repository implements the algorithms, examples, and deliverables from the paper “PORTFOLIO STRESS TESTING AND VALUE AT RISK (VAR) — INCORPORATING CURRENT MARKET CONDITIONS”. It provides:
- A Python package `vi_var` (installable locally) with:
  - `vi_var.data`: data loaders and synthetic data generator
  - `vi_var.cavi`: CAVI (VI) for the mixture model (Algorithm 1; eqs. 22–26)
  - `vi_var.v_predict`: `q_pred` (eq. 28), `p(dt)` (eq. 29), weighted empirical VaR (eq. 30)
  - `vi_var.stress`: stress-scenario pipeline: `Loss_{t,L,H}` (eq. 32), per-category fits, conditional estimates (eqs. 34–36)
  - `vi_var.utils`: helpers (z-scoring, buckets, plotting)
  - `vi_var.tests`: unit and small end-to-end tests
- A runnable Google Colab notebook under `notebooks/vi_var_colab.ipynb`
- Figures and CSV outputs in `outputs/`

Install (local)
---------------
Option A: pip install in editable mode
1) Create a virtual env (optional) and activate it
2) From repo root:
```
pip install -e .
```
This installs `vi_var` and dependencies (see `pyproject.toml` / `requirements.txt`).

Option B: requirements only
```
pip install -r requirements.txt
```

Run tests
---------
From repo root:
```
pytest -q
```
The tests include unit coverage for each module and an end-to-end synthetic pipeline.

Google Colab
------------
Open `notebooks/vi_var_colab.ipynb` in Colab and run all cells. The notebook:
- Loads synthetic data (or you can replace with real data)
- Calibrates the CAVI model (eqs. 22–26; Algorithm 1)
- Computes `q_pred` (eq. 28), `p(dt)` (eq. 29), and VaR via weighted historical outcomes (eq. 30)
- Produces 1-day and 10-day VaR at 95% and 97.5%
- Demonstrates a volatility spike scenario and adaptive VI VaR
- Designs a stress scenario and computes conditional risk factor shifts (eqs. 35–36)
- Saves outputs into `outputs/` (figures and CSVs)

API Highlights
--------------
- `vi_var.data.DataLoader.compute_historical_returns(...)`:
  - Implements Hist_Ret per paper definition (maps to eq. (6) buckets with `categorize_returns`).
- `vi_var.cavi.CAVI.fit(X, D_categories, n_categories, ...)`:
  - Implements Algorithm 1 and eqs. (22–26). Uses `digamma` in responsibilities; normalizes with log-sum-exp.
  - Returns `phi_tk`, `mu_hat_k`, `R_hat_k`, `alpha_hat_k`, ELBO trace, convergence flags.
- `vi_var.v_predict.VaRPredictor`:
  - `compute_q_pred` (eq. 28)
  - `compute_p_dt` (eq. 29)
  - `assign_prob_to_hist_returns` and `compute_empirical_var` (eq. 30)
  - Historical and Gaussian VaR baselines; multi-day VaR scaling
- `vi_var.stress.StressScenario`:
  - `compute_historical_losses` (eq. 32), category fits, bivariate calibrations
  - `compute_loss_probability` (eq. 34)
  - `compute_conditional_risk_factor_expectation` (eqs. 35–36)
  - Complete `design_stress_scenario(...)`

Math → Code Mapping
-------------------
- Eq. (6) categories: `vi_var.data.categorize_returns`
- Algorithm 1; Eqs. (22)–(26): `vi_var.cavi.CAVI._update_phi/_update_mu_hat/_update_R_hat/_update_alpha_hat`; ELBO in `_compute_elbo`
- Eq. (28): `vi_var.v_predict.VaRPredictor.compute_q_pred`
- Eq. (29): `vi_var.v_predict.VaRPredictor.compute_p_dt`
- Eq. (30): `vi_var.v_predict.VaRPredictor.assign_prob_to_hist_returns` and `compute_empirical_var`
- Eq. (32): `vi_var.stress.StressScenario.compute_historical_losses`
- Eqs. (34)–(36): `vi_var.stress.StressScenario.compute_loss_probability`, `compute_conditional_risk_factor_expectation`

Reproducibility
---------------
- All randomized routines accept `random_state`
- ELBO convergence tolerance and max iterations are configurable
- Multiple initializations can be scripted externally; take best ELBO

Saving Outputs
--------------
The notebook writes:
- `outputs/var_timeseries.csv`
- `outputs/cluster_probs.csv`
- `outputs/fig2_95_1day.png`
- `outputs/fig3_97.5_1day.png`
- Scenario CSVs (target loss, shocks)

Notes
-----
- Dependencies limited to numpy, pandas, scipy, scikit-learn, matplotlib, joblib, numba (optional).
- No heavy Bayesian libraries; CAVI implemented directly.
- All functions have docstrings noting shapes and equation references.

License
-------
For demonstration purposes.


