## Purpose

This file gives concise, actionable guidance so an AI coding agent can be immediately productive in this repo.

## Quick commands

- Install locally (editable):

  pip install -e .

- Install deps only:

  pip install -r requirements.txt

- Run tests (project root):

  pytest -q

- Open the working notebook: `notebooks/vi_var_colab.ipynb` (Google Colab recommended).

## Big-picture architecture (what to read first)

- Package: `vi_var/`
  - `vi_var/data.py` — data loaders, synthetic data, `categorize_returns` (maps to Eq. 6)
  - `vi_var/cavi.py` — the CAVI implementation (Algorithm 1; Eqs. 22–26). Look for `_update_phi`, `_update_mu_hat`, `_update_R_hat`, `_update_alpha_hat`, and `_compute_elbo`.
  - `vi_var/v_predict.py` — `VaRPredictor` with `compute_q_pred`, `compute_p_dt`, and empirical VaR methods (Eqs. 28–30).
  - `vi_var/stress.py` — `StressScenario` pipeline (Eqs. 32, 34–36); computes historical losses and conditional expectations.
  - `vi_var/utils.py` — helpers (z-scoring, buckets, plotting). 

Data flow (high level): DataLoader -> CAVI.fit (learn cluster probs & params) -> VaRPredictor (compute q_pred & p_dt) -> StressScenario (build scenario losses & conditional shifts). The notebook `notebooks/vi_var_colab.ipynb` shows an end-to-end example producing CSV/PNG under `outputs/`.

## Project-specific conventions and patterns

- Math-to-code mapping is explicit: most functions reference equation numbers in their docstrings; use those as authoritative mapping.

- Naming conventions:
  - Methods implementing equations are named `compute_*` (e.g., `compute_q_pred`) or `_update_*` for internal CAVI steps.
  - Objects often return ELBO traces and parameter dicts; prefer the ELBO when comparing multiple initializations.

- Stability and numerics:
  - CAVI uses digamma/log-sum-exp patterns; be cautious editing those lines in `vi_var/cavi.py`—numerical stability is deliberate.
  - Randomness control: most public functions accept `random_state`. Tests and reproducibility expect this.

- Outputs: The notebook writes CSV/PNG to `outputs/`. Tests assume synthetic data pipelines; avoid hard-coded external data paths.

## Typical developer workflows

- Local development: create venv, pip install -e ., run `pytest -q` frequently.

- Running a single test file or test:

  pytest vi_var/tests/test_cavi.py -q

- Iterating on algorithm changes:
  1. Run the small unit test for the module (e.g., `test_cavi.py`).
  2. Inspect ELBO traces returned by `CAVI.fit` to ensure ELBO increases and converge criteria unchanged.
  3. Run integration tests (`test_integration.py`) to verify downstream VaR numbers.

## Integration points and external dependencies

- No external web services. Dependencies are standard scientific Python stack: numpy, pandas, scipy, scikit-learn, matplotlib, joblib; numba is optional.

- The Colab notebook demonstrates the canonical integration path and output file locations — follow it for reproducible runs.

## Files to reference when coding or reviewing

- `vi_var/cavi.py` — core algorithm; highest-risk edits.
- `vi_var/v_predict.py` — mapping from learned params to VaR output.
- `vi_var/stress.py` — scenario design and conditional expectations.
- `vi_var/data.py` — how returns are bucketed and how synthetic data is generated.
- `notebooks/vi_var_colab.ipynb` — executable example and expected outputs under `outputs/`.
- `vi_var/tests/*` — unit and integration tests; run these locally after changes.

## Quick examples (what an agent should do first)

- To validate a change to CAVI:
  - Run `pytest vi_var/tests/test_cavi.py -q`.
  - Compare ELBO traces and ensure convergence flags are unchanged.

- To regenerate notebook outputs locally: install editable package, open notebook in Colab, and run all cells. Outputs are written to `outputs/`.

## What *not* to change lightly

- Low-level numerical routines in `vi_var/cavi.py` (digamma usage, log-sum-exp), and the shapes/ordering of arrays returned by public functions — tests and notebook rely on them.

## Feedback requested

If anything is unclear or a key workflow is missing (for example, CI commands, a required conda environment, or a dataset path), tell me what to add and I will update this file.
