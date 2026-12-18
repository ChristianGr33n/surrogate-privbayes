# Zero-Cost Structure Selection for Differentially Private Tabular Synthesis via Schema-Only LLM Surrogates

**Course:** CS 9866A: Topics in Data Management (Fall 2026, Western University)  
**Author:** Christian Green  
**Instructor:** Dr. Mostafa Milani

This project extends Hod, Rosenblatt, and Stoyanovich (2025) from outer-loop differentially private (DP) auxiliary tasks to **Task 4: Zero-Cost Structure Selection** inside PrivBayes. Rather than spending 20%–50% of the privacy budget $\epsilon$ on private Exponential Mechanism structure discovery, we select the $k$-degree Bayesian network directed acyclic graph (DAG) on synthetic records generated strictly from public schema metadata via an LLM ($\Delta\epsilon = 0$) and allocate 100% of $\epsilon$ to Laplace marginal measurement.

## Repository Structure

- `src/` — Core modules (`config.py`, `data.py`, `surrogate.py`, `privbayes.py`, `metrics.py`, `plot_results.py`).
- `data/` — Public schemas, processed splits, and cached LLM/Uniform surrogates (`adult/`, `edad/`).
- `results/` — Experiment CSVs (`experiment_results.csv`, `summary_metrics.csv`) and LaTeX tables (`tables/`).
- `plots/` — Generated PDF and PNG figures (`fig1`–`fig4`).
- `tests/` — 45 unit tests (isolation, DP accounting, metrics, plots).
- `run_experiments.py` — Multi-regime benchmark CLI (`--quick` or `--full`).
- `requirements.txt` & `pyproject.toml` — Python dependencies and pytest configuration.

## Setup

Create a Python 3.10+ virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running Tests

Run the full unit test suite (verifies AST-level zero-leakage isolation in `src/surrogate.py`, exact $\epsilon_{\text{select}} + \epsilon_{\text{measure}} = \epsilon$ accounting, DAG acyclicity, CPT normalization, TVD bounds, and plot generation):

```bash
pytest -q
```

## Reproducing Experiments Offline (Using Cached Surrogates)

All generated schemas, splits, and cached `surrogate_llm.csv` tables are included under `data/adult/` and `data/edad/` so the full benchmark can be reproduced without API calls.

1. **Quick smoke test** (2 seeds, 2 privacy budgets):

   ```bash
   python run_experiments.py --quick
   ```

2. **Full 540-run benchmark** (3 regimes $\times$ 6 methods $\times$ 6 $\epsilon$ values $\times$ 5 seeds):

   ```bash
   python run_experiments.py --full
   ```

3. **Regenerate figures (`plots/`) and LaTeX tables (`results/tables/`)** from `results/summary_metrics.csv`:

   ```bash
   python -m src.plot_results
   ```

## Optional: Regenerating Splits and LLM Surrogates

To rebuild datasets and public schemas from raw sources (`data/raw/`) or regenerate LLM surrogates with a Gemini API key:

```bash
python -m src.data --dataset all
export GEMINI_API_KEY="your-api-key"
python -m src.surrogate --dataset all --force
```
