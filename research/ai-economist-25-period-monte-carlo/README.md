# AI Economist 25-Period Synthetic Monte Carlo

This folder contains a reproducible wrapper around the unmodified [Salesforce AI Economist](https://github.com/salesforce/ai-economist) Foundation simulator. It runs a grid search over fixed progressive tax schedules in the model's four-worker resource economy, then evaluates the selected schedule against zero tax on held-out random seeds.

## Important time-horizon caveat

The upstream framework measures episodes in **simulation timesteps**, not calendar years. The wrapper labels **40 game timesteps as one assumed year**, so 1,000 native timesteps become 25 assumed periods. This is an arbitrary scenario convention—not an empirical or documented conversion, and not a calibrated 25-year macroeconomic model. The results must not be represented as a real 25-year projection.

## Experiment choices

The objective is the model's `social_welfare/coin_eq_times_productivity` metric. The upstream code defines this using per-agent total coin endowment and equality (`1 − normalized Gini`). We evaluate seven fixed monotone schedules whose seven bracket rates rise from 0 to a candidate top rate between 0% and 60%. The grid winner is selected on 40 search seeds per candidate and compared with zero tax on 60 separate paired holdout seeds. All agents choose uniformly from legal actions; this is the upstream tutorial's random-action baseline, not trained reinforcement learning or a validated model of human behavior.

No empirical calibration, real-world currency, national population, or Cooperative AI Commons impact is represented. All trials are synthetic computer-generated episodes. No human data or human-participant experiments are used.

## Run it

The upstream repository is kept separate and unmodified. Clone it locally, create an isolated Python environment, and install the small runtime set (the upstream release has old pinned dependencies and uses removed NumPy aliases; the wrapper supplies runtime-only alias shims):

```bash
git clone --depth 1 https://github.com/salesforce/ai-economist.git /path/to/ai-economist
python3 -m venv /path/to/venv
/path/to/venv/bin/pip install 'numpy==1.26.4' 'scipy>=1.11,<2' 'matplotlib>=3.7,<4' 'pyyaml>=6,<7' 'lz4>=4,<5' 'pycryptodome>=3.20' GPUtil
AI_ECONOMIST_REPO=/path/to/ai-economist /path/to/venv/bin/python run_monte_carlo.py --search-reps 40 --holdout-reps 60 --workers 4
```

The defaults run a 25-period horizon with 40 timesteps per assumed year, 40 search replications per policy, 60 holdout replications per evaluated policy, seven tax schedules, and a fixed base seed. The full experiment is compute-intensive; use fewer replications only for a smoke test, not for the reported default results.

## Outputs

The script writes `report.md`, `monte_carlo_results.png`, `policy_search_summary.csv`, `holdout_summary.csv`, `paired_holdout_comparison.csv`, `episode_results.csv`, and `yearly_results.csv` into its output directory.

## Source and license

The upstream source is [Salesforce AI Economist](https://github.com/salesforce/ai-economist), licensed under BSD-3-Clause. Its [simulation card](https://github.com/salesforce/ai-economist/blob/master/Simulation_Card_Foundation_Economic_Simulation_Framework.pdf) describes intended use for synthetic tax-policy, productivity, and equality research; it also warns that the environment is not based on observational data for a particular society and should not be used to set real-world tax policy. The local checkout used for this run is commit `a84d5f3fdcabb207d9fde7754d34906903b3e184`.


The report, wrapper, and generated output files included in this repository are licensed under CC BY 4.0 (see the repository-root `LICENSE`). BSD-3-Clause applies to the separate Salesforce AI Economist upstream source only; no upstream source files are included here.
