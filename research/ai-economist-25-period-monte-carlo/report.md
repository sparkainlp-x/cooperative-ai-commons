# Synthetic AI Economist Monte Carlo: 25 Assumed Years

## Main result

The best of the **7 prespecified fixed tax schedules** on the search-seed sample had a top marginal rate of **40%**. On the independent held-out seed sample, the selected schedule's mean 25-period welfare score was **34.214** (95% Monte Carlo t interval 31.521 to 36.908), compared with **32.624** for the zero-tax schedule. The paired held-out difference was **1.590** (95% CI -0.598 to 3.778; 60 paired seeds).

These values are outputs of a **synthetic computer model**, not economic forecasts or evidence about any real population, country, project, or policy. A confidence interval here reflects only Monte Carlo sampling variability inside this model; it does not cover structural uncertainty or model misspecification.

## What was simulated

The run used Salesforce's [AI Economist Foundation](https://github.com/salesforce/ai-economist), an open-source toy economy with four worker agents, a resource map, building/trading mechanics, and periodic income taxation. We used its reported `social_welfare/coin_eq_times_productivity` metric. In the model, productivity is total agent coin endowment, equality is one minus the normalized Gini index of coin endowments, and the welfare metric is their product after the model's per-agent normalization. This is **not GDP, income, wellbeing, or a validated social-welfare measure for people**.

A grid search compared monotone seven-bracket schedules with top rates from 0% to 60%, in equal increments. The schedule was chosen by mean welfare across 25 equally weighted assumed periods in the search sample (40 independent seeds per candidate). The selected schedule was then compared with zero tax on separate held-out seeds (60 per policy). The tax schedule is fixed rather than learned by reinforcement learning. Worker and planner actions were sampled uniformly from the model's legal action masks, as in the upstream tutorial's random-action baseline; these are not trained or empirically calibrated human-behavior policies.

## How “25 years” was operationalized

The upstream model defines episode length in **simulation timesteps**, not calendar years. For this illustrative wrapper only, **40 game timesteps were labelled as one assumed year**, yielding 1000 native timesteps. The tax schedule is applied once per assumed year. There is no evidence that 40 game actions equal one real year, and the model does not implement a calibrated 25-year macroeconomic process. Treat the output as a 25-period sensitivity experiment with an arbitrary time label—not as a validated 25-year projection.

## Limits and research status

The upstream [simulation card](https://github.com/salesforce/ai-economist/blob/master/Simulation_Card_Foundation_Economic_Simulation_Framework.pdf) says Foundation was designed for tax-policy research and productivity/equality experiments, is not based on observational data for a particular society, omits real human behavioral and social interactions, and should not be used to reconfigure real-world tax policy. The present wrapper adds further limits: very small agent population, random legal actions, simplified fixed tax schedules, no real-world currency or demographic calibration, and no validated uncertainty distributions. Grid search is limited to the listed candidate policies and its winner is not a global optimum.

**No human data or human-participant experiments were used.** All randomness is computer-generated. This is not a validated safety, medical, financial, or child-safeguarding system, and it does not estimate Cooperative AI Commons outcomes.

## Reproducibility and files

- Upstream repository commit: `a84d5f3fdcabb207d9fde7754d34906903b3e184` (local clone left clean; no upstream edits or publication).
- Episodes: 400; search seeds: 40 per candidate; held-out seeds: 60 per evaluated policy.
- Base seed: 20261031; workers: 4; selected schedule's search mean: 34.298.
- The script calls the upstream repository directly. NumPy compatibility aliases are supplied at runtime only; upstream code files are unchanged.

See `monte_carlo_results.png`, `policy_search_summary.csv`, `holdout_summary.csv`, `paired_holdout_comparison.csv`, `episode_results.csv`, and `yearly_results.csv` for plots and data. The report, wrapper, and generated outputs in this repository are licensed under CC BY 4.0. The separate Salesforce AI Economist upstream source is licensed under BSD-3-Clause; it is not copied here and remains unmodified in its separate repository.
