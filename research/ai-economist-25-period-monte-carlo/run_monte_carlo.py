#!/usr/bin/env python3
"""Synthetic 25-period Monte Carlo using the unmodified Salesforce AI Economist.

This wrapper calls the upstream Foundation model; it does not patch or modify
its source. The 40 model-timestep -> 1 assumed year mapping is an illustrative
scenario assumption only, not a calibrated conversion to calendar time.
"""
from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

UPSTREAM_REPO = Path(os.environ.get("AI_ECONOMIST_REPO", "/workspace/ai-economist-upstream"))
OBJECTIVE_KEY = "social_welfare/coin_eq_times_productivity"
PRODUCTIVITY_KEY = "social/productivity"
EQUALITY_KEY = "social/equality"

_FOUNDATION = None


def get_foundation(repo_path: str):
    """Import the upstream framework with runtime-only NumPy alias shims."""
    global _FOUNDATION
    if _FOUNDATION is not None:
        return _FOUNDATION
    repo = str(Path(repo_path).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    # AI Economist 1.7.1 uses aliases removed by newer NumPy releases.
    # These aliases restore the old names with equivalent builtin types and do
    # not alter any model source files or model equations.
    for name, value in (("int", int), ("bool", bool), ("float", float), ("object", object), ("str", str)):
        if name not in np.__dict__:
            setattr(np, name, value)
    from ai_economist import foundation
    _FOUNDATION = foundation
    return _FOUNDATION


def sample_random_legal_actions(env, observations):
    """Match the upstream tutorial's uniform random legal-action baseline."""
    actions = {}
    for agent_id, agent_obs in observations.items():
        agent = env.get_agent(agent_id)
        mask = np.asarray(agent_obs["action_mask"], dtype=float)
        if agent.multi_action_mode:
            masks = np.split(mask, agent.action_spaces.cumsum()[:-1])
            chosen = []
            for submask in masks:
                mass = float(submask.sum())
                probabilities = submask / mass if mass > 0 else np.ones(len(submask)) / len(submask)
                chosen.append(int(np.random.choice(len(submask), p=probabilities)))
            actions[agent_id] = chosen
        else:
            mass = float(mask.sum())
            probabilities = mask / mass if mass > 0 else np.ones(len(mask)) / len(mask)
            actions[agent_id] = int(np.random.choice(len(mask), p=probabilities))
    return actions


def scalar_metric(metrics: dict[str, Any], key: str) -> float:
    value = metrics.get(key, float("nan"))
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def simulate_episode(task: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one fresh synthetic episode for one policy and seed."""
    foundation = get_foundation(task["repo_path"])
    seed = int(task["seed"])
    cap = float(task["top_rate"])
    steps_per_year = int(task["steps_per_year"])
    years = int(task["years"])
    episode_length = years * steps_per_year

    np.random.seed(seed)
    random.seed(seed)

    # The seven rates correspond to the upstream model's seven US-federal-style
    # bracket cutoffs. Those cutoffs are an internal scaled structure, not a
    # real-world jurisdictional calibration. Rates form a monotone grid from 0
    # to the candidate top marginal rate.
    rates = np.linspace(0.0, cap, 7).tolist()
    config = {
        "scenario_name": "layout_from_file/simple_wood_and_stone",
        "components": [
            ("Build", {"skill_dist": "pareto", "payment_max_skill_multiplier": 3}),
            ("ContinuousDoubleAuction", {"max_num_orders": 5}),
            ("Gather", {}),
            (
                "PeriodicBracketTax",
                {
                    "tax_model": "fixed-bracket-rates",
                    "fixed_bracket_rates": rates,
                    "period": steps_per_year,
                    "bracket_spacing": "us-federal",
                },
            ),
        ],
        "env_layout_file": "quadrant_25x25_20each_30clump.txt",
        "starting_agent_coin": 10,
        "fixed_four_skill_and_loc": True,
        "n_agents": 4,
        "world_size": [25, 25],
        "episode_length": episode_length,
        "multi_action_mode_agents": False,
        "multi_action_mode_planner": True,
        "flatten_observations": False,
        "flatten_masks": True,
        "seed": seed,
    }

    env = foundation.make_env_instance(**config)
    observations = env.reset()
    annual_rows: list[dict[str, Any]] = []

    for step in range(episode_length):
        actions = sample_random_legal_actions(env, observations)
        observations, _rewards, done, _info = env.step(actions)
        if (step + 1) % steps_per_year == 0:
            year = (step + 1) // steps_per_year
            metrics = env.metrics
            annual_rows.append(
                {
                    "phase": task["phase"],
                    "seed": seed,
                    "top_rate": cap,
                    "assumed_year": year,
                    "model_timestep": step + 1,
                    "social_welfare_coin_eq_times_productivity": scalar_metric(metrics, OBJECTIVE_KEY),
                    "social_productivity_total_coin_endowment": scalar_metric(metrics, PRODUCTIVITY_KEY),
                    "social_equality_one_minus_gini": scalar_metric(metrics, EQUALITY_KEY),
                    "average_effective_tax_rate": scalar_metric(metrics, "PeriodicTax/avg_effective_tax_rate"),
                    "cumulative_taxes_coin_units": scalar_metric(metrics, "PeriodicTax/total_collected_taxes"),
                }
            )
    if not done.get("__all__", False):
        raise RuntimeError(f"Episode did not terminate after {episode_length} model timesteps")

    final_metrics = env.previous_episode_metrics or env.metrics
    scores = [r["social_welfare_coin_eq_times_productivity"] for r in annual_rows]
    if len(scores) != years or not np.all(np.isfinite(scores)):
        raise RuntimeError(f"Missing/non-finite annual objective values for seed={seed}, cap={cap}")
    episode_row = {
        "phase": task["phase"],
        "seed": seed,
        "top_rate": cap,
        "n_assumed_years": years,
        "model_timesteps_per_assumed_year": steps_per_year,
        "mean_25_period_social_welfare": float(np.mean(scores)),
        "terminal_social_welfare": scalar_metric(final_metrics, OBJECTIVE_KEY),
        "terminal_productivity_total_coin_endowment": scalar_metric(final_metrics, PRODUCTIVITY_KEY),
        "terminal_equality_one_minus_gini": scalar_metric(final_metrics, EQUALITY_KEY),
        "terminal_average_effective_tax_rate": scalar_metric(final_metrics, "PeriodicTax/avg_effective_tax_rate"),
        "terminal_cumulative_taxes_coin_units": scalar_metric(final_metrics, "PeriodicTax/total_collected_taxes"),
    }
    return episode_row, annual_rows


def mean_t_interval(values: list[float] | np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(values.mean())
    if len(values) < 2:
        return mean, float("nan"), float("nan")
    from scipy.stats import t
    half = float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values)))
    return mean, mean - half, mean + half


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    columns = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(episode_rows: list[dict[str, Any]], phase: str) -> list[dict[str, Any]]:
    caps = sorted({float(r["top_rate"]) for r in episode_rows if r["phase"] == phase})
    output = []
    for cap in caps:
        records = [r for r in episode_rows if r["phase"] == phase and float(r["top_rate"]) == cap]
        row: dict[str, Any] = {"phase": phase, "top_rate": cap, "n_episodes": len(records)}
        metrics = [
            ("mean_25_period_social_welfare", "mean_25_period_social_welfare"),
            ("terminal_social_welfare", "terminal_social_welfare"),
            ("terminal_productivity_total_coin_endowment", "terminal_productivity_total_coin_endowment"),
            ("terminal_equality_one_minus_gini", "terminal_equality_one_minus_gini"),
            ("terminal_average_effective_tax_rate", "terminal_average_effective_tax_rate"),
            ("terminal_cumulative_taxes_coin_units", "terminal_cumulative_taxes_coin_units"),
        ]
        for key, source in metrics:
            mean, low, high = mean_t_interval([r[source] for r in records])
            row[f"{key}_mean"] = mean
            row[f"{key}_ci95_low"] = low
            row[f"{key}_ci95_high"] = high
        row["mean_25_period_social_welfare_median"] = float(np.median([r["mean_25_period_social_welfare"] for r in records]))
        row["mean_25_period_social_welfare_p05"] = float(np.quantile([r["mean_25_period_social_welfare"] for r in records], 0.05))
        row["mean_25_period_social_welfare_p95"] = float(np.quantile([r["mean_25_period_social_welfare"] for r in records], 0.95))
        output.append(row)
    return output


def paired_comparison(episode_rows: list[dict[str, Any]], selected_cap: float) -> dict[str, Any]:
    validation = [r for r in episode_rows if r["phase"] == "holdout"]
    baseline = {int(r["seed"]): float(r["mean_25_period_social_welfare"]) for r in validation if float(r["top_rate"]) == 0.0}
    selected = {int(r["seed"]): float(r["mean_25_period_social_welfare"]) for r in validation if float(r["top_rate"]) == selected_cap}
    seeds = sorted(set(baseline) & set(selected))
    diffs = np.array([selected[s] - baseline[s] for s in seeds], dtype=float)
    mean, low, high = mean_t_interval(diffs)
    base_mean = float(np.mean([baseline[s] for s in seeds])) if seeds else float("nan")
    return {
        "comparison": "selected_grid_policy_minus_zero_tax",
        "selected_top_rate": selected_cap,
        "n_paired_holdout_seeds": len(seeds),
        "mean_paired_difference_25_period_social_welfare": mean,
        "paired_difference_ci95_low": low,
        "paired_difference_ci95_high": high,
        "relative_difference_vs_zero_tax_percent": 100.0 * mean / base_mean if base_mean else float("nan"),
        "holdout_seed_min": min(seeds) if seeds else "",
        "holdout_seed_max": max(seeds) if seeds else "",
    }


def create_chart(out_dir: Path, search_rows: list[dict[str, Any]], annual_rows: list[dict[str, Any]], selected_cap: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    candidates = sorted({float(r["top_rate"]) for r in search_rows})
    search = {float(r["top_rate"]): r for r in search_rows}
    x = np.array(candidates) * 100
    means = [search[c]["mean_25_period_social_welfare_mean"] for c in candidates]
    lows = [search[c]["mean_25_period_social_welfare_ci95_low"] for c in candidates]
    highs = [search[c]["mean_25_period_social_welfare_ci95_high"] for c in candidates]
    axes[0].errorbar(x, means, yerr=[np.array(means) - np.array(lows), np.array(highs) - np.array(means)], fmt="o-", capsize=4, color="#315a7d")
    axes[0].axvline(selected_cap * 100, linestyle="--", color="#be6a4b", linewidth=1)
    axes[0].set_xlabel("Candidate top marginal tax rate (%)")
    axes[0].set_ylabel("Mean model welfare over 25 assumed periods")
    axes[0].set_title("Grid search (search-seed sample)")
    axes[0].grid(alpha=0.2)

    holdout = [r for r in annual_rows if r["phase"] == "holdout" and float(r["top_rate"]) in {0.0, selected_cap}]
    for cap in sorted({float(r["top_rate"]) for r in holdout}):
        selected = [r for r in holdout if float(r["top_rate"]) == cap]
        years = sorted({int(r["assumed_year"]) for r in selected})
        yearly_means, yearly_lows, yearly_highs = [], [], []
        for year in years:
            vals = [float(r["social_welfare_coin_eq_times_productivity"]) for r in selected if int(r["assumed_year"]) == year]
            m, lo, hi = mean_t_interval(vals)
            yearly_means.append(m); yearly_lows.append(lo); yearly_highs.append(hi)
        label = "Zero tax" if cap == 0 else f"Selected grid policy (top {cap:.0%})"
        color = "#657b3e" if cap == 0 else "#be6a4b"
        axes[1].plot(years, yearly_means, label=label, color=color)
        axes[1].fill_between(years, yearly_lows, yearly_highs, color=color, alpha=0.18)
    axes[1].set_xlabel("Assumed year (40 model timesteps each)")
    axes[1].set_ylabel("Model welfare score (not currency)")
    axes[1].set_title("Held-out trajectories (mean, 95% t intervals)")
    axes[1].grid(alpha=0.2)
    axes[1].legend(frameon=False)
    fig.suptitle("AI Economist synthetic policy experiment — not a real-world forecast", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "monte_carlo_results.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(out_dir: Path, args: argparse.Namespace, selected_cap: float, search_rows: list[dict[str, Any]], holdout_rows: list[dict[str, Any]], comparison: dict[str, Any], actual_episodes: int) -> None:
    selected_search = next(r for r in search_rows if float(r["top_rate"]) == selected_cap)
    selected_holdout = next(r for r in holdout_rows if float(r["top_rate"]) == selected_cap)
    baseline_holdout = next(r for r in holdout_rows if float(r["top_rate"]) == 0.0)
    text = f"""# Synthetic AI Economist Monte Carlo: 25 Assumed Years

## Main result

The best of the **{len(search_rows)} prespecified fixed tax schedules** on the search-seed sample had a top marginal rate of **{selected_cap:.0%}**. On the independent held-out seed sample, the selected schedule's mean 25-period welfare score was **{selected_holdout['mean_25_period_social_welfare_mean']:.3f}** (95% Monte Carlo t interval {selected_holdout['mean_25_period_social_welfare_ci95_low']:.3f} to {selected_holdout['mean_25_period_social_welfare_ci95_high']:.3f}), compared with **{baseline_holdout['mean_25_period_social_welfare_mean']:.3f}** for the zero-tax schedule. The paired held-out difference was **{comparison['mean_paired_difference_25_period_social_welfare']:.3f}** (95% CI {comparison['paired_difference_ci95_low']:.3f} to {comparison['paired_difference_ci95_high']:.3f}; {comparison['n_paired_holdout_seeds']} paired seeds).

These values are outputs of a **synthetic computer model**, not economic forecasts or evidence about any real population, country, project, or policy. A confidence interval here reflects only Monte Carlo sampling variability inside this model; it does not cover structural uncertainty or model misspecification.

## What was simulated

The run used Salesforce's [AI Economist Foundation](https://github.com/salesforce/ai-economist), an open-source toy economy with four worker agents, a resource map, building/trading mechanics, and periodic income taxation. We used its reported `social_welfare/coin_eq_times_productivity` metric. In the model, productivity is total agent coin endowment, equality is one minus the normalized Gini index of coin endowments, and the welfare metric is their product after the model's per-agent normalization. This is **not GDP, income, wellbeing, or a validated social-welfare measure for people**.

A grid search compared monotone seven-bracket schedules with top rates from 0% to {args.max_top_rate:.0%}, in equal increments. The schedule was chosen by mean welfare across {args.years} equally weighted assumed periods in the search sample ({args.search_reps} independent seeds per candidate). The selected schedule was then compared with zero tax on separate held-out seeds ({args.holdout_reps} per policy). The tax schedule is fixed rather than learned by reinforcement learning. Worker and planner actions were sampled uniformly from the model's legal action masks, as in the upstream tutorial's random-action baseline; these are not trained or empirically calibrated human-behavior policies.

## How “25 years” was operationalized

The upstream model defines episode length in **simulation timesteps**, not calendar years. For this illustrative wrapper only, **40 game timesteps were labelled as one assumed year**, yielding {args.years * args.steps_per_year} native timesteps. The tax schedule is applied once per assumed year. There is no evidence that 40 game actions equal one real year, and the model does not implement a calibrated 25-year macroeconomic process. Treat the output as a 25-period sensitivity experiment with an arbitrary time label—not as a validated 25-year projection.

## Limits and research status

The upstream [simulation card](https://github.com/salesforce/ai-economist/blob/master/Simulation_Card_Foundation_Economic_Simulation_Framework.pdf) says Foundation was designed for tax-policy research and productivity/equality experiments, is not based on observational data for a particular society, omits real human behavioral and social interactions, and should not be used to reconfigure real-world tax policy. The present wrapper adds further limits: very small agent population, random legal actions, simplified fixed tax schedules, no real-world currency or demographic calibration, and no validated uncertainty distributions. Grid search is limited to the listed candidate policies and its winner is not a global optimum.

**No human data or human-participant experiments were used.** All randomness is computer-generated. This is not a validated safety, medical, financial, or child-safeguarding system, and it does not estimate Cooperative AI Commons outcomes.

## Reproducibility and files

- Upstream repository commit: `a84d5f3fdcabb207d9fde7754d34906903b3e184` (local clone left clean; no upstream edits or publication).
- Episodes: {actual_episodes}; search seeds: {args.search_reps} per candidate; held-out seeds: {args.holdout_reps} per evaluated policy.
- Base seed: {args.base_seed}; workers: {args.workers}; selected schedule's search mean: {selected_search['mean_25_period_social_welfare_mean']:.3f}.
- The script calls the upstream repository directly. NumPy compatibility aliases are supplied at runtime only; upstream code files are unchanged.

See `monte_carlo_results.png`, `policy_search_summary.csv`, `holdout_summary.csv`, `paired_holdout_comparison.csv`, `episode_results.csv`, and `yearly_results.csv` for plots and data. The license is BSD-3-Clause; the upstream source and its license remain in the separate local clone.
"""
    (out_dir / "report.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=UPSTREAM_REPO, help="Path to unmodified Salesforce AI Economist clone")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent, help="Directory for CSV, chart, and report outputs")
    parser.add_argument("--years", type=int, default=25)
    parser.add_argument("--steps-per-year", type=int, default=40, help="Illustrative conversion only; not a calibrated year")
    parser.add_argument("--search-reps", type=int, default=40)
    parser.add_argument("--holdout-reps", type=int, default=60)
    parser.add_argument("--grid-points", type=int, default=7)
    parser.add_argument("--max-top-rate", type=float, default=0.60)
    parser.add_argument("--base-seed", type=int, default=20261031)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    repo = args.repo.resolve()
    if not (repo / "ai_economist" / "foundation" / "__init__.py").exists():
        raise SystemExit(f"AI Economist source not found under {repo}; clone https://github.com/salesforce/ai-economist")
    if args.years < 1 or args.steps_per_year < 1 or args.search_reps < 2 or args.holdout_reps < 2:
        raise SystemExit("years/steps must be positive; search/holdout replications must each be at least 2")
    if not (0.0 <= args.max_top_rate <= 1.0) or args.grid_points < 2 or args.workers < 1:
        raise SystemExit("max top rate must be in [0,1], grid points >=2, workers >=1")
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    caps = np.linspace(0.0, args.max_top_rate, args.grid_points).tolist()
    tasks: list[dict[str, Any]] = []
    for cap in caps:
        for i in range(args.search_reps):
            tasks.append({"phase": "search", "top_rate": float(cap), "seed": int(args.base_seed + i), "years": args.years, "steps_per_year": args.steps_per_year, "repo_path": str(repo)})
    search_tasks = len(tasks)
    holdout_seeds = [int(args.base_seed + 100000 + i) for i in range(args.holdout_reps)]
    # Add held-out evaluations after the search identifies a candidate.
    episode_rows: list[dict[str, Any]] = []
    annual_rows: list[dict[str, Any]] = []
    start = time.time()
    print(f"Search phase: {len(caps)} policies x {args.search_reps} seeds = {search_tasks} episodes", flush=True)

    def run_tasks(task_list: list[dict[str, Any]], offset: int, total: int) -> None:
        completed = 0
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            futures = [pool.submit(simulate_episode, task) for task in task_list]
            for future in as_completed(futures):
                ep, yrs = future.result()
                episode_rows.append(ep)
                annual_rows.extend(yrs)
                completed += 1
                if completed % 10 == 0 or completed == len(task_list):
                    elapsed = time.time() - start
                    overall_done = offset + completed
                    rate = overall_done / elapsed if elapsed else 0.0
                    eta = (total - overall_done) / rate if rate else float("inf")
                    print(f"progress {overall_done}/{total} episodes; elapsed {elapsed/60:.1f} min; ETA {eta/60:.1f} min", flush=True)

    preliminary_total = search_tasks + args.holdout_reps * 2
    run_tasks(tasks, 0, preliminary_total)
    search_summary = aggregate_rows(episode_rows, "search")
    selected_cap = max(search_summary, key=lambda row: (row["mean_25_period_social_welfare_mean"], -float(row["top_rate"])))
    best_cap = float(selected_cap["top_rate"])
    validation_caps = [0.0] if best_cap == 0.0 else [0.0, best_cap]
    validation_tasks = []
    for cap in validation_caps:
        for seed in holdout_seeds:
            validation_tasks.append({"phase": "holdout", "top_rate": float(cap), "seed": seed, "years": args.years, "steps_per_year": args.steps_per_year, "repo_path": str(repo)})
    final_total = search_tasks + len(validation_tasks)
    # The search progress denominator was conservative when the winner is zero tax;
    # correct completion accounting in this second phase.
    print(f"Held-out phase: selected top rate {best_cap:.0%} vs zero tax; {len(validation_tasks)} episodes", flush=True)
    run_tasks(validation_tasks, search_tasks, final_total)

    episode_rows.sort(key=lambda r: (r["phase"], float(r["top_rate"]), int(r["seed"])))
    annual_rows.sort(key=lambda r: (r["phase"], float(r["top_rate"]), int(r["seed"]), int(r["assumed_year"])))
    search_summary = aggregate_rows(episode_rows, "search")
    holdout_summary = aggregate_rows(episode_rows, "holdout")
    comparison = paired_comparison(episode_rows, best_cap)
    write_csv(out_dir / "episode_results.csv", episode_rows)
    write_csv(out_dir / "yearly_results.csv", annual_rows)
    write_csv(out_dir / "policy_search_summary.csv", search_summary)
    write_csv(out_dir / "holdout_summary.csv", holdout_summary)
    write_csv(out_dir / "paired_holdout_comparison.csv", [comparison])
    create_chart(out_dir, search_summary, annual_rows, best_cap)
    write_report(out_dir, args, best_cap, search_summary, holdout_summary, comparison, len(episode_rows))

    print(f"selected top rate: {best_cap:.0%}", flush=True)
    print(f"held-out paired mean difference: {comparison['mean_paired_difference_25_period_social_welfare']:.6f}; 95% CI [{comparison['paired_difference_ci95_low']:.6f}, {comparison['paired_difference_ci95_high']:.6f}]", flush=True)
    print(f"outputs: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
