"""
experiments/run_causal.py
==========================
Run Granger causality analysis across all available seed runs and save
the aggregated list of candidate signals.
"""

import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import scipy.stats as stats

from causal_analysis.granger import run_full_causal_analysis
from utils.config import load_config


def main(cfg=None, effect_signal="val_loss"):
    if cfg is None:
        cfg = load_config("configs/default.yaml")

    print("=" * 60)
    print("  Granger Causality Analysis (Multi-Run)")
    print("=" * 60)
    print()

    pattern = f"./results/logs/cifar10_{cfg.model.name}_seed*_dynamics.json"
    paths = sorted(glob.glob(pattern))
    if not paths:
        paths = [f"./results/logs/cifar10_{cfg.model.name}_dynamics.json"]
    print(f"Found {len(paths)} run(s)")

    all_results = {}
    for path in paths:
        print(f"\n--- {os.path.basename(path)} ---")
        results = run_full_causal_analysis(
            path,
            effect_signal=effect_signal,
            maxlag=cfg.causal.granger_maxlag,
        )
        for result in results:
            signal = result["signal"]
            if signal not in all_results:
                all_results[signal] = {"pvalues": [], "lags": []}
            all_results[signal]["pvalues"].append(result["min_pvalue"])
            all_results[signal]["lags"].append(result["best_lag"])

    n_tests = len(all_results)
    bonferroni_alpha = 0.05 / n_tests if n_tests > 0 else 0.05

    aggregated = []
    for signal, data in all_results.items():
        pvalues = data["pvalues"]
        try:
            _, combined_pvalue = stats.combine_pvalues(pvalues, method="fisher")
        except Exception:
            combined_pvalue = float(np.mean(pvalues))

        aggregated.append({
            "signal": str(signal),
            "combined_pvalue": float(combined_pvalue),
            "min_pvalue_any_run": float(np.min(pvalues)),
            "max_pvalue_any_run": float(np.max(pvalues)),
            "median_lag": int(np.median(data["lags"])),
            "n_runs_significant": int(sum(1 for p in pvalues if p < 0.05)),
            "is_causal_uncorrected": bool(combined_pvalue < 0.05),
            "is_causal_bonferroni": bool(combined_pvalue < bonferroni_alpha),
        })

    aggregated.sort(key=lambda result: result["combined_pvalue"])

    print(f"\nBonferroni-corrected alpha = 0.05 / {n_tests} = "
          f"{bonferroni_alpha:.5f}")
    print(f"\n{'Signal':<48} {'CombP':>10} {'Lag':>5} "
          f"{'BonfSig':>8} {'Runs':>6}")
    print("-" * 80)
    for result in aggregated[:20]:
        bonf = "Y" if result["is_causal_bonferroni"] else " "
        print(f"{result['signal']:<48} "
              f"{result['combined_pvalue']:>10.4g} "
              f"{result['median_lag']:>5d} "
              f"{bonf:>8} "
              f"{result['n_runs_significant']:>6d}")

    n_uncorr = sum(1 for result in aggregated if result["is_causal_uncorrected"])
    n_bonf = sum(1 for result in aggregated if result["is_causal_bonferroni"])
    print(f"\n{n_uncorr} of {n_tests} signals causal at uncorrected p < 0.05")
    print(f"{n_bonf} of {n_tests} signals causal at Bonferroni p < "
          f"{bonferroni_alpha:.5f}")

    os.makedirs("./results", exist_ok=True)
    with open("./results/causal_results.json", "w") as f:
        json.dump(aggregated, f, indent=2)
    print("\nResults saved to ./results/causal_results.json")


if __name__ == "__main__":
    main()
