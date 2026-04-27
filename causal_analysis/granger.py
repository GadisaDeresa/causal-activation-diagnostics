"""
causal_analysis/granger.py
===========================
Granger causality tests on training dynamics time series.
"""

import json
import warnings
from typing import List

import numpy as np
from statsmodels.tsa.stattools import adfuller, grangercausalitytests

warnings.filterwarnings("ignore")


def make_stationary(series: np.ndarray) -> np.ndarray:
    """
    Granger causality requires stationary time series.
    If the ADF test rejects stationarity, take first differences.
    """
    if len(series) < 5:
        return series

    try:
        _, p_value, *_ = adfuller(series, autolag="AIC")
        if p_value < 0.05:
            return series
        return np.diff(series)
    except Exception:
        return np.diff(series) if len(series) > 1 else series


def granger_test(cause: np.ndarray, effect: np.ndarray,
                 maxlag: int = 5) -> dict:
    """
    Test whether `cause` Granger-causes `effect`.

    Returns the minimum p-value across lags 1..maxlag, the best lag,
    and the full per-lag p-value map.
    """
    cause = make_stationary(np.asarray(cause, dtype=float))
    effect = make_stationary(np.asarray(effect, dtype=float))

    n = min(len(cause), len(effect))
    cause = cause[-n:]
    effect = effect[-n:]
    data = np.column_stack([effect, cause])
    maxlag = min(maxlag, max(1, n // 4))

    try:
        results = grangercausalitytests(data, maxlag=maxlag, verbose=False)
        pvalues = {
            lag: results[lag][0]["ssr_ftest"][1]
            for lag in range(1, maxlag + 1)
        }
        best_lag = min(pvalues, key=pvalues.get)
        return {
            "min_pvalue": float(pvalues[best_lag]),
            "best_lag": int(best_lag),
            "all_pvalues": {int(k): float(v) for k, v in pvalues.items()},
        }
    except Exception as exc:
        return {
            "min_pvalue": 1.0,
            "best_lag": 0,
            "all_pvalues": {},
            "error": str(exc),
        }


def extract_signal(history: List[dict], signal_path: str) -> np.ndarray:
    """
    Extract a 1-D time series from the history.

    Examples:
    - val_loss
    - activation_stats.layer3.std
    - gradient_stats.layer2.grad_l2_norm
    - representation_shifts.layer4.cka
    """
    parts = signal_path.split(".")
    series = []
    for record in history:
        node = record
        for part in parts:
            node = node.get(part, None) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, (int, float)):
            series.append(float(node))
    return np.asarray(series, dtype=float)


def run_full_causal_analysis(dynamics_path: str,
                             effect_signal: str = "val_loss",
                             maxlag: int = 5) -> List[dict]:
    """
    Run Granger causality from every candidate internal signal to effect_signal.
    Results are sorted by p-value, lowest first.
    """
    with open(dynamics_path) as f:
        history = json.load(f)

    layers = ["layer1", "layer2", "layer3", "layer4"]
    candidate_signals = ["train_loss", "train_acc", "total_grad_norm"]

    for layer in layers:
        candidate_signals += [
            f"activation_stats.{layer}.std",
            f"activation_stats.{layer}.mean",
            f"activation_stats.{layer}.l2_norm",
            f"activation_stats.{layer}.dead_frac",
            f"gradient_stats.{layer}.grad_l2_norm",
            f"gradient_stats.{layer}.grad_snr",
            f"representation_shifts.{layer}.cka",
            f"representation_shifts.{layer}.cosine_shift",
        ]

    effect = extract_signal(history, effect_signal)
    if len(effect) < 10:
        print(f"[granger] Series too short ({len(effect)}). Aborting.")
        return []

    print(f"[granger] Testing {len(candidate_signals)} signals -> "
          f"{effect_signal} (maxlag={maxlag})")

    results = []
    for signal in candidate_signals:
        cause = extract_signal(history, signal)
        if len(cause) < 10 or np.std(cause) == 0:
            continue
        gc = granger_test(cause, effect, maxlag=maxlag)
        results.append({
            "signal": signal,
            "min_pvalue": gc["min_pvalue"],
            "best_lag": gc["best_lag"],
        })

    results.sort(key=lambda result: result["min_pvalue"])

    n_tests = len(results)
    bonferroni_alpha = 0.05 / n_tests if n_tests > 0 else 0.05
    for result in results:
        result["is_causal_uncorrected"] = result["min_pvalue"] < 0.05
        result["is_causal_bonferroni"] = result["min_pvalue"] < bonferroni_alpha
        result["bonferroni_alpha"] = bonferroni_alpha

    return results
