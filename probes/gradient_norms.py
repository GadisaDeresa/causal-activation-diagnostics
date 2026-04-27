"""
probes/gradient_norms.py
=========================
Computes per-layer gradient statistics from backward hook outputs.

Statistics computed per layer per epoch:
    grad_l2_norm    : L2 norm of gradients (normalized by size)
    grad_mean       : mean gradient value
    grad_std        : std of gradient values
    grad_max        : max absolute gradient value
    grad_snr        : gradient signal-to-noise ratio (mean/std)
    vanishing_frac  : fraction of near-zero gradients (|g| < 1e-6)
    exploding_frac  : fraction of large gradients (|g| > 10.0)
"""

import torch
import numpy as np


def compute_gradient_stats(gradients: dict) -> dict:
    """
    Compute statistics for each layer's gradient tensor.

    Parameters
    ----------
    gradients : dict of layer_name -> tensor

    Returns
    -------
    dict of layer_name -> dict of stat_name -> float
    """
    stats = {}
    for name, grad in gradients.items():
        if grad is None:
            continue
        flat = grad.float().reshape(-1)
        mean = flat.mean().item()
        std  = flat.std().item() + 1e-8

        stats[name] = {
            "grad_l2_norm":   flat.norm(2).item() / (flat.numel() ** 0.5),
            "grad_mean":      mean,
            "grad_std":       std,
            "grad_max":       flat.abs().max().item(),
            "grad_snr":       abs(mean) / std,
            "vanishing_frac": (flat.abs() < 1e-6).float().mean().item(),
            "exploding_frac": (flat.abs() > 10.0).float().mean().item(),
        }
    return stats


def aggregate_gradient_stats(batch_stats: list) -> dict:
    """
    Average gradient statistics across all batches in one epoch.

    Parameters
    ----------
    batch_stats : list of dicts, one per batch

    Returns
    -------
    dict of layer_name -> {stat_name -> float}
    """
    if not batch_stats:
        return {}

    layers   = batch_stats[0].keys()
    stat_keys= list(batch_stats[0][list(layers)[0]].keys())
    result   = {}

    for layer in layers:
        result[layer] = {}
        for stat in stat_keys:
            values = [b[layer][stat] for b in batch_stats
                      if layer in b and stat in b[layer]]
            result[layer][stat] = float(np.mean(values))

    return result


def compute_total_gradient_norm(model) -> float:
    """
    Compute the total L2 gradient norm across ALL model parameters.
    Used as a global training health metric.

    Call after loss.backward() and before optimizer.step().
    """
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.detach().norm(2).item() ** 2
    return total ** 0.5