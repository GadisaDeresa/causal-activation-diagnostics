"""
probes/activation_stats.py
===========================
Computes per-layer activation statistics from forward hook outputs.

Statistics computed per layer per epoch:
    mean        : mean activation value
    std         : standard deviation of activations
    dead_frac   : fraction of neurons with zero activation (ReLU dead)
    l2_norm     : L2 norm of activation tensor
    sparsity    : fraction of near-zero activations (|x| < 0.01)
    max_val     : maximum activation value
"""

import torch
import numpy as np


def compute_activation_stats(activations: dict) -> dict:
    """
    Compute statistics for each layer's activation tensor.

    Parameters
    ----------
    activations : dict of layer_name -> tensor (N, C, H, W) or (N, C)

    Returns
    -------
    dict of layer_name -> dict of stat_name -> float
    """
    stats = {}
    for name, act in activations.items():
        flat = act.float().reshape(-1)
        stats[name] = {
            "mean":      flat.mean().item(),
            "std":       flat.std().item(),
            "dead_frac": (flat == 0).float().mean().item(),
            "l2_norm":   flat.norm(2).item() / flat.numel(),
            "sparsity":  (flat.abs() < 0.01).float().mean().item(),
            "max_val":   flat.abs().max().item(),
        }
    return stats


def aggregate_activation_stats(batch_stats: list) -> dict:
    """
    Average activation statistics across all batches in an epoch.

    Parameters
    ----------
    batch_stats : list of dicts, one per batch
                  each dict: layer_name -> {stat_name -> float}

    Returns
    -------
    dict of layer_name -> {stat_name -> float}  (epoch-level means)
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