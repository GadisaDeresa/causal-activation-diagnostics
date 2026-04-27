"""
prediction/feature_builder.py
==============================
Converts raw dynamics history into a feature matrix for meta-learning.

Each row of the matrix corresponds to one epoch.
Each column is a per-layer activation or gradient statistic.

For each epoch t we extract a feature vector x_t containing:
    - per-layer activation stats (mean, std, dead_frac, sparsity, ...)
    - per-layer gradient stats (l2_norm, snr, vanishing_frac, ...)
    - per-layer representation shifts (cka, cosine_shift)
    - global training-side stats (train_loss, train_acc, total_grad_norm)

The target y_t is a binary label:
    1 if epoch t is at or past the overfitting onset
    0 otherwise
"""

import json
import numpy as np
from typing import Tuple, List


def flatten_record(record: dict, layer_names: List[str]) -> dict:
    """Turn one epoch record into a flat dict of feature_name -> value."""
    flat = {
        "epoch": record["epoch"],
        "train_loss": record["train_loss"],
        "train_acc": record["train_acc"],
        "total_grad_norm": record["total_grad_norm"],
    }

    # Activation stats
    a_stats = record.get("activation_stats", {})
    for layer in layer_names:
        if layer in a_stats:
            for stat, val in a_stats[layer].items():
                flat[f"act_{layer}_{stat}"] = val

    # Gradient stats
    g_stats = record.get("gradient_stats", {})
    for layer in layer_names:
        if layer in g_stats:
            for stat, val in g_stats[layer].items():
                flat[f"grad_{layer}_{stat}"] = val

    # Representation shifts
    shifts = record.get("representation_shifts", {})
    for layer in layer_names:
        if layer in shifts:
            for stat, val in shifts[layer].items():
                flat[f"shift_{layer}_{stat}"] = val
        else:
            flat[f"shift_{layer}_cka"]          = 1.0
            flat[f"shift_{layer}_cosine_shift"] = 0.0

    return flat


def find_overfit_epoch(history: List[dict], patience: int = 5) -> int:
    """
    Define overfit ONSET as the first epoch where val_loss starts a
    sustained increase.

    A sustained increase is detected when val_loss is higher than the
    running minimum for `patience` consecutive epochs. The onset is
    the first epoch where this happens, NOT the best epoch.

    Returns the epoch number, or the last epoch if no degradation found.
    """
    if len(history) < patience + 2:
        return history[-1]["epoch"]

    val_losses = [r["val_loss"] for r in history]
    epochs     = [r["epoch"]    for r in history]

    running_min = val_losses[0]
    for i in range(1, len(val_losses)):
        running_min = min(running_min, val_losses[i])
        # Check if the next `patience` epochs all exceed the running min
        if i + patience >= len(val_losses):
            break
        window = val_losses[i + 1: i + 1 + patience]
        if all(v > running_min for v in window):
            return epochs[i + 1]   # first epoch in the degrading window

    return epochs[-1]


def build_features(dynamics_path: str,
                   layer_names: List[str] = None,
                   patience: int = 5,
                   lookahead_K: int = 5) -> Tuple[np.ndarray, np.ndarray,
                                                  List[str], int]:
    """
    Build feature matrix X and binary overfitting labels y.

    Returns
    -------
    X            : (n_epochs, n_features) float matrix
    y            : (n_epochs,) binary labels - 1 if overfitting started by epoch t
    feature_names: list of column names
    overfit_epoch: the ground truth overfitting onset epoch
    """
    with open(dynamics_path) as f:
        history = json.load(f)

    if layer_names is None:
        layer_names = ["layer1", "layer2", "layer3", "layer4"]

    overfit_epoch = find_overfit_epoch(history, patience=patience)

    rows = [flatten_record(r, layer_names) for r in history]
    feature_names = [k for k in rows[0].keys() if k != "epoch"]

    X = np.array([[r.get(f, 0.0) for f in feature_names] for r in rows],
                 dtype=np.float32)
    # Shift labels K epochs earlier to predict overfitting K epochs in advance.
    y = np.array([1 if r["epoch"] > (overfit_epoch - lookahead_K) else 0
                  for r in rows], dtype=np.int64)

    print(f"[features] {X.shape[0]} epochs x {X.shape[1]} features")
    print(f"[features] Overfit onset at epoch {overfit_epoch}, "
          f"{y.sum()} positive labels")

    return X, y, feature_names, overfit_epoch

def build_features_multi(dynamics_paths: List[str],
                          layer_names: List[str] = None,
                          patience: int = 5,
                          lookahead_K: int = 5) -> Tuple[np.ndarray, np.ndarray,
                                                          np.ndarray,
                                                          List[str], List[int]]:
    """
    Build feature matrix from MULTIPLE training runs (one per seed).

    Returns
    -------
    X            : (total_epochs, n_features) feature matrix
    y            : (total_epochs,) overfitting labels
    run_ids      : (total_epochs,) which run each row belongs to
    feature_names: list of column names
    overfit_epochs: list of overfit-onset epochs, one per run
    """
    if layer_names is None:
        layer_names = ["layer1", "layer2", "layer3", "layer4"]

    all_X, all_y, all_run_ids = [], [], []
    overfit_epochs = []

    for run_id, path in enumerate(dynamics_paths):
        with open(path) as f:
            history = json.load(f)
        ovf = find_overfit_epoch(history, patience=patience)
        overfit_epochs.append(ovf)

        rows = [flatten_record(r, layer_names) for r in history]
        if run_id == 0:
            feature_names = [k for k in rows[0].keys() if k != "epoch"]

        X_run = np.array([[r.get(f, 0.0) for f in feature_names]
                           for r in rows], dtype=np.float32)
        # Lookahead K predicts K epochs in advance.
        y_run = np.array([1 if r["epoch"] > (ovf - lookahead_K) else 0
                          for r in rows], dtype=np.int64)

        all_X.append(X_run)
        all_y.append(y_run)
        all_run_ids.append(np.full(len(rows), run_id))

    X       = np.vstack(all_X)
    y       = np.concatenate(all_y)
    run_ids = np.concatenate(all_run_ids)

    print(f"[features] {len(dynamics_paths)} runs | "
          f"{X.shape[0]} total epochs x {X.shape[1]} features")
    print(f"[features] Overfit onsets per run: {overfit_epochs}")
    return X, y, run_ids, feature_names, overfit_epochs
