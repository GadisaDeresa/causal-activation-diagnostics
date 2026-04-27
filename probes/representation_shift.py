"""
probes/representation_shift.py
================================
Measures how much each layer's representation changes between epochs.

Methods:
    CKA  (Centered Kernel Alignment) — measures similarity of
         representation matrices. CKA=1 means identical, CKA=0 means
         completely different.

    cosine_shift — mean cosine similarity between activation vectors
         from consecutive epochs. High shift = representations changing fast.

Both are computed on a fixed probe batch (same samples every time)
so changes reflect model learning, not data randomness.
"""

import torch
import numpy as np


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    Linear CKA between two representation matrices.

    Parameters
    ----------
    X : tensor (N, D1) — activations from epoch t
    Y : tensor (N, D2) — activations from epoch t+k

    Returns
    -------
    float in [0, 1] — 1 = identical representations
    """
    X = X.float().reshape(X.shape[0], -1)
    Y = Y.float().reshape(Y.shape[0], -1)

    # Center
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)

    # Gram matrices
    XXT = X @ X.T
    YYT = Y @ Y.T

    # HSIC estimates
    hsic_xy = (XXT * YYT).sum()
    hsic_xx = (XXT * XXT).sum()
    hsic_yy = (YYT * YYT).sum()

    denom = (hsic_xx ** 0.5) * (hsic_yy ** 0.5)
    if denom == 0:
        return 0.0
    return (hsic_xy / denom).item()


def cosine_shift(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    Mean cosine similarity between corresponding activation vectors.
    Measures how much representations shift between two epochs.

    shift = 1 - mean_cosine_similarity
    shift = 0 → no change
    shift = 1 → completely different
    """
    X = X.float().reshape(X.shape[0], -1)
    Y = Y.float().reshape(Y.shape[0], -1)

    X_norm = X / (X.norm(dim=1, keepdim=True) + 1e-8)
    Y_norm = Y / (Y.norm(dim=1, keepdim=True) + 1e-8)

    cos_sim = (X_norm * Y_norm).sum(dim=1).mean().item()
    return 1.0 - cos_sim


class RepresentationTracker:
    """
    Stores layer representations from a fixed probe batch
    and computes shift metrics between consecutive snapshots.

    Usage:
        tracker = RepresentationTracker(layer_names)
        # each epoch, after forward pass on probe batch:
        tracker.update(epoch, activations_dict)
        # every cka_every epochs:
        shifts = tracker.compute_shifts()
    """

    def __init__(self, layer_names: list):
        self.layer_names = layer_names
        self._history    = {}   # epoch -> {layer -> tensor}

    def update(self, epoch: int, activations: dict):
        """Store activations snapshot for this epoch."""
        self._history[epoch] = {
            name: act.cpu().clone()
            for name, act in activations.items()
            if name in self.layer_names
        }

    def compute_shifts(self, epoch: int) -> dict:
        """
        Compute CKA and cosine shift between epoch-1 and epoch.
        Returns dict of layer_name -> {cka, cosine_shift}
        """
        if epoch not in self._history:
            return {}
        prev_epoch = epoch - 1
        if prev_epoch not in self._history:
            return {}

        curr = self._history[epoch]
        prev = self._history[prev_epoch]
        result = {}

        for name in self.layer_names:
            if name not in curr or name not in prev:
                continue
            X = prev[name]
            Y = curr[name]
            result[name] = {
                "cka":          linear_cka(X, Y),
                "cosine_shift": cosine_shift(X, Y),
            }
        return result

    def get_history(self):
        return self._history