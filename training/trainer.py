"""
training/trainer.py
====================
Training loop with full dynamics logging.

Each epoch:
1. Train on training set with hook-based stat collection
2. Evaluate on validation set
3. Compute representation shifts on a fixed probe batch
4. Log everything via DynamicsLogger
"""

import torch
import torch.nn as nn
from probes.activation_stats import compute_activation_stats, aggregate_activation_stats
from probes.gradient_norms   import compute_gradient_stats, aggregate_gradient_stats, compute_total_gradient_norm


def train_one_epoch(model, loader, optimizer, manager, device):
    """
    Train for one epoch, collecting per-batch activation and gradient stats.

    Returns
    -------
    dict with: train_loss, train_acc, total_grad_norm,
               activation_stats, gradient_stats
    """
    model.train()
    criterion = nn.CrossEntropyLoss()

    total_loss, correct, total = 0.0, 0, 0
    batch_act_stats   = []
    batch_grad_stats  = []
    total_grad_norms  = []

    from tqdm import tqdm
    for imgs, labels in tqdm(loader, desc="train", leave=False):
        imgs   = imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        manager.clear()

        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()

        # Collect stats BEFORE optimizer.step()
        acts  = manager.get_activations()
        grads = manager.get_gradients()
        batch_act_stats.append(compute_activation_stats(acts))
        batch_grad_stats.append(compute_gradient_stats(grads))
        total_grad_norms.append(compute_total_gradient_norm(model))

        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += len(labels)

    return {
        "train_loss":       total_loss / total,
        "train_acc":        correct / total,
        "total_grad_norm":  sum(total_grad_norms) / len(total_grad_norms),
        "activation_stats": aggregate_activation_stats(batch_act_stats),
        "gradient_stats":   aggregate_gradient_stats(batch_grad_stats),
    }


def evaluate(model, loader, device):
    """Standard evaluation pass on a DataLoader."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs   = imgs.to(device)
            labels = labels.to(device)
            logits = model(imgs)
            loss   = criterion(logits, labels)

            total_loss += loss.item() * len(labels)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += len(labels)

    return total_loss / total, correct / total


def get_probe_batch(loader, device, n_samples=256):
    """
    Get a fixed batch of samples to use as a probe for
    representation shift measurement. Uses test transforms only
    (no augmentation) for consistency across epochs.
    """
    imgs_list, labels_list = [], []
    total = 0
    for imgs, labels in loader:
        imgs_list.append(imgs)
        labels_list.append(labels)
        total += len(imgs)
        if total >= n_samples:
            break
    imgs   = torch.cat(imgs_list)[:n_samples].to(device)
    labels = torch.cat(labels_list)[:n_samples].to(device)
    return imgs, labels


def collect_probe_activations(model, manager, probe_batch):
    """Run probe batch through model and collect activations."""
    imgs, _ = probe_batch
    model.eval()
    manager.clear()
    with torch.no_grad():
        _ = model(imgs)
    return manager.get_activations()