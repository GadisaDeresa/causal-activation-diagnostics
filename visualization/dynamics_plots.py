"""
visualization/dynamics_plots.py
================================
Plot helpers for the dynamics analysis project.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SAVE_DIR = "./results/figures"
os.makedirs(SAVE_DIR, exist_ok=True)


def plot_training_curves(dynamics_path, overfit_epoch, pred_epoch,
                         save_name="training_curves.png"):
    """Plot train/validation loss and accuracy with stopping markers."""
    with open(dynamics_path) as f:
        history = json.load(f)

    epochs = [record["epoch"] for record in history]
    train_loss = [record["train_loss"] for record in history]
    val_loss = [record["val_loss"] for record in history]
    train_acc = [record["train_acc"] for record in history]
    val_acc = [record["val_acc"] for record in history]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training Dynamics with Stopping Points", fontsize=13)

    axes[0].plot(epochs, train_loss, "b-", label="Train Loss")
    axes[0].plot(epochs, val_loss, "r-", label="Val Loss")
    axes[0].axvline(
        overfit_epoch, color="orange", linestyle="--",
        label=f"Standard early stop (epoch {overfit_epoch})",
    )
    axes[0].axvline(
        pred_epoch, color="green", linestyle="--",
        label=f"Proactive early stop (epoch {pred_epoch})",
    )
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_acc, "b-", label="Train Acc")
    axes[1].plot(epochs, val_acc, "r-", label="Val Acc")
    axes[1].axvline(overfit_epoch, color="orange", linestyle="--")
    axes[1].axvline(pred_epoch, color="green", linestyle="--")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, save_name)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_layer_dynamics(dynamics_path, save_name="layer_dynamics.png"):
    """Plot activation std and gradient norms for the tracked layers."""
    with open(dynamics_path) as f:
        history = json.load(f)

    layers = ["layer1", "layer2", "layer3", "layer4"]
    epochs = [record["epoch"] for record in history]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Per-Layer Internal Dynamics", fontsize=13)

    for idx, layer in enumerate(layers):
        std_vals = [
            record["activation_stats"].get(layer, {}).get("std", 0.0)
            for record in history
        ]
        grad_vals = [
            record["gradient_stats"].get(layer, {}).get("grad_l2_norm", 0.0)
            for record in history
        ]
        axes[0].plot(epochs, std_vals, color=colors[idx], label=layer)
        axes[1].plot(epochs, grad_vals, color=colors[idx], label=layer)

    axes[0].set_title("Activation Std per Layer")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Std")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Gradient L2 Norm per Layer")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("L2 Norm")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, save_name)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_cka_evolution(dynamics_path, save_name="cka_evolution.png"):
    """Plot CKA values between consecutive epochs per tracked layer."""
    with open(dynamics_path) as f:
        history = json.load(f)

    layers = ["layer1", "layer2", "layer3", "layer4"]
    epochs = [record["epoch"] for record in history]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, layer in enumerate(layers):
        cka_vals = [
            record["representation_shifts"].get(layer, {}).get("cka", 1.0)
            for record in history
        ]
        ax.plot(epochs, cka_vals, color=colors[idx], label=layer)

    ax.set_title("CKA Between Consecutive Epochs (1 = no shift)", fontsize=13)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CKA")
    ax.set_ylim(0.7, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, save_name)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_feature_importance(prediction_results_path,
                            save_name="feature_importance.png"):
    """Plot the top feature importances from a prediction results file."""
    with open(prediction_results_path) as f:
        results = json.load(f)

    feats = results["top_features"][:10][::-1]
    names = [feat["feature"] for feat in feats]
    imps = [feat["importance"] for feat in feats]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(names, imps, color="#2563eb")
    ax.set_title("Top 10 Most Predictive Features", fontsize=13)
    ax.set_xlabel("Feature Importance")
    ax.grid(axis="x", alpha=0.3)
    for idx, value in enumerate(imps):
        ax.text(value + 0.005, idx, f"{value:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, save_name)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_proactive_comparison(dynamics_path, overfit_epoch, pred_epoch,
                              save_name="proactive_comparison.png"):
    """Plot a single trajectory with proactive vs standard stopping markers."""
    with open(dynamics_path) as f:
        history = json.load(f)

    epochs = [record["epoch"] for record in history]
    val_loss = [record["val_loss"] for record in history]
    saved = overfit_epoch - pred_epoch

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(epochs, val_loss, "r-", linewidth=2, label="Val Loss")
    ax.fill_between(
        [pred_epoch, overfit_epoch], 0, max(val_loss) * 1.1,
        color="green", alpha=0.15,
        label=f"Wasted epochs avoided ({saved} epochs)",
    )
    ax.axvline(
        pred_epoch, color="green", linestyle="--", linewidth=2,
        label=f"Proactive stop (epoch {pred_epoch})",
    )
    ax.axvline(
        overfit_epoch, color="orange", linestyle="--", linewidth=2,
        label=f"Standard stop (epoch {overfit_epoch})",
    )
    ax.set_title(f"Proactive Early Stopping: {saved} Epochs Saved", fontsize=14)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Loss")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, max(val_loss) * 1.1)

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, save_name)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_granger_heatmap(causal_results_path,
                         save_name="granger_heatmap.png", top_n=15):
    """Plot the top-N Granger signals ranked by combined p-value."""
    with open(causal_results_path) as f:
        results = json.load(f)

    top = results[:top_n]
    names = [
        result["signal"].replace("activation_stats.", "act.")
        .replace("gradient_stats.", "grad.")
        .replace("representation_shifts.", "shift.")
        for result in top
    ]
    pvals = [result["combined_pvalue"] for result in top]
    lags = [result["median_lag"] for result in top]
    bonf_sig = [bool(result.get("is_causal_bonferroni", False)) for result in top]

    n_tests = max(len(results), 1)
    bonf_alpha = 0.05 / n_tests

    fig, ax = plt.subplots(figsize=(11, 7))
    log_p = -np.log10([max(value, 1e-20) for value in pvals])
    colors = ["#1e3a8a" if flag else "#93c5fd" for flag in bonf_sig]
    bars = ax.barh(names[::-1], log_p[::-1], color=colors[::-1])

    ax.axvline(
        -np.log10(0.05), color="orange", linestyle="--",
        linewidth=1, label="p = 0.05 (uncorrected)",
    )
    ax.axvline(
        -np.log10(bonf_alpha), color="red", linestyle="--",
        linewidth=1, label=f"p = {bonf_alpha:.5f} (Bonferroni)",
    )
    ax.set_xlabel("-log10(combined p-value across runs)")
    ax.set_title(
        f"Granger Causality: Top {top_n} Signals -> val_loss "
        f"(Fisher combined p-value)",
        fontsize=12,
    )
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    for bar, lag in zip(bars, lags[::-1]):
        ax.text(
            bar.get_width() + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"lag={lag}",
            va="center",
            fontsize=9,
            color="#444",
        )

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, save_name)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
