"""
visualization/run_plots.py
===========================
Generate all figures from the current multi-run evaluation artifacts.
"""

import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.config import load_config
from visualization.dynamics_plots import (
    SAVE_DIR,
    plot_training_curves,
    plot_layer_dynamics,
    plot_cka_evolution,
    plot_granger_heatmap,
)


def plot_cv_feature_importance(cv_results):
    feats = cv_results["top_features"][:10][::-1]
    names = [feat["feature"] for feat in feats]
    imps = [feat["importance"] for feat in feats]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(names, imps, color="#2563eb")
    ax.set_title(
        "Top 10 Predictive Features\n"
        "(averaged across leave-one-run-out CV folds)",
        fontsize=13,
    )
    ax.set_xlabel("Mean Feature Importance Across Folds")
    ax.grid(axis="x", alpha=0.3)
    for idx, value in enumerate(imps):
        ax.text(value + 0.005, idx, f"{value:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, "feature_importance.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_cv_proactive_comparison(dynamics_paths, cv_results):
    fig, axes = plt.subplots(
        1,
        len(dynamics_paths),
        figsize=(5 * len(dynamics_paths), 5),
        sharey=True,
    )
    if len(dynamics_paths) == 1:
        axes = [axes]

    for idx, (path, fold) in enumerate(zip(dynamics_paths, cv_results["fold_metrics"])):
        with open(path) as f:
            history = json.load(f)

        epochs = [record["epoch"] for record in history]
        val_loss = [record["val_loss"] for record in history]
        true_epoch = fold["true_epoch"]
        pred_epoch = fold["pred_epoch"]
        lookahead = fold["lookahead"]
        seed_label = os.path.basename(path).split("_seed")[1].split("_")[0]

        ax = axes[idx]
        ax.plot(epochs, val_loss, "r-", linewidth=1.5, label="Val Loss")
        if pred_epoch > 0:
            ax.axvline(
                pred_epoch,
                color="green",
                linestyle="--",
                linewidth=2,
                label=f"Proactive (epoch {pred_epoch})",
            )
        ax.axvline(
            true_epoch,
            color="orange",
            linestyle="--",
            linewidth=2,
            label=f"Standard (epoch {true_epoch})",
        )

        if pred_epoch > 0 and pred_epoch < true_epoch:
            ax.fill_between(
                [pred_epoch, true_epoch], 0, max(val_loss) * 1.1,
                color="green", alpha=0.15,
            )
        elif pred_epoch > true_epoch:
            ax.fill_between(
                [true_epoch, pred_epoch], 0, max(val_loss) * 1.1,
                color="red", alpha=0.15,
            )

        if lookahead > 0:
            verdict = "EARLY"
        elif lookahead < 0:
            verdict = "LATE"
        else:
            verdict = "ON TIME"

        ax.set_title(
            f"Seed {seed_label} - Lookahead: {lookahead:+d} epochs ({verdict})",
            fontsize=11,
        )
        ax.set_xlabel("Epoch")
        if idx == 0:
            ax.set_ylabel("Validation Loss")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_ylim(0, max(val_loss) * 1.1)

    fig.suptitle(
        f"Proactive vs Standard Early Stopping Across {len(dynamics_paths)} Folds\n"
        f"Mean lookahead: {cv_results['mean_lookahead']:.1f} +/- "
        f"{cv_results['std_lookahead']:.1f} epochs",
        fontsize=12,
    )
    plt.tight_layout()
    path = os.path.join(SAVE_DIR, "proactive_comparison.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_cv_lookahead_variance(cv_results):
    folds = cv_results["fold_metrics"]
    fold_ids = [f"Fold {fold['fold']}" for fold in folds]
    lookaheads = [fold["lookahead"] for fold in folds]
    f1s = [fold["f1"] for fold in folds]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Cross-Run Variance: Why Mean Lookahead is Misleading", fontsize=13)

    colors = ["#16a34a" if value > 0 else "#dc2626" for value in lookaheads]
    bars = axes[0].bar(fold_ids, lookaheads, color=colors)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].axhline(
        cv_results["mean_lookahead"],
        color="blue",
        linestyle="--",
        linewidth=1,
        label=f"Mean = {cv_results['mean_lookahead']:.1f}",
    )
    axes[0].set_title("Lookahead Per Fold (positive = predicted early)")
    axes[0].set_ylabel("Epochs Predicted in Advance")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)
    for bar, value in zip(bars, lookaheads):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value + (0.5 if value > 0 else -1.5),
            f"{value:+d}",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )

    axes[1].bar(fold_ids, f1s, color="#2563eb")
    axes[1].axhline(
        cv_results["mean_f1"],
        color="blue",
        linestyle="--",
        linewidth=1,
        label=f"Mean = {cv_results['mean_f1']:.3f}",
    )
    axes[1].set_title("F1 Score Per Fold")
    axes[1].set_ylabel("F1")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)
    for idx, value in enumerate(f1s):
        axes[1].text(idx, value + 0.02, f"{value:.3f}", ha="center", fontsize=10)

    plt.tight_layout()
    path = os.path.join(SAVE_DIR, "cv_lookahead.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def main(cfg=None):
    if cfg is None:
        cfg = load_config("configs/default.yaml")

    pattern = f"./results/logs/cifar10_{cfg.model.name}_seed*_dynamics.json"
    dynamics_paths = sorted(glob.glob(pattern))
    if not dynamics_paths:
        raise FileNotFoundError(
            "No multi-run dynamics files found. Run experiments/run_cifar10.py first."
        )

    representative = dynamics_paths[0]
    cv_results_path = "./results/prediction_cv_results.json"
    causal_results_path = "./results/causal_results.json"

    print(f"Representative run for trajectory plots: {representative}")
    print(f"Total runs available: {len(dynamics_paths)}")
    print("Time-series figures use the representative run above.")

    with open(cv_results_path) as f:
        cv_results = json.load(f)

    fold0 = cv_results["fold_metrics"][0]
    overfit_epoch = fold0["true_epoch"]
    pred_epoch = fold0["pred_epoch"]

    plot_training_curves(representative, overfit_epoch, pred_epoch,
                         save_name="training_curves.png")
    plot_layer_dynamics(representative, save_name="layer_dynamics.png")
    plot_cka_evolution(representative, save_name="cka_evolution.png")
    plot_cv_feature_importance(cv_results)
    plot_cv_proactive_comparison(dynamics_paths, cv_results)
    plot_granger_heatmap(causal_results_path, save_name="granger_heatmap.png")
    plot_cv_lookahead_variance(cv_results)

    print("\nAll figures regenerated from multi-run evaluation artifacts.")


if __name__ == "__main__":
    main()
