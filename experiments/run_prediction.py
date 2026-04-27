"""
experiments/run_prediction.py
==============================
EXPLORATORY SINGLE-RUN BASELINE — NOT THE HEADLINE RESULT.

This script trains and evaluates the meta-learner on a single
training trajectory using a chronological holdout split. It is
preserved for diagnostic purposes only.

The headline evaluation is `experiments/run_prediction_cv.py`,
which uses leave-one-run-out cross-validation across multiple
seeds. That script reports honest generalization metrics.

Single-run results are kept here for:
  - sanity checking that the feature pipeline runs end-to-end
  - debugging on a faster (single-trajectory) loop

DO NOT cite the metrics produced by this script as evidence
of the meta-learner's generalization ability.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np

from prediction.feature_builder import build_features
from prediction.meta_learner    import (train_overfit_classifier,
                                         predict_overfit_epoch,
                                         evaluate_proactive_vs_standard)
from utils.config import load_config


def main(dynamics_path=None):
    print("=" * 60)
    print("  Meta-Learning Predictor (SINGLE-RUN, EXPLORATORY)")
    print("=" * 60)
    print("  This is NOT the headline evaluation.")
    print("  See experiments/run_prediction_cv.py for the")
    print("  cross-run leave-one-run-out evaluation.")
    print("=" * 60)

    cfg = load_config("configs/default.yaml")

    # Default to the first available seed dynamics file
    if dynamics_path is None:
        import glob
        paths = sorted(glob.glob(
            "./results/logs/cifar10_resnet8_seed*_dynamics.json"))
        if not paths:
            raise FileNotFoundError(
                "No dynamics files found. Run experiments/run_cifar10.py first.")
        dynamics_path = paths[0]
        print(f"\nUsing first available run: {dynamics_path}")

    # Build features
    X, y, feature_names, overfit_epoch = build_features(
        dynamics_path,
        layer_names=cfg.model.layer_names,
        patience=cfg.prediction.patience,
        lookahead_K=cfg.prediction.lookahead,
    )

    # Train classifier
    print("\nTraining meta-learner on single trajectory...")
    model, scaler, metrics, importances, split_idx = \
        train_overfit_classifier(X, y, train_ratio=0.7)

    print("\nClassifier metrics on held-out epochs (chronological split):")
    print("  WARNING: these metrics are inflated by chronological")
    print("  pattern continuity. Use CV results for honest evaluation.")
    for k, v in metrics.items():
        print(f"  {k:>10} = {v:.4f}")

    # Top features
    top_idx = np.argsort(importances)[::-1][:10]
    print("\nTop 10 most predictive features (single run):")
    for i, idx in enumerate(top_idx, 1):
        print(f"  {i:2d}. {feature_names[idx]:<35} {importances[idx]:.4f}")

    # Proactive early stopping evaluation
    pred_epoch = predict_overfit_epoch(model, scaler, X, threshold=0.5)
    eval_dict  = evaluate_proactive_vs_standard(model, scaler, X,
                                                  overfit_epoch)

    print("\n" + "=" * 60)
    print("  Proactive vs Standard Early Stopping (single run)")
    print("=" * 60)
    print(f"  True overfit epoch (val_loss patience):  {overfit_epoch}")
    print(f"  Meta-learner predicted overfit epoch:    {pred_epoch}")
    print(f"  Lookahead (epochs predicted in advance): {eval_dict['lookahead']}")

    # Save results — explicitly marked as exploratory
    os.makedirs("./results", exist_ok=True)
    out = {
        "_warning":             "EXPLORATORY single-run result. "
                                "See prediction_cv_results.json for headline.",
        "dynamics_file":        dynamics_path,
        "metrics":              metrics,
        "overfit_epoch_true":   overfit_epoch,
        "overfit_epoch_pred":   pred_epoch,
        "lookahead":            eval_dict["lookahead"],
        "top_features":         [
            {"feature": feature_names[i],
             "importance": float(importances[i])}
            for i in top_idx
        ],
    }
    with open("./results/prediction_results_exploratory.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to ./results/prediction_results_exploratory.json")
    print("(File renamed to make exploratory status explicit)")


if __name__ == "__main__":
    main()
