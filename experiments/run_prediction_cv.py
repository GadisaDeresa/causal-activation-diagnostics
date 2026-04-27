"""
experiments/run_prediction_cv.py
=================================
Leave-one-run-out cross-validation for the meta-learner.

Trains on N-1 seeds and tests on the held-out seed.
Reports mean and standard deviation of metrics across folds.
This is the main generalization evaluation for the project.
"""

import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from prediction.feature_builder import build_features_multi
from utils.config import load_config


def main(cfg=None):
    if cfg is None:
        cfg = load_config("configs/default.yaml")

    print("=" * 60)
    print("  Leave-One-Run-Out Cross-Validation")
    print("=" * 60)

    pattern = f"./results/logs/cifar10_{cfg.model.name}_seed*_dynamics.json"
    paths = sorted(glob.glob(pattern))
    if len(paths) < 2:
        print(f"Need at least 2 runs, found {len(paths)}")
        return

    print(f"\nFound {len(paths)} runs:")
    for path in paths:
        print(f"  {path}")

    X, y, run_ids, feature_names, overfit_epochs = build_features_multi(
        paths,
        layer_names=cfg.model.layer_names,
        patience=cfg.prediction.patience,
        lookahead_K=cfg.prediction.lookahead,
    )

    fold_metrics = []
    fold_lookaheads = []
    importances_acc = np.zeros(X.shape[1], dtype=float)

    print(f"\n{'Fold':<6} {'Acc':>8} {'F1':>8} {'AUC':>8} "
          f"{'Pred':>6} {'True':>6} {'Lookahead':>10}")
    print("-" * 60)

    for hold_out_run in np.unique(run_ids):
        train_mask = run_ids != hold_out_run
        test_mask = run_ids == hold_out_run

        X_train = X[train_mask]
        y_train = y[train_mask]
        X_test = X[test_mask]
        y_test = y[test_mask]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        model = GradientBoostingClassifier(
            n_estimators=cfg.prediction.n_estimators,
            max_depth=cfg.prediction.max_depth,
            learning_rate=cfg.prediction.learning_rate,
            random_state=cfg.seed,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        if len(np.unique(y_train)) > 1:
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_proba = np.zeros(len(y_test), dtype=float)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        if len(np.unique(y_test)) > 1:
            auc = roc_auc_score(y_test, y_proba)
        else:
            auc = float("nan")

        pred_epoch = -1
        for idx, prob in enumerate(y_proba):
            if prob >= 0.5:
                pred_epoch = idx + 1
                break

        true_epoch = overfit_epochs[int(hold_out_run)]
        lookahead = true_epoch - pred_epoch if pred_epoch > 0 else 0

        fold_metrics.append({
            "fold": int(hold_out_run),
            "accuracy": float(acc),
            "f1": float(f1),
            "auc": float(auc),
            "pred_epoch": int(pred_epoch),
            "true_epoch": int(true_epoch),
            "lookahead": int(lookahead),
        })
        fold_lookaheads.append(lookahead)
        importances_acc += model.feature_importances_

        print(f"{int(hold_out_run):<6} {acc:>8.4f} {f1:>8.4f} "
              f"{auc:>8.4f} {pred_epoch:>6d} {true_epoch:>6d} "
              f"{lookahead:>10d}")

    accs = [metric["accuracy"] for metric in fold_metrics]
    f1s = [metric["f1"] for metric in fold_metrics]
    aucs = [metric["auc"] for metric in fold_metrics if not np.isnan(metric["auc"])]

    print(f"\n{'=' * 60}")
    print("  Cross-Run Aggregate")
    print(f"{'=' * 60}")
    print(f"  Accuracy: {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
    print(f"  F1:       {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}")
    if aucs:
        print(f"  AUC:      {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}")
    print(f"  Lookahead: {np.mean(fold_lookaheads):.1f} +/- "
          f"{np.std(fold_lookaheads):.1f} epochs")

    importances_acc /= len(fold_metrics)
    top_idx = np.argsort(importances_acc)[::-1][:10]
    print("\n  Top 10 features (averaged across folds):")
    for rank, idx in enumerate(top_idx, 1):
        print(f"  {rank:2d}. {feature_names[idx]:<40} {importances_acc[idx]:.4f}")

    out = {
        "fold_metrics": fold_metrics,
        "mean_accuracy": float(np.mean(accs)),
        "std_accuracy": float(np.std(accs)),
        "mean_f1": float(np.mean(f1s)),
        "std_f1": float(np.std(f1s)),
        "mean_auc": float(np.mean(aucs)) if aucs else None,
        "std_auc": float(np.std(aucs)) if aucs else None,
        "mean_lookahead": float(np.mean(fold_lookaheads)),
        "std_lookahead": float(np.std(fold_lookaheads)),
        "top_features": [
            {"feature": feature_names[idx], "importance": float(importances_acc[idx])}
            for idx in top_idx
        ],
    }

    os.makedirs("./results", exist_ok=True)
    with open("./results/prediction_cv_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nResults saved to ./results/prediction_cv_results.json")


if __name__ == "__main__":
    main()
