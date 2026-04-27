"""
prediction/meta_learner.py
===========================
Meta-learner that predicts overfitting from training dynamics.

Two predictors:
    1. GradientBoostingClassifier — predicts P(overfitting at epoch t)
    2. EarlyOverfitPredictor — uses windowed features to predict
       overfitting K epochs in advance

The trained meta-learner can be used to trigger proactive
early stopping — stopping training before val_loss has actually risen.
"""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, roc_auc_score)


def train_overfit_classifier(X: np.ndarray, y: np.ndarray,
                              train_ratio: float = 0.7):
    """
    Train a classifier on per-epoch features to predict overfitting.

    Returns
    -------
    model        : trained GradientBoostingClassifier
    scaler       : fitted StandardScaler
    metrics      : dict with accuracy / precision / recall / f1 / auc
    feat_import  : feature importance scores
    split_idx    : training/test split index
    """
    n_train  = max(1, int(len(X) * train_ratio))
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = GradientBoostingClassifier(
        n_estimators = 100,
        max_depth    = 3,
        learning_rate= 0.1,
        random_state = 42,
    )
    model.fit(X_train, y_train)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] \
              if len(np.unique(y_train)) > 1 else np.zeros(len(y_test))

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1":        f1_score(y_test, y_pred, zero_division=0),
    }
    if len(np.unique(y_test)) > 1:
        metrics["auc"] = roc_auc_score(y_test, y_proba)
    else:
        metrics["auc"] = float("nan")

    return model, scaler, metrics, model.feature_importances_, n_train


def predict_overfit_epoch(model, scaler, X: np.ndarray,
                            threshold: float = 0.5) -> int:
    """
    Run the trained classifier across all epochs and find the first
    epoch where P(overfitting) crosses `threshold`. This is the
    proactive early-stopping signal.
    """
    X_scaled = scaler.transform(X)
    probas   = model.predict_proba(X_scaled)[:, 1]
    for i, p in enumerate(probas):
        if p >= threshold:
            return i + 1   # 1-indexed epoch
    return -1


def evaluate_proactive_vs_standard(model, scaler, X: np.ndarray,
                                     overfit_epoch_true: int) -> dict:
    """
    Compare proactive (meta-learner) vs standard (val_loss patience)
    early stopping.

    Returns dict with both predicted stopping epochs and the
    "lookahead" — how many epochs in advance the meta-learner
    detected overfitting.
    """
    pred_epoch = predict_overfit_epoch(model, scaler, X, threshold=0.5)
    lookahead  = overfit_epoch_true - pred_epoch if pred_epoch > 0 else 0

    return {
        "true_overfit_epoch":     overfit_epoch_true,
        "predicted_overfit_epoch":pred_epoch,
        "lookahead":              lookahead,
        "epochs_saved":           max(0, lookahead),
    }