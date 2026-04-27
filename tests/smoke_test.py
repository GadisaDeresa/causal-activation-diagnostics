"""
tests/smoke_test.py
====================
Minimal smoke test that exercises feature building, CV training,
and causal aggregation against the checked-in artifacts.

Run from project root:
    python tests/smoke_test.py
"""

import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

PASS = "[ OK ]"
FAIL = "[FAIL]"
results = []

def check(name, fn):
    try:
        fn()
        results.append((name, True, None))
        print(f"  {PASS}  {name}")
    except AssertionError as e:
        results.append((name, False, str(e)))
        print(f"  {FAIL}  {name}\n          {e}")
    except Exception as e:
        results.append((name, False, str(e)))
        print(f"  {FAIL}  {name}\n          {type(e).__name__}: {e}")


# ── 1. Config loads cleanly ─────────────────────────────────────────────────
def t_config():
    from utils.config import load_config
    cfg = load_config("configs/default.yaml")
    assert cfg.seed == 42
    assert cfg.training.epochs > 0
    assert len(cfg.seeds) >= 2

print("\n[1] Configuration")
check("load_config returns valid Config", t_config)


# ── 2. Dynamics files exist and have expected shape ─────────────────────────
def t_dynamics_files():
    paths = sorted(glob.glob(
        "./results/logs/cifar10_resnet8_seed*_dynamics.json"))
    assert len(paths) >= 2, f"Need at least 2 runs, found {len(paths)}"
    for p in paths:
        with open(p) as f:
            history = json.load(f)
        assert len(history) >= 10, f"{p} too short"
        first = history[0]
        for key in ["epoch", "train_loss", "val_loss",
                    "activation_stats", "gradient_stats"]:
            assert key in first, f"{p} missing key: {key}"

print("\n[2] Dynamics artifacts")
check("multiple seed dynamics exist with expected schema", t_dynamics_files)


# ── 3. Feature building works ────────────────────────────────────────────────
def t_feature_builder():
    from prediction.feature_builder import build_features_multi
    paths = sorted(glob.glob(
        "./results/logs/cifar10_resnet8_seed*_dynamics.json"))
    X, y, run_ids, names, ovf = build_features_multi(paths)
    assert X.ndim == 2
    assert X.shape[0] == len(y) == len(run_ids)
    assert X.shape[1] == len(names)
    # No validation leakage in feature names
    leakage_keys = ["val_loss", "val_acc", "loss_gap", "acc_gap"]
    for k in leakage_keys:
        assert k not in names, f"Validation leakage feature found: {k}"

print("\n[3] Feature builder")
check("build_features_multi shape + no leakage", t_feature_builder)


# ── 4. CV trains and produces sensible metrics ──────────────────────────────
def t_cv_results():
    if not os.path.exists("./results/prediction_cv_results.json"):
        raise AssertionError("Run experiments/run_prediction_cv.py first")
    with open("./results/prediction_cv_results.json") as f:
        res = json.load(f)
    assert "mean_f1" in res
    assert 0.5 < res["mean_f1"] <= 1.0, f"F1 out of range: {res['mean_f1']}"
    assert "fold_metrics" in res
    assert len(res["fold_metrics"]) >= 2

print("\n[4] Cross-validation results")
check("CV results sensible", t_cv_results)


# ── 5. Causal results have proper booleans ──────────────────────────────────
def t_causal_results():
    if not os.path.exists("./results/causal_results.json"):
        raise AssertionError("Run experiments/run_causal.py first")
    with open("./results/causal_results.json") as f:
        data = json.load(f)
    assert len(data) >= 10
    for r in data:
        assert isinstance(r["is_causal_uncorrected"], bool)
        assert isinstance(r["is_causal_bonferroni"],  bool)
        assert isinstance(r["combined_pvalue"],       float)
        assert isinstance(r["median_lag"],            int)

print("\n[5] Causal results schema")
check("causal results use native Python types", t_causal_results)


# ── 6. Figures exist ─────────────────────────────────────────────────────────
def t_figures():
    expected = [
        "training_curves.png", "layer_dynamics.png",
        "cka_evolution.png",   "feature_importance.png",
        "proactive_comparison.png", "granger_heatmap.png",
    ]
    missing = [f for f in expected
               if not os.path.exists(f"./results/figures/{f}")]
    assert not missing, f"Missing figures: {missing}"

print("\n[6] Figures")
check("all 6 figures exist", t_figures)


# ── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
passed = sum(1 for _, ok, _ in results if ok)
total  = len(results)
print(f"  Smoke test: {passed}/{total} passed")
print("=" * 60)
sys.exit(0 if passed == total else 1)