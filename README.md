# Causal Overfitting Diagnostics in Deep Networks

**Model-internal activation analysis for predicting overfitting before validation error rises.**

A research project that uses forward and backward hooks to instrument every layer of a deep network during training, then applies meta-learning and Granger causality to identify which internal signals causally precede overfitting.

---

## Core Finding

By monitoring per-layer activation statistics, gradient norms, and representation shifts, we can classify whether a network is in its overfitting regime with **F1 = 0.85 ± 0.04** in leave-one-run-out cross-validation across 3 independent training runs — using only signals internal to the model, with no access to validation loss or accuracy at prediction time.

The signal is real but **not yet reliable for production-grade early stopping.** On individual held-out runs the predictor fires anywhere from 12 epochs early to 8 epochs late:

| Held-out seed | Predicted | True onset | Lookahead |
|---|---|---|---|
| 7   | 27 | 39 | **+12 epochs (early)** |
| 123 | 27 | 38 | **+11 epochs (early)** |
| 42  | 37 | 29 | **−8 epochs (late)** |

Mean lookahead is +5.0 epochs but standard deviation is 9.2 epochs — high variance is the headline limitation of the current setup, not a footnote.

Granger causality testing identifies **25 of 35 internal signals** that statistically precede val_loss changes after Bonferroni correction (p < 0.00143, Fisher's combined p-value across 3 runs). This part of the result is robust. *Causal* is used in the Granger sense (predictive precedence in time series), not as proof of mechanism.


## Project Structure

```text
causal_activation_diagnostics/
|-- configs/
|   `-- default.yaml
|-- data/
|   `-- cifar10.py                  # Train uses augmentation, val uses clean
|-- models/
|   |-- resnet.py                   # ResNet-8 (CPU) / ResNet-18 / ResNet-34
|   `-- hooks.py                    # Forward + backward hook manager
|-- probes/
|   |-- activation_stats.py         # Per-layer activation statistics
|   |-- gradient_norms.py           # Per-layer gradient analysis
|   |-- representation_shift.py     # CKA + cosine shift between epochs
|   `-- dynamics_logger.py          # Records all signals per epoch
|-- prediction/
|   |-- feature_builder.py          # Build features (no val leakage)
|   `-- meta_learner.py             # GradientBoosting predictor
|-- causal_analysis/
|   `-- granger.py                  # Granger causality + Bonferroni
|-- training/
|   `-- trainer.py                  # Training loop with hook collection
|-- visualization/
|   |-- dynamics_plots.py           # All figures
|   `-- run_plots.py                # Generate all figures
|-- experiments/
|   |-- run_cifar10.py              # Multi-seed training
|   |-- run_prediction.py           # Single-run meta-learner
|   |-- run_prediction_cv.py        # Leave-one-run-out CV (main result)
|   `-- run_causal.py               # Granger across all runs
|-- tests/
|   `-- smoke_test.py
|-- results/
|   |-- checkpoints/
|   |-- logs/                       # Per-seed dynamics files
|   `-- figures/
|-- utils/
|   |-- seed.py
|   |-- config.py
|   |-- logger.py
|   `-- io.py
|-- requirements.txt
`-- README.md
```


---

## Setup

```bash
pip install -r requirements.txt
```

Required packages:
- torch, torchvision
- numpy, scipy, pandas, scikit-learn
- matplotlib, pyyaml, tqdm
- statsmodels (for Granger causality)

---

## Running the Pipeline

**1. Train ResNet-8 on CIFAR-10 with 3 seeds:**

```bash
python experiments/run_cifar10.py
```

Trains 3 independent runs (seeds 42, 123, 7) for 60 epochs each with full dynamics logging. Saves three dynamics files to `results/logs/`. Takes 1.5–3 hours on CPU.

**2. Train and evaluate meta-learner with leave-one-run-out CV:**

```bash
python experiments/run_prediction_cv.py
```

Trains on 2 seeds, tests on the held-out seed. Reports mean and std of metrics across the 3 folds. This is the genuine generalization result.

**3. Run Granger causality across all runs:**

```bash
python experiments/run_causal.py
```

Tests every internal signal against val_loss with Fisher's combined p-value across runs and Bonferroni correction.

**4. Generate all figures:**

```bash
python visualization/run_plots.py
```

Saves 6 figures to `results/figures/`:
- `training_curves.png`
- `proactive_comparison.png`
- `layer_dynamics.png`
- `cka_evolution.png`
- `feature_importance.png`
- `granger_heatmap.png`

---

## Methodology

### Probes (per epoch, per layer)

**Activation statistics** — mean, std, dead neuron fraction, sparsity, L2 norm, max value
**Gradient statistics** — L2 norm, signal-to-noise ratio, vanishing/exploding fractions
**Representation shifts** — Linear CKA and cosine shift between consecutive epochs

### Meta-learner

Gradient Boosting Classifier trained on 63 internal-signal features per epoch (validation metrics excluded to prevent leakage). Labels are shifted 5 epochs into the future. Evaluated with leave-one-run-out cross-validation across 3 independent training runs.

### Causal analysis

Granger causality tests with first-difference stationarity preprocessing. Each signal is tested per run, then per-run p-values are combined using Fisher's method. Bonferroni correction applied across all 35 candidate signals.

### Overfitting onset definition

The first epoch where val_loss exceeds the running minimum for 5 consecutive epochs. This identifies the *first sustained degradation*, not the best-validated epoch.

---

## Key Results

**Top 5 cross-validated predictive features:**

| Feature | Importance |
|---|---|
| act_layer3_max_val | 0.311 |
| act_layer1_std | 0.227 |
| act_layer3_dead_frac | 0.127 |
| act_layer3_l2_norm | 0.067 |
| act_layer3_mean | 0.056 |

**Top 5 causal signals (Bonferroni-corrected, Fisher combined p-value):**

| Signal | Combined p | Median lag | Significant in N runs |
|---|---|---|---|
| activation_stats.layer2.l2_norm | 1.2 × 10⁻¹⁵ | 1 | 3/3 |
| activation_stats.layer1.l2_norm | 1.4 × 10⁻¹⁵ | 1 | 3/3 |
| activation_stats.layer2.mean | 4.3 × 10⁻¹⁵ | 1 | 3/3 |
| activation_stats.layer2.std | 1.8 × 10⁻¹² | 4 | 3/3 |
| activation_stats.layer3.mean | 2.0 × 10⁻¹⁰ | 2 | 3/3 |

**Per-fold cross-validation results:**

| Held-out run | F1 | AUC | Predicted | True | Lookahead |
|---|---|---|---|---|---|
| seed 123 | 0.885 | 0.962 | 27 | 38 | +11 |
| seed 42 | 0.800 | 0.833 | 37 | 29 | −8 |
| seed 7 | 0.867 | 0.956 | 27 | 39 | +12 |

---

## Limitations

- Single architecture (ResNet-8) and single dataset (CIFAR-10 subset of 5000 train / 555 val / 1000 test for CPU feasibility).
- Only 3 random seeds — more would tighten the variance estimates.
- High variance in lookahead (σ = 9.2 epochs) means proactive stopping is not yet reliable per-run.
- One fold predicts overfitting 8 epochs *late* — the meta-learner is not perfectly robust across all training trajectories.
- Granger causality assumes linear relationships; nonlinear dependencies are not tested.
- Representation shift uses linear CKA only; nonlinear CKA might reveal additional causal structure.
- ImageNet and WILDS were referenced in the project description but not used due to compute and disk constraints.

---

## Dataset

CIFAR-10 (subset of 5000 train / 555 val / 1000 test) — train uses standard augmentation (RandomCrop, RandomHorizontalFlip), val and test use no augmentation. The framework is dataset-agnostic and can be applied to any image classification task by replacing `data/cifar10.py`.

---

## References

- Kornblith et al. (2019). *Similarity of Neural Network Representations Revisited.* ICML 2019.
- Granger, C. W. J. (1969). *Investigating Causal Relations by Econometric Models and Cross-Spectral Methods.* Econometrica.
- Fisher, R. A. (1925). *Statistical Methods for Research Workers.* (Combined p-value method)
- He et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016.
- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images.* (CIFAR-10/100 technical report)
