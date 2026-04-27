"""
experiments/run_cifar10.py
===========================
Main training experiment with full dynamics logging.

Trains ResNet-8 on a CIFAR-10 subset (5000 train / 555 val / 1000 test)
for 60 epochs across 3 seeds (42, 123, 7) for cross-run evaluation.

Records per-epoch activation stats, gradient norms, and representation
shifts via forward and backward hooks. Saves one dynamics file per
seed to results/logs/cifar10_resnet8_seed{N}_dynamics.json.

Defaults are loaded from configs/default.yaml.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from data.cifar10                  import get_cifar10_loaders
from models.resnet                 import ResNet8
from models.hooks                  import HookManager
from probes.representation_shift   import RepresentationTracker
from probes.dynamics_logger        import DynamicsLogger
from training.trainer              import (train_one_epoch, evaluate,
                                            get_probe_batch,
                                            collect_probe_activations)
from utils.seed                    import set_global_seed
from utils.io                      import save_checkpoint


def main(epochs=None, seeds=None, experiment_name=None, cfg=None):
    """Run training with multiple seeds for robust evaluation."""
    if cfg is None:
        from utils.config import load_config
        cfg = load_config("configs/default.yaml")
    if epochs is None:
        epochs = cfg.training.epochs
    if seeds is None:
        seeds = tuple(cfg.seeds)
    if experiment_name is None:
        experiment_name = f"cifar10_{cfg.model.name}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Epochs per run: {epochs}")
    print(f"Seeds: {seeds}")

    for seed in seeds:
        run_name = f"{experiment_name}_seed{seed}"
        print(f"\n{'='*60}")
        print(f"  Run: seed={seed}")
        print(f"{'='*60}")

        set_global_seed(seed)
        loaders = get_cifar10_loaders(
            root=cfg.dataset.root,
            num_workers=cfg.dataset.num_workers,
            batch_size=cfg.dataset.batch_size,
            val_split=cfg.dataset.val_split,
            subset_train=cfg.dataset.subset_train,
            subset_test=cfg.dataset.subset_test,
            seed=seed,
        )

        model = ResNet8(num_classes=cfg.model.num_classes).to(device)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=cfg.training.lr,
            momentum=cfg.training.momentum,
            weight_decay=cfg.training.weight_decay,
        )
        if cfg.training.scheduler != "cosine":
            raise ValueError(
                f"Unsupported scheduler: {cfg.training.scheduler}. "
                "Only 'cosine' is currently implemented."
            )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs)

        layer_names = cfg.model.layer_names
        manager     = HookManager(model, layer_names)
        tracker     = RepresentationTracker(layer_names)
        logger      = DynamicsLogger(run_name)
        probe_batch = get_probe_batch(
            loaders["val"], device, n_samples=cfg.probes.probe_batch_size
        )

        for epoch in range(1, epochs + 1):
            train_metrics = train_one_epoch(model, loaders["train"],
                                              optimizer, manager, device)
            val_loss, val_acc = evaluate(model, loaders["val"], device)
            probe_acts = collect_probe_activations(model, manager, probe_batch)
            tracker.update(epoch, probe_acts)
            shifts = tracker.compute_shifts(epoch)
            scheduler.step()

            logger.record(
                epoch                 = epoch,
                train_loss            = train_metrics["train_loss"],
                val_loss              = val_loss,
                train_acc             = train_metrics["train_acc"],
                val_acc               = val_acc,
                total_grad_norm       = train_metrics["total_grad_norm"],
                activation_stats      = train_metrics["activation_stats"],
                gradient_stats        = train_metrics["gradient_stats"],
                representation_shifts = shifts,
            )

            if epoch % 20 == 0 or epoch == epochs:
                save_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    {"val_loss": val_loss, "val_acc": val_acc},
                    f"./results/checkpoints/{run_name}_ep{epoch}.pt",
                    scheduler=scheduler,
                )

        manager.remove()
        logger.save()
        overfit = logger.get_overfitting_epoch(patience=cfg.prediction.patience)
        print(f"\n[seed={seed}] Overfitting onset: epoch {overfit}")

if __name__ == "__main__":
    main()
