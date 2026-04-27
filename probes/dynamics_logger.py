"""
probes/dynamics_logger.py
==========================
Central logger that collects ALL probe signals every epoch
and saves them to a structured JSON file.

This is the main data structure for the meta-learning predictor.
Each epoch produces one record:
{
    "epoch": 5,
    "train_loss": 0.42,
    "val_loss": 0.51,
    "train_acc": 0.87,
    "val_acc": 0.83,
    "total_grad_norm": 1.23,
    "activation_stats": { "layer1": {...}, "layer2": {...} },
    "gradient_stats":   { "layer1": {...}, "layer2": {...} },
    "representation_shifts": { "layer1": {"cka": 0.95, "cosine_shift": 0.05} }
}
"""

import json
import os


class DynamicsLogger:
    """
    Records per-epoch dynamics for the full training run.

    Usage:
        logger = DynamicsLogger("cifar10_resnet18", "./results/logs")
        logger.record(epoch=1, train_loss=0.5, val_loss=0.6,
                      train_acc=0.8, val_acc=0.75,
                      total_grad_norm=1.2,
                      activation_stats={...},
                      gradient_stats={...},
                      representation_shifts={...})
        logger.save()
        history = logger.get_history()
    """

    def __init__(self, experiment_name: str,
                 log_dir: str = "./results/logs"):
        self.experiment_name = experiment_name
        self.log_dir         = log_dir
        self._history        = []
        os.makedirs(log_dir, exist_ok=True)

    def record(self, epoch: int,
               train_loss: float, val_loss: float,
               train_acc: float,  val_acc: float,
               total_grad_norm: float,
               activation_stats: dict,
               gradient_stats: dict,
               representation_shifts: dict):
        """Record all dynamics for one epoch."""
        record = {
            "epoch":                  epoch,
            "train_loss":             round(train_loss, 6),
            "val_loss":               round(val_loss,   6),
            "train_acc":              round(train_acc,  6),
            "val_acc":                round(val_acc,    6),
            "total_grad_norm":        round(total_grad_norm, 6),
            "activation_stats":       activation_stats,
            "gradient_stats":         gradient_stats,
            "representation_shifts":  representation_shifts,
        }
        self._history.append(record)

        # Console summary
        shift_summary = ""
        if representation_shifts:
            avg_cka = sum(v["cka"] for v in representation_shifts.values()
                          if "cka" in v) / max(len(representation_shifts), 1)
            shift_summary = f" | avg_cka={avg_cka:.4f}"

        print(f"Epoch {epoch:3d} | "
              f"train={train_loss:.4f}/{train_acc:.4f} | "
              f"val={val_loss:.4f}/{val_acc:.4f} | "
              f"grad_norm={total_grad_norm:.4f}"
              f"{shift_summary}")

    def save(self):
        """Save full history to JSON."""
        path = os.path.join(self.log_dir,
                            f"{self.experiment_name}_dynamics.json")
        with open(path, "w") as f:
            json.dump(self._history, f, indent=2)
        print(f"[dynamics] Saved {len(self._history)} epochs to {path}")
        return path

    def get_history(self):
        return self._history

    def get_overfitting_epoch(self, patience: int = 5) -> int:
        """
        Find the epoch where overfitting begins.
        Defined as the first epoch after which val_loss increases
        for `patience` consecutive epochs.

        Returns -1 if no overfitting detected.
        """
        best_val  = float("inf")
        best_epoch= 0
        counter   = 0

        for record in self._history:
            if record["val_loss"] < best_val:
                best_val   = record["val_loss"]
                best_epoch = record["epoch"]
                counter    = 0
            else:
                counter += 1
                if counter >= patience:
                    return best_epoch

        return -1