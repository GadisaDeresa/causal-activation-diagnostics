import os, json, torch

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def save_checkpoint(model, optimizer, epoch, metrics, path, scheduler=None):
    ensure_dir(os.path.dirname(path))
    ckpt = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "metrics": metrics,
    }
    if scheduler:
        ckpt["scheduler_state"] = scheduler.state_dict()
    torch.save(ckpt, path)
    print(f"[io] Checkpoint saved: {path}")

def load_checkpoint(path, model, optimizer=None, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt

def save_results(results, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"[io] Results saved: {path}")

def load_results(path):
    with open(path) as f:
        return json.load(f)