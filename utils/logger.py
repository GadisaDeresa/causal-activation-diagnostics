import os, json, time
from collections import defaultdict

class ExperimentLogger:
    def __init__(self, name, log_dir="./results/logs"):
        os.makedirs(log_dir, exist_ok=True)
        self.path  = os.path.join(log_dir, f"{name}.jsonl")
        self._file = open(self.path, "a")
        self._t0   = time.time()
        self._write({"type": "start", "name": name})

    def log_epoch(self, epoch, metrics):
        self._write({"type": "epoch", "epoch": epoch,
                     "elapsed": round(time.time()-self._t0, 1), **metrics})
        pairs = " | ".join(f"{k}={v:.4f}" if isinstance(v,float)
                           else f"{k}={v}" for k,v in metrics.items())
        print(f"Epoch {epoch:3d} | {pairs}")

    def log(self, record):
        self._write(record)

    def close(self):
        self._write({"type": "end", "elapsed": round(time.time()-self._t0,1)})
        self._file.close()

    def _write(self, record):
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()

    def __enter__(self): return self
    def __exit__(self, *a): self.close()


class MetricTracker:
    def __init__(self):
        self._sums   = defaultdict(float)
        self._counts = defaultdict(int)

    def update(self, name, value, n=1):
        self._sums[name]   += value * n
        self._counts[name] += n

    def mean(self, name):
        return self._sums[name] / self._counts[name]

    def aggregate(self):
        return {k: self._sums[k]/self._counts[k] for k in self._sums}

    def reset(self):
        self._sums.clear()
        self._counts.clear()