import yaml, os

class Config:
    def __init__(self, data):
        for k, v in data.items():
            attr = str(k)
            setattr(self, attr,
                    Config(v) if isinstance(v, dict)
                    else [Config(i) if isinstance(i, dict) else i
                          for i in v] if isinstance(v, list)
                    else v)

    def __getitem__(self, k): return getattr(self, str(k))
    def __contains__(self, k): return hasattr(self, str(k))
    def get(self, k, default=None): return getattr(self, str(k), default)

def load_config(path, overrides=None):
    with open(path) as f:
        data = yaml.safe_load(f)
    if overrides:
        data.update(overrides)
    print(f"[config] Loaded: {path}")
    return Config(data)