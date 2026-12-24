"""Shared settings and helpers. Every task imports from here so they follow one protocol."""
import csv
import gc
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn
from torchvision import datasets, transforms

SEED, WARMUP, REPS = 42, 10, 100
ROOT = Path(__file__).parent
DATA, MODELS, RESULTS = ROOT / "data", ROOT / "models", ROOT / "results"
MODELS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
THREADS = psutil.cpu_count(logical=False) or os.cpu_count()  # physical cores


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(x)


def dataset(train):
    return datasets.FashionMNIST(DATA, train=train, download=True, transform=transforms.ToTensor())


def test_batch(n):
    ds = dataset(train=False)
    return torch.stack([ds[i][0] for i in range(n)])


def load_model():
    path = MODELS / "cnn.pt"
    if not path.exists():
        raise SystemExit("models/cnn.pt not found: run train.py first.")
    model = CNN()
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


def time_fn(fn, warmup=WARMUP, reps=REPS):
    """Warm up, then return `reps` timings in seconds (garbage collector off while timing)."""
    for _ in range(warmup):
        fn()
    times = []
    gc.disable()
    try:
        for _ in range(reps):
            start = time.perf_counter_ns()
            fn()
            times.append((time.perf_counter_ns() - start) / 1e9)
    finally:
        gc.enable()
    return np.array(times)


def write_csv(name, rows):
    with open(RESULTS / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_system_info():
    info = {
        "os": platform.platform(), "cpu": platform.processor() or platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False), "logical_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "python": platform.python_version(), "torch": torch.__version__,
    }
    battery = psutil.sensors_battery()
    info["plugged_in"] = None if battery is None else battery.power_plugged
    (RESULTS / "system.json").write_text(json.dumps(info, indent=2))
    if info["plugged_in"] is False:
        print("WARNING: laptop is on battery. The protocol requires mains power.")
